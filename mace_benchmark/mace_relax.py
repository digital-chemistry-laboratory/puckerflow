"""
Shared MACE relaxation helper (used by the DFT-accuracy validation and the benchmark relaxation).

PuckerFlow / RDKit / MCF conformers are HEAVY-ATOM ONLY, so we MUST add explicit
hydrogens with coordinates before handing the structure to MACE — a potential needs
the complete molecule or the energy/forces are meaningless (this is exactly what bit
the DFT run). The left/unrelaxed half of the benchmark keeps the heavy-atom geometry;
only the MACE-relaxed (right) half and the ground-truth reference get H + relaxation.

Run in the `mace` env (environment_mace.yml).
"""
import os

import numpy as np
import torch

# mace 0.3.16 calls torch.compiler.is_compiling() (added in torch 2.3); we run torch 2.1
# (the cu118 build that works on the RTX 2080 Ti). Shim the one missing symbol — we never
# torch.compile here, so returning False is correct.
if not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda *a, **k: False  # type: ignore

from rdkit import Chem
from ase import Atoms
from ase.optimize import LBFGS

# MACE-MH-1 foundation model; see mace_benchmark/README.md for the download. Override the
# location with the MACE_MODEL environment variable. Loading this model requires e3nn 0.4.4
# (mace-torch 0.3.16's pin) -- newer e3nn cannot unpickle its codegen state.
MODEL_PATH = os.environ.get(
    "MACE_MODEL",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "mace-mh-1.model"),
)
# MACE-MH-1 is multi-head; pick the head = level of theory. For organic ring molecules
# the molecular heads are appropriate (omol = Open Molecules; spice_wB97M = SPICE wB97M-V).
# omat_pbe is materials/PBE. Default omol (broadest molecular coverage incl. Si/Se/B/metals).
DEFAULT_HEAD = os.environ.get("MACE_HEAD", "omol")
_CALC = {}  # cache keyed by (head, device)


def get_calc(head=None, model_path=MODEL_PATH, device="cuda", dtype="float64"):
    head = head or DEFAULT_HEAD
    key = (head, device)
    if key not in _CALC:
        from mace.calculators import MACECalculator
        _CALC[key] = MACECalculator(model_paths=model_path, device=device,
                                     default_dtype=dtype, head=head)
    return _CALC[key]


def _mol_to_atoms(mol, conf_id=0):
    conf = mol.GetConformer(conf_id)
    nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    pos = np.array(conf.GetPositions(), dtype=float)
    return Atoms(numbers=nums, positions=pos)


def mace_relax(mol, fmax=0.02, max_steps=300, device="cuda", head=None, model_path=MODEL_PATH):
    """AddHs(addCoords) -> MACE LBFGS optimise -> (relaxed_mol_with_H, converged, n_steps).
    Returns (None, False, 0) on failure."""
    try:
        molH = Chem.AddHs(Chem.Mol(mol), addCoords=True)
        if molH.GetNumConformers() == 0:
            return None, False, 0
        atoms = _mol_to_atoms(molH)
        atoms.calc = get_calc(head=head, model_path=model_path, device=device)
        dyn = LBFGS(atoms, logfile=None)
        converged = dyn.run(fmax=fmax, steps=max_steps)
        pos = atoms.get_positions()
        conf = molH.GetConformer()
        for i in range(molH.GetNumAtoms()):
            conf.SetAtomPosition(i, (float(pos[i][0]), float(pos[i][1]), float(pos[i][2])))
        return molH, bool(converged), dyn.get_number_of_steps()
    except Exception as e:
        print(f"  mace_relax FAIL: {type(e).__name__}: {str(e)[:120]}", flush=True)
        return None, False, 0
