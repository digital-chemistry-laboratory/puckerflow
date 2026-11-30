"""
Convert the MACE benchmark conformer shards to / from a pickle-free SDF archive.

The benchmark works on two sets of shards (lists of records
{method, split, smi, idx, mol[, converged, nsteps]}):

  gather/shard_<t>.pkl   unrelaxed conformers (heavy atoms), every method + CREST ground truth
  relaxed/shard_<t>.pkl  the same conformers after MACE-MH-1 relaxation (with explicit H)

The Zenodo release ships them as ``runs/mace_benchmark_conformers.tar.gz`` (inside ``runs.tar.gz``;
setup_data.sh extracts it to ``runs/mace_benchmark_conformers/``). Inside it,
``gather/`` and ``relaxed/`` each hold one SDF per (method, split), with split -1 for the
ground truth. Every molecule carries the properties smi, idx (and converged, nsteps
for relaxed). SDF stores coordinates with 4 decimals only, so each SDF has a companion
<method>_<split>.npz holding the exact float64 coordinates (same record order). The importer
restores those, so the recomputed tables match the published ones exactly. With these
files the coverage tables can be recomputed on CPU only, without re-running MACE.

Usage (from the repository root):
  python mace_benchmark/shards_sdf.py import   # reads runs/mace_benchmark_conformers[/.tar.gz]
  python mace_benchmark/shards_sdf.py export --archive runs/mace_benchmark_conformers.tar.gz
"""
import argparse
import glob
import os
import pickle
import tarfile
import tempfile
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ("gather", "relaxed")
NSHARDS = 20
DEFAULT_DIR = os.path.join("runs", "mace_benchmark_conformers")
DEFAULT_ARCHIVE = DEFAULT_DIR + ".tar.gz"


def _read_shards(folder):
    recs = []
    for f in sorted(glob.glob(os.path.join(folder, "shard_*.pkl"))):
        with open(f, "rb") as fh:
            recs.extend(pickle.load(fh))
    return recs


def export(archive, base):
    with tempfile.TemporaryDirectory() as td:
        for stage in STAGES:
            recs = _read_shards(os.path.join(base, stage))
            if not recs:
                raise SystemExit(f"no shards found in {os.path.join(base, stage)}")
            groups = defaultdict(list)
            for r in recs:
                groups[(r["method"], r["split"])].append(r)
            os.makedirs(os.path.join(td, stage))
            n = 0
            for (method, split), rs in sorted(groups.items()):
                path = os.path.join(td, stage, f"{method}_{split}.sdf")
                w = Chem.SDWriter(path)
                coords, natoms = [], []
                for r in sorted(rs, key=lambda r: (r["smi"], r["idx"])):
                    if r["mol"] is None:
                        natoms.append(0)
                    else:
                        xyz = r["mol"].GetConformer().GetPositions()
                        coords.append(xyz)
                        natoms.append(len(xyz))
                    if r["mol"] is None:  # failed relaxation: keep a placeholder record
                        m = Chem.Mol()
                        m.SetProp("failed", "1")
                    else:
                        m = Chem.Mol(r["mol"])
                    m.SetProp("_Name", r["smi"])
                    m.SetProp("smi", r["smi"])
                    m.SetIntProp("idx", int(r["idx"]))
                    if "converged" in r:
                        m.SetIntProp("converged", int(bool(r["converged"])))
                        m.SetIntProp("nsteps", int(r["nsteps"]))
                    w.write(m)
                    n += 1
                w.close()
                np.savez_compressed(
                    path[:-4] + ".npz",
                    coords=np.concatenate(coords) if coords else np.zeros((0, 3)),
                    natoms=np.asarray(natoms, dtype=np.int64),
                )
            print(f"{stage}: {n} conformers in {len(groups)} files")
        with tarfile.open(archive, "w:gz") as t:
            for stage in STAGES:
                t.add(os.path.join(td, stage), arcname=f"mace_benchmark_conformers/{stage}")
    print(f"wrote {archive}")


def _load_sdf(path, method, split):
    exact = None
    if os.path.exists(path[:-4] + ".npz"):
        with np.load(path[:-4] + ".npz") as z:
            exact = (z["coords"], np.concatenate([[0], np.cumsum(z["natoms"])]))
    out = []
    for i, m in enumerate(Chem.SDMolSupplier(path, sanitize=False, removeHs=False)):
        if m is None:
            raise ValueError(f"unreadable record in {path}")
        rec = dict(method=method, split=split, smi=m.GetProp("smi"), idx=m.GetIntProp("idx"))
        if m.HasProp("converged"):
            rec["converged"] = bool(m.GetIntProp("converged"))
            rec["nsteps"] = m.GetIntProp("nsteps")
        if m.HasProp("failed") or m.GetNumAtoms() == 0:
            rec["mol"] = None
        else:
            for p in list(m.GetPropNames()):
                m.ClearProp(p)
            Chem.SanitizeMol(m)
            if exact is not None:  # restore full-precision coordinates
                xyz = exact[0][exact[1][i]:exact[1][i + 1]]
                if len(xyz) != m.GetNumAtoms():
                    raise ValueError(f"coordinate/atom count mismatch in {path} record {i}")
                conf = m.GetConformer()
                for a, (x, y, zc) in enumerate(xyz):
                    conf.SetAtomPosition(a, (float(x), float(y), float(zc)))
            rec["mol"] = m
        out.append(rec)
    return out


def _import_dir(root, base):
    for stage in STAGES:
        recs = []
        for path in sorted(glob.glob(os.path.join(root, stage, "*.sdf"))):
            method, split = os.path.basename(path)[:-4].rsplit("_", 1)
            recs.extend(_load_sdf(path, method, int(split)))
        if not recs:
            raise SystemExit(f"no SDF files found in {os.path.join(root, stage)}")
        out = os.path.join(base, stage)
        os.makedirs(out, exist_ok=True)
        shards = [[] for _ in range(NSHARDS)]
        for j, r in enumerate(recs):
            shards[j % NSHARDS].append(r)
        for t_, sh in enumerate(shards):
            with open(os.path.join(out, f"shard_{t_}.pkl"), "wb") as fh:
                pickle.dump(sh, fh)
        print(f"{stage}: {len(recs)} conformers -> {NSHARDS} shards in {out}")


def import_(source, base):
    """`source` is the extracted mace_benchmark_conformers/ directory or its .tar.gz."""
    if source is None:
        source = next((p for p in (DEFAULT_DIR, DEFAULT_ARCHIVE) if os.path.exists(p)), None)
        if source is None:
            raise SystemExit(f"neither {DEFAULT_DIR}/ nor {DEFAULT_ARCHIVE} found; "
                             "extract runs.tar.gz from Zenodo into the repository root")
    if os.path.isdir(source):
        return _import_dir(source, base)
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(source) as t:
            t.extractall(td, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(td)
        _import_dir(os.path.join(td, "mace_benchmark_conformers"), base)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["export", "import"])
    ap.add_argument("--archive", default=None,
                    help="import: extracted directory or .tar.gz (default: runs/mace_benchmark_conformers[.tar.gz]); "
                         "export: output .tar.gz (default: runs/mace_benchmark_conformers.tar.gz)")
    ap.add_argument("--base", default=HERE, help="directory holding gather/ and relaxed/")
    a = ap.parse_args()
    if a.action == "export":
        export(a.archive or DEFAULT_ARCHIVE, a.base)
    else:
        import_(a.archive, a.base)


if __name__ == "__main__":
    main()
