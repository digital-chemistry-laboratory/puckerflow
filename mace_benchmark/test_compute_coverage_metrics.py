"""
Targeted smoke test for the coverage-metric core (compute_coverage_metrics.score), using
whatever MACE-relaxed mols already exist in relaxed/ (no ground truth needed). Picks a SMILES
with >=3 relaxed conformers of some method, treats 2 as a pseudo-reference and all as
samples, and runs the exact path the benchmark uses:
heavy(RemoveHs) -> mol_to_abs z_stack -> score() -> get_stats_and_print.
Self-coverage recall should be ~100 (each reference conformer is among the samples).
Run in the puckerflow env (compute node).
"""
import glob
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
from rdkit import RDLogger

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute_coverage_metrics import heavy, _z_stack, score  # noqa: E402
from utils.evaluate_confs import get_stats_and_print  # noqa: E402

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    # gather relaxed mols by (method, smi)
    bysmi = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(HERE, "relaxed", "shard_*.pkl"))):
        for r in pickle.load(open(f, "rb")):
            h = heavy(r["mol"])
            if h is not None and h.GetNumConformers():
                bysmi[(r["method"], r["smi"])].append(h)

    cand = [(k, v) for k, v in bysmi.items() if len(v) >= 3]
    if not cand:
        print("no candidate with >=3 relaxed conformers yet; rerun later"); return
    (method, smi), mols = max(cand, key=lambda kv: len(kv[1]))
    print(f"testing {method} {smi} with {len(mols)} relaxed conformers")

    ref_mols = {smi: mols[:2]}
    ref_z = {smi: [_z_stack(m) for m in ref_mols[smi]]}   # renumbering-aware z-stack (the risky bit)
    samples = {smi: mols}                                  # all as samples -> high self-coverage
    print(f"  z_stack shape per ref conf: {tuple(ref_z[smi][0].shape)}")

    scored = score(samples, ref_mols, ref_z, tag=f"selftest_{method}")
    results = {smi: {"n_true": scored[smi]["n_true"], "n_sample": scored[smi]["n_sample"],
                     "rmsd_relaxed": scored[smi]["rmsd"], "rmse_relaxed": scored[smi]["rmse"]}}
    print(f"  rmsd matrix:\n{np.round(results[smi]['rmsd_relaxed'], 3)}")

    stats = get_stats_and_print("rmsd_relaxed", [0.1, 0.2], results)
    stats.update(get_stats_and_print("rmse_relaxed", [0.1, 0.2], results))
    print("\nSANITY: self-coverage recall@0.1 (RMSD) =",
          round(stats.get("rmsd_relaxed_mean_coverage_recall_0.1", float("nan")), 1),
          "(should be ~100 since each reference is among the samples)")
    print("PASS: coverage-metric path executed without error.")


if __name__ == "__main__":
    main()
