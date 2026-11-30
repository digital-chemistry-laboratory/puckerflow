"""
Pipeline step 1 (CPU): gather every method's UNRELAXED conformers and the CREST ground-truth
conformers into shards for the MACE relaxation (step 2).

Only needed to redo the MACE relaxation from scratch. To just recompute the tables, import
the released shards instead:
    python mace_benchmark/shards_sdf.py import --archive mace_benchmark_conformers.tar.gz

Reads the pickles that setup_data.sh restores from the Zenodo archives:
  runs/run_{s}/conformers/sample_confs_with_relaxed.pkl            PuckerFlow
  comparison_algorithms/mcf_samples/ml-mcf_samples_random_split_{s}.pkl
  comparison_algorithms/geodiff_samples/geodiff_samples_random_split_{s}.pkl
  runs/rdkit_{etkdg,etkdg_small_torsions,kdg}_{s}.pkl              RDKit baselines
  data/orig_mol_dict.pkl                                           CREST ground truth

- Generated methods are capped at min(50, 2*n_true) per molecule, the same cap the
  evaluation applies.
- Ground truth: all n_true conformers of each test molecule, relaxed once and reused across
  splits (split = -1). These become the MACE-relaxed reference ensemble.

Writes mace_benchmark/gather/shard_<t>.pkl. Run from the repository root.
"""
import os
import pickle

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gather")
GT_PKL = "data/orig_mol_dict.pkl"
SPLITS = [42, 43, 44, 45, 46]
MAX_CONFS = 50
NSHARDS = 20

# method name used in the benchmark -> (pickle template, key holding the unrelaxed mols)
SOURCES = {
    "puckerflow": ("runs/run_{s}/conformers/sample_confs_with_relaxed.pkl", "mol"),
    "ml-mcf": ("comparison_algorithms/mcf_samples/ml-mcf_samples_random_split_{s}.pkl", "mol_unrelaxed"),
    "geodiff": ("comparison_algorithms/geodiff_samples/geodiff_samples_random_split_{s}.pkl", "mol_unrelaxed"),
    "rdkit_ST_true": ("runs/rdkit_etkdg_small_torsions_{s}.pkl", "mol_unrelaxed"),  # srETKDGv3
    "rdkit_ST_false": ("runs/rdkit_etkdg_{s}.pkl", "mol_unrelaxed"),                # ETKDGv2
    "rdkit_kdg": ("runs/rdkit_kdg_{s}.pkl", "mol_unrelaxed"),                       # KDG
}


def load(method, split):
    tmpl, key = SOURCES[method]
    path = tmpl.format(s=split)
    if not os.path.exists(path):
        print(f"  WARN missing {path} (run setup_data.sh first)", flush=True)
        return {}
    with open(path, "rb") as f:
        d = pickle.load(f)
    return {smi: v.get(key, []) for smi, v in d.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(GT_PKL, "rb") as f:
        gt = pickle.load(f)
    records = []  # dict(method, split, smi, idx, mol)

    def add(method, split, smi, mols, cap):
        kept = 0
        for i, m in enumerate(mols[:cap] if cap is not None else mols):
            if m is None or m.GetNumConformers() == 0:
                continue
            records.append(dict(method=method, split=split, smi=smi, idx=i, mol=m))
            kept += 1
        return kept

    testsmi = set()
    for split in SPLITS:
        for method in SOURCES:
            confs = load(method, split)
            if method == "ml-mcf":
                testsmi |= set(confs)
            tot = 0
            for smi, mols in confs.items():
                nt = len(gt.get(smi, []))
                cap = min(MAX_CONFS, 2 * nt) if nt > 0 else MAX_CONFS
                tot += add(method, split, smi, mols, cap)
            print(f"  split {split} {method:16s}: {tot} conformers", flush=True)

    gtot = sum(add("GT", -1, smi, gt.get(smi, []), None) for smi in sorted(testsmi))
    print(f"  GT reference: {gtot} conformers over {len(testsmi)} molecules", flush=True)

    # interleave so large molecules spread evenly across shards
    shards = [[] for _ in range(NSHARDS)]
    for j, r in enumerate(records):
        shards[j % NSHARDS].append(r)
    for t, sh in enumerate(shards):
        with open(os.path.join(OUT, f"shard_{t}.pkl"), "wb") as f:
            pickle.dump(sh, f)
    print(f"\nTOTAL {len(records)} conformers -> {NSHARDS} shards in {OUT}", flush=True)


if __name__ == "__main__":
    main()
