"""
Coverage / AMR benchmark tables (atomic-position RMSD and ring-pucker RMSE).

For every method we compare the generated conformers to the CREST ground truth in two
regimes, each against a self-consistent reference:

  * Unrelaxed column : the generated conformers as sampled, compared against the RAW CREST
                       reference. This is the published paper's methodology and reproduces
                       its numbers.
  * Relaxed column   : the MACE-MH-1-relaxed conformers, compared against the MACE-relaxed
                       CREST reference -- a same-potential-energy-surface comparison that
                       isolates how well the ring topology is captured once both sides relax.

Details:
  * Heavy atoms only. RMSD uses GetBestRMS (automorphism-invariant); the ring-pucker RMSE
    uses the minimum over the reference conformer's renumberings (calc_min_rmse), with the
    pucker z-stack built from the reference geometry via mol_to_abs.
  * The raw CREST reference keeps every CREST conformer (they are intact by construction);
    the MACE-relaxed reference drops any minimum whose bonds dissociated during relaxation.
  * Sample count per molecule is capped at min(50, 2*n_true), n_true = number of reference
    (CREST) conformers -- the same cap the paper uses.

Run from the repository root in the mace env (multi-core CPU), after the conformers have been
gathered and MACE-relaxed (steps 01 and 02 of the pipeline).
"""
import csv
import glob
import hashlib
import json
import os
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool, cpu_count

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

sys.path.insert(0, os.getcwd())
from utils.coordinate_transforms import ab_to_z, mol_to_abs, mol_to_z  # noqa: E402
from utils.evaluate_confs import (  # noqa: E402
    calc_min_rmse,
    dump_min_distance_vectors,
    get_stats_and_print,
)

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))
GATHER = os.path.join(HERE, "gather")
RELAXED = os.path.join(HERE, "relaxed")
# Per-conformer nearest-neighbour distances for the cutoff-sensitivity figure.
# Method keys are remapped to the names the cutoff-sensitivity plot expects.
MINDIST_OUT = os.path.join(HERE, "mindist")
NAME_MAP = {"rdkit_ST_true": "rdkit_etkdg_small", "rdkit_ST_false": "rdkit_etkdg"}
# Content-addressed cache of the (expensive) GetBestRMS result matrices, keyed on the
# actual reference+sample geometry. A method's inputs don't change when *other* methods
# (e.g. KDG) are added later, so its cache survives across reruns and only genuinely new
# work is computed. Delete the cache dir to force a full recompute.
CACHE_DIR = os.path.join(HERE, "cache")
DATA = "./data"
SPLITS = [42, 43, 44, 45, 46]
MAX_CONFS = 50
THRESHOLDS = [0.05, 0.1, 0.15, 0.2]
ANCHOR = 0.1
METHODS = ["puckerflow", "ml-mcf", "geodiff", "rdkit_ST_true", "rdkit_ST_false", "rdkit_kdg"]
BOND_TOL = 0.6  # A; an original bond stretched beyond this => dissociated => drop


def heavy(mol):
    """RemoveHs -> heavy-atom mol (sanitized) so mol_to_z/mol_to_abs see ring atoms only."""
    if mol is None:
        return None
    try:
        return Chem.RemoveHs(mol)
    except Exception:
        try:
            m = Chem.RemoveHs(mol, sanitize=False)
            Chem.SanitizeMol(m)
            return m
        except Exception:
            return None


def bonds_ok(orig_heavy, relaxed_heavy):
    """True if no original heavy-atom bond stretched beyond BOND_TOL after relaxation."""
    if orig_heavy is None or relaxed_heavy is None:
        return False
    if orig_heavy.GetNumAtoms() != relaxed_heavy.GetNumAtoms():
        return False
    co, cr = orig_heavy.GetConformer(), relaxed_heavy.GetConformer()
    for b in orig_heavy.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        do = co.GetAtomPosition(i).Distance(co.GetAtomPosition(j))
        dr = cr.GetAtomPosition(i).Distance(cr.GetAtomPosition(j))
        if dr - do > BOND_TOL:
            return False
    return True


def load_joined():
    """key=(method,split,smi,idx) -> {unrel(heavy), relaxed(heavy), converged}."""
    unrel = {}
    for f in sorted(glob.glob(os.path.join(GATHER, "shard_*.pkl"))):
        for r in pickle.load(open(f, "rb")):
            unrel[(r["method"], r["split"], r["smi"], r["idx"])] = r["mol"]  # heavy already
    joined = {}
    for f in sorted(glob.glob(os.path.join(RELAXED, "shard_*.pkl"))):
        for r in pickle.load(open(f, "rb")):
            key = (r["method"], r["split"], r["smi"], r["idx"])
            joined[key] = {
                "unrel": unrel.get(key),
                "relaxed": heavy(r["mol"]),
                "converged": r.get("converged", False),
            }
    return joined


def _z_stack(mol):
    """Renumbering-aware pucker z-stack for one heavy-atom reference conformer."""
    return torch.stack([ab_to_z(ab) for ab in mol_to_abs(mol)])


def build_gt_reference(joined):
    """Two CREST ground-truth reference ensembles per molecule:

      raw      -- the CREST geometry as sampled (heavy atoms), reference for the UNRELAXED
                  column. Every CREST conformer is kept (they are intact by construction).
      relaxed  -- the MACE-relaxed CREST geometry (heavy atoms), reference for the RELAXED
                  column. Minima whose bonds dissociated during relaxation are dropped.

    Each is a dict smi -> ([mols], [z_stacks]). Returns (raw_mols, raw_z, rel_mols, rel_z, cnt).
    """
    by_smi = defaultdict(dict)
    for (method, split, smi, idx), v in joined.items():
        if method == "GT":
            by_smi[smi][idx] = v

    raw_mols, raw_z, rel_mols, rel_z = {}, {}, {}, {}
    cnt = dict(total=0, raw_kept=0, rel_kept=0, dissociated=0, zfail=0)
    for smi, byidx in by_smi.items():
        rm, rz, xm, xz = [], [], [], []
        for idx in sorted(byidx):
            v = byidx[idx]
            cnt["total"] += 1
            # raw CREST reference (unrelaxed column) -- no bond filter, CREST is intact
            raw = heavy(v["unrel"])
            if raw is not None:
                try:
                    z = _z_stack(raw)
                except Exception:
                    cnt["zfail"] += 1
                else:
                    rm.append(raw); rz.append(z); cnt["raw_kept"] += 1
            # MACE-relaxed reference (relaxed column) -- drop dissociated minima
            if v["relaxed"] is None:
                continue
            if not bonds_ok(v["unrel"], v["relaxed"]):
                cnt["dissociated"] += 1
                continue
            try:
                z = _z_stack(v["relaxed"])
            except Exception:
                cnt["zfail"] += 1
                continue
            xm.append(v["relaxed"]); xz.append(z); cnt["rel_kept"] += 1
        if rm:
            raw_mols[smi] = rm; raw_z[smi] = rz
        if xm:
            rel_mols[smi] = xm; rel_z[smi] = xz
    return raw_mols, raw_z, rel_mols, rel_z, cnt


def build_samples(joined, method, split):
    """smi -> {mol_unrelaxed:[heavy], mol_relaxed:[heavy]} paired; drop pairs w/ failed relax."""
    by_smi = defaultdict(dict)
    for (m, s, smi, idx), v in joined.items():
        if m == method and s == split:
            by_smi[smi][idx] = v
    out, dropped = {}, 0
    for smi, byidx in by_smi.items():
        unr, rel = [], []
        for idx in sorted(byidx):
            v = byidx[idx]
            if v["unrel"] is None or v["relaxed"] is None:
                dropped += 1
                continue
            unr.append(v["unrel"]); rel.append(v["relaxed"])
        if unr:
            out[smi] = {"mol_unrelaxed": unr, "mol_relaxed": rel}
    return out, dropped


# --- metric core -----------------------------------------------------------------------
# One sample set vs one reference, parallelised over the reference conformers. The pool
# workers read the geometry from module globals set by _init_scorer (avoids re-pickling the
# reference for every job).
_REF_MOLS = _REF_Z = _SAMPLES = None


def _init_scorer(ref_mols, ref_z, samples):
    global _REF_MOLS, _REF_Z, _SAMPLES
    _REF_MOLS, _REF_Z, _SAMPLES = ref_mols, ref_z, samples


def _score_row(job):
    """RMSD and ring-pucker RMSE of every sample against one reference conformer."""
    smi, i_ref = job
    ref_mol, ref_z = _REF_MOLS[smi][i_ref], _REF_Z[smi][i_ref]
    samples = _SAMPLES[smi]
    rmsd = [AllChem.GetBestRMS(ref_mol, s) for s in samples]        # heavy-atom, automorphism-aware
    rmse = [calc_min_rmse(mol_to_z(s), ref_z) for s in samples]     # min over ref renumberings
    return smi, i_ref, rmsd, rmse


def _geom_hash(samples, ref_mols, ref_z):
    """Stable digest of the sample + reference geometry that fully determines the matrices,
    so the (expensive) GetBestRMS result is cached and reused verbatim across reruns."""
    h = hashlib.sha1()
    for smi in sorted(samples):
        h.update(smi.encode())
        for m in ref_mols[smi]:
            h.update(np.round(m.GetConformer().GetPositions(), 4).astype(np.float32).tobytes())
        for zs in ref_z[smi]:
            h.update(np.ascontiguousarray(zs.numpy(), dtype=np.float32).round(4).tobytes())
        for m in samples[smi]:
            h.update(np.round(m.GetConformer().GetPositions(), 4).astype(np.float32).tobytes())
    return h.hexdigest()[:12]


def score(samples, ref_mols, ref_z, tag):
    """(n_ref, n_sample) RMSD and RMSE matrices for `samples` vs the given reference.

    `samples` is smi -> [heavy mols]; `ref_mols`/`ref_z` are the reference ensembles.
    Returns smi -> {n_true, n_sample, rmsd, rmse}. Content-addressed cache keyed by `tag`
    plus the geometry digest.
    """
    cache_path = os.path.join(CACHE_DIR, f"{tag}_{_geom_hash(samples, ref_mols, ref_z)}.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    out, jobs = {}, []
    for smi in samples:
        n_ref, n_smp = len(ref_mols[smi]), len(samples[smi])
        out[smi] = {
            "n_true": n_ref, "n_sample": n_smp,
            "rmsd": np.full((n_ref, n_smp), np.nan),
            "rmse": np.full((n_ref, n_smp), np.nan),
        }
        jobs += [(smi, i) for i in range(n_ref)]

    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", min(8, cpu_count())))
    with Pool(nproc, initializer=_init_scorer, initargs=(ref_mols, ref_z, samples)) as pool:
        for smi, i_ref, rmsd, rmse in pool.imap_unordered(_score_row, jobs):
            out[smi]["rmsd"][i_ref, :] = rmsd
            out[smi]["rmse"][i_ref, :] = rmse

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(out, f)
    return out


def _labelled(scored, kind):
    """Relabel a `score` result's generic rmsd/rmse keys to the '<metric>_<kind>' keys that
    get_stats_and_print / dump_min_distance_vectors expect (kind = 'unrelaxed' | 'relaxed')."""
    return {
        smi: {"n_true": r["n_true"], "n_sample": r["n_sample"],
              f"rmsd_{kind}": r["rmsd"], f"rmse_{kind}": r["rmse"]}
        for smi, r in scored.items()
    }


def eval_method_split(joined, method, split, raw_mols, raw_z, rel_mols, rel_z):
    """Per-split stats for one method: the UNRELAXED samples scored against the raw CREST
    reference and the MACE-RELAXED samples against the MACE-relaxed reference."""
    with open(f"{DATA}/dictionaries/random_split_{split}_smiles.json") as f:
        test_set = set(json.load(f)["test"])
    paired, dropped = build_samples(joined, method, split)

    # Restrict to this split's test molecules (excluding 4-membered rings), then split the
    # paired samples into the two half-columns, each capped at min(50, 2*n_true) using its
    # own reference's CREST multiplicity -- the same cap the paper uses.
    unrel_samples, rel_samples = {}, {}
    for smi in paired:
        if smi not in test_set:
            continue
        m0 = Chem.MolFromSmiles(smi)
        if m0 is None or m0.GetNumAtoms() == 4:
            continue
        if smi in raw_mols:
            n_exp = min(MAX_CONFS, 2 * len(raw_mols[smi]))
            unrel_samples[smi] = paired[smi]["mol_unrelaxed"][:n_exp]
        if smi in rel_mols:
            n_exp = min(MAX_CONFS, 2 * len(rel_mols[smi]))
            rel_samples[smi] = paired[smi]["mol_relaxed"][:n_exp]

    if not unrel_samples and not rel_samples:
        return None, dropped

    unrel = _labelled(score(unrel_samples, raw_mols, raw_z, f"{method}_{split}_unrel"), "unrelaxed") \
        if unrel_samples else {}
    relx = _labelled(score(rel_samples, rel_mols, rel_z, f"{method}_{split}_relax"), "relaxed") \
        if rel_samples else {}

    # Per-conformer nearest-neighbour distances for the cutoff-sensitivity figure. The two
    # columns can cover slightly different molecule sets; dump_min_distance_vectors reads each
    # label independently, so a merged dict with whichever labels a molecule has is fine.
    merged = {}
    for smi in set(unrel) | set(relx):
        merged[smi] = {**relx.get(smi, {}), **unrel.get(smi, {})}
    dump_min_distance_vectors(
        merged, os.path.join(MINDIST_OUT, f"{NAME_MAP.get(method, method)}_{split}.pkl")
    )

    stats = {}
    stats.update(get_stats_and_print("rmsd_unrelaxed", THRESHOLDS, unrel))
    stats.update(get_stats_and_print("rmse_unrelaxed", THRESHOLDS, unrel))
    stats.update(get_stats_and_print("rmsd_relaxed", THRESHOLDS, relx))
    stats.update(get_stats_and_print("rmse_relaxed", THRESHOLDS, relx))
    stats["_n_mols"] = len(unrel)
    return stats, dropped


def main():
    joined = load_joined()
    raw_mols, raw_z, rel_mols, rel_z, gtcnt = build_gt_reference(joined)
    print(f"GT reference: raw CREST {gtcnt['raw_kept']} confs (unrelaxed column), "
          f"MACE-relaxed {gtcnt['rel_kept']} confs (relaxed column; "
          f"dropped dissociated={gtcnt['dissociated']} zfail={gtcnt['zfail']}) "
          f"over {len(raw_mols)} molecules", flush=True)

    # per method: average each stat across splits
    rows = []
    per_split = {}  # method -> {split: full per-split stats dict}  (for mean+/-sem tables)
    for method in METHODS:
        acc = defaultdict(list)
        per_split[method] = {}
        tot_drop = 0
        for split in SPLITS:
            stats, dropped = eval_method_split(joined, method, split, raw_mols, raw_z, rel_mols, rel_z)
            tot_drop += dropped
            if stats:
                per_split[method][split] = stats
                for k, v in stats.items():
                    acc[k].append(v)
        if not acc:
            print(f"{method}: no results"); continue
        agg = {k: float(np.mean(v)) for k, v in acc.items()}

        def g(label, kind, side):  # mean coverage at the anchor threshold
            return agg.get(f"{label}_mean_coverage_{side}_{ANCHOR}", float("nan"))
        row = dict(
            method=method, n_mols=int(np.mean(acc["_n_mols"])), dropped_pairs=tot_drop,
            # Table 2 (atomic RMSD) coverage @0.1, recall/precision, unrelaxed|MACE
            rmsd_unrel_cov_recall=round(g("rmsd_unrelaxed", "cov", "recall"), 1),
            rmsd_unrel_cov_prec=round(g("rmsd_unrelaxed", "cov", "precision"), 1),
            rmsd_mace_cov_recall=round(g("rmsd_relaxed", "cov", "recall"), 1),
            rmsd_mace_cov_prec=round(g("rmsd_relaxed", "cov", "precision"), 1),
            rmsd_unrel_amr_recall=round(agg.get("rmsd_unrelaxed_mean_amr_recall", float("nan")), 3),
            rmsd_mace_amr_recall=round(agg.get("rmsd_relaxed_mean_amr_recall", float("nan")), 3),
            # Table 1 (ring-pucker RMSE) coverage @0.1
            rmse_unrel_cov_recall=round(g("rmse_unrelaxed", "cov", "recall"), 1),
            rmse_mace_cov_recall=round(g("rmse_relaxed", "cov", "recall"), 1),
            rmse_unrel_cov_prec=round(g("rmse_unrelaxed", "cov", "precision"), 1),
            rmse_mace_cov_prec=round(g("rmse_relaxed", "cov", "precision"), 1),
        )
        rows.append(row)
        print(f"{method:16s} n={row['n_mols']:3d}  RMSD cov@0.1 unrel/MACE "
              f"R {row['rmsd_unrel_cov_recall']}/{row['rmsd_mace_cov_recall']}  "
              f"P {row['rmsd_unrel_cov_prec']}/{row['rmsd_mace_cov_prec']}  | "
              f"pucker R {row['rmse_unrel_cov_recall']}/{row['rmse_mace_cov_recall']}", flush=True)

    if not rows:
        print("\nNo results (reference/samples empty) -- are the gathered + MACE-relaxed "
              "shards present? (GT records are relaxed last in each shard.)")
        return
    out = os.path.join(HERE, "mace_table.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    pickle.dump({"rows": rows, "gt": gtcnt}, open(os.path.join(HERE, "mace_table.pkl"), "wb"))
    # raw per-split stats so mean+/-sem tables (paper Tables 6/7) need no recompute
    pickle.dump({"splits": SPLITS, "anchor": ANCHOR, "per_split": per_split},
                open(os.path.join(HERE, "mace_table_persplit.pkl"), "wb"))
    print(f"wrote mace_table_persplit.pkl (raw per-split stats for SE tables)")
    print(f"\nwrote {out}  (anchor threshold {ANCHOR} A; coverage = % within cutoff)")


if __name__ == "__main__":
    main()
