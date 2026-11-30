"""
Paired heavy-atom displacement: how far does MACE-MH-1 (omol) relaxation move each generated
conformer? For every conformer we compute the heavy-atom RMSD between the UNRELAXED structure
and its OWN MACE-relaxed counterpart (same molecule, same conformer index) -- a *self*-RMSD,
distinct from the coverage AMR (which is a min over an ensemble).

Reuses the existing pairing/RMSD machinery:
  - compute_coverage_metrics.load_joined() : {(method,split,smi,idx): {"unrel", "relaxed", ...}}
  - compute_coverage_metrics.bonds_ok()    : drops dissociated relaxations
  - AllChem.GetBestRMS(RemoveHs(a), RemoveHs(b)) : repo-canonical best-RMS over automorphisms
  - make_se_table.LABELS  : pretty names / row order

Conformer population: test-partition only, all 5 random splits pooled for the 6 generators
(sem = std/sqrt(5) over per-split means). GT (method=="GT", split==-1) is counted once per
split whose test set contains the molecule -- the same multiplicity the generators get from
pooling, so GT has a comparable sem. Also dumps each GT molecule's test-set multiplicity.

Outputs (under analysis/mace_benchmark/):
  unrelaxed_vs_relaxed.csv, gt_test_multiplicity.csv, unrelaxed_vs_relaxed_values.pkl,
  tables/tab_mace_displacement.tex, figures/unrelaxed_vs_relaxed.{png,pdf}

Run from the repository root in the mace env.
"""
import csv
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compute_coverage_metrics import load_joined, bonds_ok  # noqa: E402
from make_se_table import LABELS  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = "./data"
SPLITS = [42, 43, 44, 45, 46]
OUT_CSV = os.path.join(HERE, "unrelaxed_vs_relaxed.csv")
GT_MULT_CSV = os.path.join(HERE, "gt_test_multiplicity.csv")
VALUES_PKL = os.path.join(HERE, "unrelaxed_vs_relaxed_values.pkl")
TEX = os.path.join(HERE, "tables", "tab_mace_displacement.tex")
FIGDIR = os.path.join(HERE, "figures")

# method -> colour (mirrors plot_cutoff_sensitivity.py)
COLORS = {
    "puckerflow": "#d62728", "rdkit_ST_true": "#9467bd", "rdkit_ST_false": "#8c564b",
    "rdkit_kdg": "#7f7f7f", "ml-mcf": "#1f77b4", "geodiff": "#2ca02c",
}

_J = {}  # worker global


def _init(joined):
    _J.update(joined)


def _rmsd(key):
    """Return (method, split, smi, rmsd_or_None, status)."""
    rec = _J[key]
    method, split, smi, _ = key
    u, r = rec["unrel"], rec["relaxed"]
    if u is None or r is None:
        return (method, split, smi, None, "none")
    if not bonds_ok(u, r):
        return (method, split, smi, None, "broken")
    try:
        d = AllChem.GetBestRMS(Chem.RemoveHs(u), Chem.RemoveHs(r))
        return (method, split, smi, float(d), "ok")
    except Exception:
        return (method, split, smi, None, "fail")


def sem_over_splits(by_split):
    """std(ddof=1)/sqrt(k) over the per-split MEANS (k = #splits present)."""
    means = [np.mean(v) for v in by_split.values() if len(v)]
    if len(means) < 2:
        return float("nan")
    return float(np.std(means, ddof=1) / np.sqrt(len(means)))


def main():
    joined = load_joined()
    keys = list(joined.keys())
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", min(12, cpu_count())))
    print(f"pairs={len(keys)}  nproc={nproc}", flush=True)

    # per generator: split -> [rmsd];  GT: smi -> [rmsd]
    gen = defaultdict(lambda: defaultdict(list))
    gen_drop = defaultdict(Counter)
    gt_by_smi = defaultdict(list)
    gt_drop = Counter()

    with Pool(nproc, initializer=_init, initargs=(joined,)) as pool:
        for method, split, smi, d, status in pool.imap_unordered(_rmsd, keys, chunksize=200):
            if method == "GT":
                if status == "ok":
                    gt_by_smi[smi].append(d)
                else:
                    gt_drop[status] += 1
            else:
                if status == "ok":
                    gen[method][split].append(d)
                else:
                    gen_drop[method][status] += 1

    # test sets per split (for GT test-weighting + multiplicity)
    test_by_split = {}
    for s in SPLITS:
        with open(f"{DATA}/dictionaries/random_split_{s}_smiles.json") as f:
            test_by_split[s] = set(json.load(f)["test"])

    rows = []        # (key, label, n, n_dropped, median, mean, sem, p90)
    values = {}      # label -> np.array(rmsds) for the figure

    # ---- 6 generators ----
    for m in LABELS:  # LABELS order
        by_split = gen.get(m, {})
        allv = np.array([d for v in by_split.values() for d in v], dtype=float)
        if allv.size == 0:
            continue
        rows.append(dict(
            key=m, label=LABELS[m], n=int(allv.size),
            n_dropped=int(sum(gen_drop[m].values())),
            median=float(np.median(allv)), mean=float(np.mean(allv)),
            sem=sem_over_splits(by_split), p90=float(np.percentile(allv, 90)),
        ))
        values[LABELS[m]] = allv

    # ---- GT (CREST): each molecule counted once per test set it appears in, matching the
    # test-set multiplicity the generators get from pooling the 5 splits (gives GT a real sem).
    gt_by_split = {s: [d for smi, ds in gt_by_smi.items() if smi in test_by_split[s]
                       for d in ds] for s in SPLITS}
    gt_all = np.array([d for v in gt_by_split.values() for d in v], dtype=float)
    if gt_all.size:
        rows.append(dict(
            key="GT", label="GT (CREST)", n=int(gt_all.size),
            n_dropped=int(sum(gt_drop.values())),
            median=float(np.median(gt_all)), mean=float(np.mean(gt_all)),
            sem=sem_over_splits(gt_by_split), p90=float(np.percentile(gt_all, 90)),
        ))
        values["GT (CREST)"] = gt_all

    # ---- GT test-set multiplicity ----
    mult = {smi: sum(smi in test_by_split[s] for s in SPLITS) for smi in gt_by_smi}
    with open(GT_MULT_CSV, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["smi", "n_test_appearances"])
        for smi in sorted(mult, key=lambda x: -mult[x]):
            w.writerow([smi, mult[smi]])
    mhist = Counter(mult.values())
    print("\nGT test-set multiplicity (n molecules per #test-sets):",
          {k: mhist[k] for k in sorted(mhist)}, flush=True)

    # ---- write CSV ----
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "label", "n", "n_dropped",
                                          "median", "mean", "sem", "p90"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})
    pickle.dump(values, open(VALUES_PKL, "wb"))

    # ---- stdout summary ----
    print(f"\n{'method':30s} {'n':>6} {'drop':>5} {'median':>8} {'mean':>8} {'sem':>7} {'p90':>7}")
    for r in rows:
        sem = "  --  " if np.isnan(r["sem"]) else f"{r['sem']:.4f}"
        print(f"{r['label']:30s} {r['n']:6d} {r['n_dropped']:5d} "
              f"{r['median']:8.4f} {r['mean']:8.4f} {sem:>7} {r['p90']:7.4f}", flush=True)

    write_tex(rows)
    plot_ecdf(values, rows)
    print(f"\nwrote {OUT_CSV}\nwrote {GT_MULT_CSV}\nwrote {VALUES_PKL}", flush=True)


def write_tex(rows):
    os.makedirs(os.path.dirname(TEX), exist_ok=True)
    gen_rows = [r for r in rows if r["key"] in LABELS]
    best_med = min(r["median"] for r in gen_rows)
    best_mean = min(r["mean"] for r in gen_rows)

    def fmt_med(r):
        s = f"{r['median']:.3f}"
        return (rf"\textbf{{{s}}}" if r["key"] in LABELS and r["median"] == best_med else s)

    def fmt_mean(r):
        if np.isnan(r["sem"]):
            body = f"{r['mean']:.3f}"
        else:
            body = f"{r['mean']:.3f} $\\pm$ {r['sem']:.3f}"
        if r["key"] in LABELS and r["mean"] == best_mean:
            body = rf"\textbf{{{body}}}"
        return body

    def rowlabel(r):
        return r"\textbf{\name{} (ours)}" if r["key"] == "puckerflow" else r["label"]

    lines = [
        r"\begin{table}[h]", r"  \centering", r"  \small",
        r"  \begin{tabular}{lcc}", r"    \toprule",
        r"    Method & Median (\AA) & Mean $\pm$ sem (\AA) \\", r"    \midrule",
    ]
    for r in gen_rows:
        lines.append(f"    {rowlabel(r)} & {fmt_med(r)} & {fmt_mean(r)} \\\\")
    lines.append(r"    \midrule")
    for r in rows:
        if r["key"].startswith("GT"):
            lines.append(f"    {r['label']} & {fmt_med(r)} & {fmt_mean(r)} \\\\")
    lines += [
        r"    \bottomrule", r"  \end{tabular}", r"  \vspace{2px}",
        r"  \caption{\centering{Quantitative benchmarking of the geometric displacement induced "
        r"by relaxation, measured as the heavy-atom RMSD between each generated conformer and its "
        r"MACE-MH-1 (omol head) relaxed counterpart. All methods are trained and evaluated on the "
        r"preprocessed dataset derived from Folmsbee \textit{et al.} "
        r"\cite{folmsbee_systematic_2023} (see Sec.~\ref{sec:data_methodology}), with results over "
        r"five random data splits. We report the median and mean displacement, with the standard "
        r"error of the mean across splits; the smallest displacement among the generators is "
        r"highlighted in bold. GT denotes the CREST reference conformers.}}",
        r"  \label{tab:mace_displacement}", r"\end{table}",
    ]
    with open(TEX, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {TEX}", flush=True)


def plot_ecdf(values, rows):
    os.makedirs(FIGDIR, exist_ok=True)
    label_by_key = {r["key"]: r["label"] for r in rows}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in LABELS:
        lab = label_by_key.get(m)
        if lab not in values:
            continue
        v = np.sort(values[lab])
        y = np.arange(1, v.size + 1) / v.size
        ax.plot(v, y, color=COLORS.get(m, "#333333"), lw=1.8,
                label=("PuckerFlow (ours)" if m == "puckerflow" else LABELS[m]))
    if "GT (CREST)" in values:
        v = np.sort(values["GT (CREST)"])
        y = np.arange(1, v.size + 1) / v.size
        ax.plot(v, y, color="black", lw=1.8, ls="--", label="GT (CREST)")
    ax.axvline(0.1, color="grey", ls=":", lw=1.0)
    ax.text(0.1, 0.03, " 0.1 Å", color="grey", fontsize=8, ha="left")
    ax.set_xlim(0, 0.35)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Heavy-atom RMSD, unrelaxed → MACE-relaxed (Å)")
    ax.set_ylabel("Cumulative fraction of conformers")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"unrelaxed_vs_relaxed.{ext}"), dpi=200)
    print(f"wrote {FIGDIR}/unrelaxed_vs_relaxed.{{png,pdf}}", flush=True)


if __name__ == "__main__":
    main()
