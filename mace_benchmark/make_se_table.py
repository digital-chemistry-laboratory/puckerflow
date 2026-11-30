"""
Build the mean +/- sem coverage tables (paper Tables 6 & 7 style) from the MACE
benchmark, reading the raw per-split stats dumped by compute_coverage_metrics.py.

SEM convention is identical to the paper's make_latex_table.format_multiindex_table_with_error:
pandas .sem() = std(ddof=1)/sqrt(n) across the 5 random-split runs; coverage formatted as
"{mean:.1f} $\\pm$ {sem:.1f}", AMR as "{mean:.2f} $\\pm$ {sem:.3f}", with the same
(State, Metric, Type) MultiIndex column layout.

  RMSE table -> ring-pucker  (paper Table ~6)
  RMSD table -> atomic        (paper Table ~7)

Run from the repository root in the mace env, after compute_coverage_metrics.py has written
analysis/mace_benchmark/mace_table_persplit.pkl.
"""
import os
import pickle

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PERSPLIT = os.path.join(HERE, "mace_table_persplit.pkl")

# pretty labels for the tables; order = table row order (matches the paper)
LABELS = {
    "puckerflow": "PuckerFlow",
    "rdkit_ST_true": "RDKit ETKDG (Small Cycles)",
    "rdkit_ST_false": "RDKit ETKDG",
    "rdkit_kdg": "RDKit KDG",
    "ml-mcf": "MCF",
    "geodiff": "GeoDiff",
}


def col_mapping(prefix):
    """flat stat key -> (State, Metric, Type), matching the paper's table."""
    return {
        f"{prefix}_unrelaxed_mean_amr_precision": ("Unrelaxed", "Precision", "AMR"),
        f"{prefix}_unrelaxed_mean_coverage_precision_0.1": ("Unrelaxed", "Precision", "Coverage"),
        f"{prefix}_unrelaxed_mean_amr_recall": ("Unrelaxed", "Recall", "AMR"),
        f"{prefix}_unrelaxed_mean_coverage_recall_0.1": ("Unrelaxed", "Recall", "Coverage"),
        f"{prefix}_relaxed_mean_amr_precision": ("Relaxed", "Precision", "AMR"),
        f"{prefix}_relaxed_mean_coverage_precision_0.1": ("Relaxed", "Precision", "Coverage"),
        f"{prefix}_relaxed_mean_amr_recall": ("Relaxed", "Recall", "AMR"),
        f"{prefix}_relaxed_mean_coverage_recall_0.1": ("Relaxed", "Recall", "Coverage"),
    }


def build_per_run_df(per_split):
    """One row per (method, split) with the flat stat columns the col_mapping expects."""
    rows = []
    for method, by_split in per_split.items():
        for split, stats in by_split.items():
            row = {"label": LABELS.get(method, method), "method": method, "split": split}
            row.update(stats)
            rows.append(row)
    return pd.DataFrame(rows)


def make_table(df, prefix):
    mapping = col_mapping(prefix)
    cols = [c for c in mapping if c in df.columns]
    if not cols:
        return None, None, None

    order = pd.Categorical(df["label"], categories=list(LABELS.values()), ordered=True)
    grouped = df.groupby(order, observed=True)
    mean_df = grouped[cols].mean()
    sem_df = grouped[cols].sem()  # std(ddof=1)/sqrt(n) across splits -- same as paper

    formatted = pd.DataFrame(index=mean_df.index, columns=cols)
    for c in cols:
        is_cov = mapping[c][2] == "Coverage"
        formatted[c] = [
            (f"{m:.1f} $\\pm$ {s:.1f}" if is_cov else f"{m:.2f} $\\pm$ {s:.3f}")
            for m, s in zip(mean_df[c], sem_df[c])
        ]

    new_cols = pd.MultiIndex.from_tuples(
        [mapping[c] for c in formatted.columns], names=["State", "Metric", "Type"]
    )
    formatted.columns = new_cols
    formatted = formatted.sort_index(axis=1, level=[0, 1, 2], ascending=[False, True, True])
    formatted.index.name = "Method"

    latex = formatted.to_latex(
        escape=False, multicolumn=True, multirow=True, multicolumn_format="c",
        caption=f"Coverage on the MACE benchmark, mean $\\pm$ sem over 5 random splits "
                f"({'ring-pucker RMSE' if prefix == 'rmse' else 'atomic RMSD'}). "
                f"Coverage at 0.1 {chr(0x212B)}.",
        label=f"tab:results_{prefix}_random_split_sems",
    )

    # tidy CSV: mean & sem side by side, flat columns
    tidy = pd.DataFrame(index=mean_df.index)
    for c in cols:
        st, mt, tp = mapping[c]
        base = f"{st}_{mt}_{tp}".lower()
        tidy[f"{base}_mean"] = mean_df[c].round(3).values
        tidy[f"{base}_sem"] = sem_df[c].round(3).values
    return latex, formatted, tidy


def main():
    if not os.path.exists(PERSPLIT):
        raise SystemExit(f"missing {PERSPLIT} -- run compute_coverage_metrics.py first")
    data = pickle.load(open(PERSPLIT, "rb"))
    per_split = data["per_split"]
    df = build_per_run_df(per_split)
    nseeds = df.groupby("method")["split"].nunique()
    print("splits per method:\n", nseeds.to_string())

    for prefix, tab in (("rmse", "Table 6 (ring-pucker)"), ("rmsd", "Table 7 (atomic)")):
        latex, formatted, tidy = make_table(df, prefix)
        if latex is None:
            print(f"{prefix}: no columns found"); continue
        tex_out = os.path.join(HERE, f"mace_{prefix}_sem.tex")
        csv_out = os.path.join(HERE, f"mace_{prefix}_sem.csv")
        with open(tex_out, "w") as f:
            f.write(latex)
        tidy.to_csv(csv_out)
        print(f"\n=== {tab} : mean +/- sem ===")
        print(formatted.to_string())
        print(f"wrote {tex_out}\nwrote {csv_out}")


if __name__ == "__main__":
    main()
