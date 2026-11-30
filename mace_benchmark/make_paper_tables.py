"""
Emit the 4 MACE-benchmark tables in the manuscript's own booktabs/cmidrule format:
  tab_mace_rmse.tex       ring-pucker RMSE, mean only        (main-text style, cf. Table 1)
  tab_mace_rmsd.tex       atomic RMSD,    mean only          (main-text style, cf. Table 2)
  tab_mace_rmse_sem.tex   ring-pucker RMSE, mean +/- sem     (SI/landscape style, cf. Table 6)
  tab_mace_rmsd_sem.tex   atomic RMSD,    mean +/- sem       (SI/landscape style, cf. Table 7)

Reads mace_rmse_sem.csv / mace_rmsd_sem.csv (produced by make_se_table.py; they carry both
_mean and _sem for every cell). "Relaxed with MMFF" -> "Relaxed with MACE-MH-1".
Bold = best, underline = second best per column (mean-only tables only, computed on the
displayed rounded values, matching the paper); sem tables decorate only the PuckerFlow row.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "tables")

ORDER = ["PuckerFlow", "RDKit ETKDG (Small Cycles)", "RDKit ETKDG",
         "RDKit KDG", "MCF", "GeoDiff"]
ROWLABEL = {"PuckerFlow": r"\textbf{\name{} (ours)}"}  # others printed verbatim

# (column base, is_amr) in the manuscript's left-to-right order
COLS = [
    ("unrelaxed_precision_amr", True), ("unrelaxed_precision_coverage", False),
    ("unrelaxed_recall_amr", True),    ("unrelaxed_recall_coverage", False),
    ("relaxed_precision_amr", True),   ("relaxed_precision_coverage", False),
    ("relaxed_recall_amr", True),      ("relaxed_recall_coverage", False),
]

HEADER = r"""  \centering
  \small
  \begin{tabular}{lcccccccc}
    \multirow{3}{*} & \multicolumn{4}{c}{(a) Unrelaxed} & \multicolumn{4}{c}{(b) Relaxed with MACE-MH-1} \\
    \cmidrule(lr){2-5} \cmidrule(lr){6-9}
    & \multicolumn{2}{c}{Precision} & \multicolumn{2}{c}{Recall} & \multicolumn{2}{c}{Precision} & \multicolumn{2}{c}{Recall} \\
    \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}
    Method & \shortstack{AMR\\(\AA) $\downarrow$} & \shortstack{Coverage\\(\%) $\uparrow$} & \shortstack{AMR \\ (\AA)$ \downarrow$} & \shortstack{Coverage\\(\%) $\uparrow$} & \shortstack{AMR\\(\AA) $\downarrow$} & \shortstack{Coverage\\(\%) $\uparrow$} & \shortstack{AMR \\ (\AA) $\downarrow$} & \shortstack{Coverage\\(\%) $\uparrow$} \\
    \cmidrule(l){1-1} \cmidrule(lr){2-5} \cmidrule(lr){6-9}"""

FOOTER = r"""    \cmidrule(l){1-1} \cmidrule(lr){2-5} \cmidrule(lr){6-9}
  \end{tabular}"""


def _decorate(rows, base, is_amr):
    """Return {label: latex} with bold(best)/underline(2nd) on rounded display values."""
    disp = {lab: (f"{v:.2f}" if is_amr else f"{v:.1f}") for lab, v in rows.items()}
    vals = sorted({float(d) for d in disp.values()}, reverse=not is_amr)  # best first
    best = vals[0] if vals else None
    second = vals[1] if len(vals) > 1 else None
    out = {}
    for lab, d in disp.items():
        fv = float(d)
        if best is not None and fv == best:
            out[lab] = rf"\textbf{{{d}}}"
        elif second is not None and fv == second:
            out[lab] = rf"\underline{{{d}}}"
        else:
            out[lab] = d
    return out


def build(df, with_sem):
    cells = {}  # (label, colbase) -> latex string
    for base, is_amr in COLS:
        means = {r["Method"]: r[f"{base}_mean"] for _, r in df.iterrows()}
        if with_sem:
            for lab, m in means.items():
                s = df.loc[df["Method"] == lab, f"{base}_sem"].iloc[0]
                cells[(lab, base)] = (f"{m:.2f} $\\pm$ {s:.3f}" if is_amr
                                      else f"{m:.1f} $\\pm$ {s:.1f}")
        else:
            for lab, d in _decorate(means, base, is_amr).items():
                cells[(lab, base)] = d

    lines = []
    for lab in ORDER:
        if lab not in set(df["Method"]):
            continue
        label = ROWLABEL.get(lab, lab)
        row = [cells[(lab, base)] for base, _ in COLS]
        lines.append("    " + " & ".join([label] + row) + r" \\")
    return "\n".join(lines)


def wrap(body, metric, with_sem):
    if metric == "rmse":
        cap = (r"\centering{Quantitative benchmarking on the ring puckering, \textit{i.e.}, "
               r"the atomic displacements from the mean plane (see "
               r"Fig.~\ref{fig:methods_model_overview}a). All methods are trained and evaluated "
               r"on the preprocessed dataset derived from Folmsbee \textit{et al.} "
               r"\cite{folmsbee_systematic_2023} (see Sec.~\ref{sec:data_methodology}), with "
               r"results averaged over five random data splits. We report the RMSD precision "
               r"and recall for (a) unrelaxed and (b) relaxed structures in terms of Average "
               r"Minimum RMSD (AMR) and coverage (0.1~\AA{} threshold). The best performing "
               r"model is highlighted in bold, the second best underlined.}")
    else:
        metricname = "atomic position RMSD" + (" including standard errors" if with_sem else "")
        cap = (r"\centering{Quantitative benchmarking on the " + metricname + r". All methods "
               r"are trained and evaluated on the preprocessed dataset derived from Folmsbee "
               r"\textit{et al.} \cite{folmsbee_systematic_2023} (see "
               r"Sec.~\ref{sec:data_methodology}), with results averaged over five random data "
               r"splits. We report precision and recall for (a) unrelaxed and (b) relaxed "
               r"structures in terms of Average Minimum RMSD (AMR) and coverage (0.1~\AA{} "
               r"threshold). The best performing model is highlighted in bold, the second best "
               r"underlined.}")
    label = f"tab:results_{metric}_random_split" + ("_sems" if with_sem else "")
    inner = HEADER + "\n" + body + "\n" + FOOTER
    tab = ("\\begin{table}[h]\n" + inner + "\n  \\vspace{2px}\n  \\caption{" + cap +
           "}\n  \\label{" + label + "}\n\\end{table}")
    if with_sem:
        tab = "\\begin{landscape}\n\\begin{table}\n" + inner + \
              "\n  \\vspace{2px}\n  \\caption{" + cap + "}\n  \\label{" + label + \
              "}\n\\end{table}\n\\end{landscape}"
    return tab


# order + heading for the single copy-paste document
COMBINED_ORDER = [
    ("tab_mace_rmse.tex", "Ring puckering (RMSE) coverage -- main"),
    ("tab_mace_rmsd.tex", "Atomic position RMSD coverage -- main"),
    ("tab_mace_displacement.tex", "Unrelaxed to MACE-relaxed heavy-atom displacement"),
    ("tab_mace_rmse_sem.tex", "Ring puckering (RMSE) coverage with standard errors -- landscape"),
    ("tab_mace_rmsd_sem.tex", "Atomic position RMSD coverage with standard errors -- landscape"),
]


def write_combined():
    """Concatenate every MACE table into one paste-ready all_mace_tables.tex."""
    parts = [
        "% ============================================================",
        "% MACE benchmark tables -- single copy-paste block.",
        "% Requires (already in the manuscript preamble): booktabs, multirow,",
        "% array, pdflscape, and the \\name and \\AA macros.",
        "% ============================================================",
    ]
    for fname, desc in COMBINED_ORDER:
        p = os.path.join(OUTDIR, fname)
        if not os.path.exists(p):
            print(f"  (combined) skip missing {fname}")
            continue
        parts.append(f"\n% ---- {desc}  [{fname}] ----")
        parts.append(open(p).read().rstrip())
    out = os.path.join(OUTDIR, "all_mace_tables.tex")
    with open(out, "w") as f:
        f.write("\n".join(parts) + "\n")
    print(f"wrote {out}")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    for metric in ("rmse", "rmsd"):
        df = pd.read_csv(os.path.join(HERE, f"mace_{metric}_sem.csv"))
        for with_sem in (False, True):
            tex = wrap(build(df, with_sem), metric, with_sem)
            name = f"tab_mace_{metric}" + ("_sem" if with_sem else "") + ".tex"
            with open(os.path.join(OUTDIR, name), "w") as f:
                f.write(tex + "\n")
            print(f"wrote {os.path.join(OUTDIR, name)}")
    write_combined()  # bundles the 4 above + tab_mace_displacement.tex


if __name__ == "__main__":
    main()
