"""Aggregate the benchmark (no GPU, no MIMIC data needed: reads results/benchmark/*.json only).

    python scripts/aggregate_benchmark.py            # writes report/tables/*.tex, report/figures/*.pdf,
                                                     # results/benchmark_summary.csv
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rarepred.aggregate import latex_depth, latex_main, load_runs, summarise  # noqa: E402
from rarepred.bench import MODELS  # noqa: E402

RES = ROOT / "results" / "benchmark" / "gemfix"
TAB, FIG = ROOT / "report" / "tables", ROOT / "report" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False})
FAM_COL = {"baseline": "#9c9c9c", "recurrent": "#f2a600", "transformer": "#257de0", "knowledge": "#00b894",
           "deep": "#6a4ce2", "looped": "#f47230", "adaptive": "#e24d8b"}

runs = load_runs(RES)
summary = summarise(runs)
summary.to_csv(ROOT / "results" / "benchmark_summary.csv")
latex_main(summary, TAB / "benchmark_main.tex")
latex_depth(summary, TAB / "benchmark_depth.tex")
print(f"{len(runs)} runs, {runs.model.nunique()} models; seeds per model: "
      + ", ".join(f"{m} {int(n)}" for m, n in summary.n_seeds.items()))

# --- Figure: dot plot, overall vs rarest quartile ------------------------------------------------------------
order = summary.sort_values("sample_auprc:mean").index
order = [m for m in order if m != "label_prior"]
fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.4), sharey=True)
panels = [("sample_auprc", "(a) sample-AUPRC, all labels"),
          ("sample_auprc[Q1 (rarest)]", "(b) sample-AUPRC, rarest quartile"),
          ("label_auprc[Q1 (rarest)]", "(c) label-AUPRC, rarest quartile")]
y = np.arange(len(order))
for ax, (k, title) in zip(axes, panels):
    m = summary.loc[order, f"{k}:mean"].values
    s = np.nan_to_num(summary.loc[order, f"{k}:sd"].values)
    cols = [FAM_COL[MODELS[n][0]] for n in order]
    ax.hlines(y, m - s, m + s, color="#bbbbbb", lw=1.2)
    ax.scatter(m, y, c=cols, s=22, zorder=3)
    ref = summary.loc["transformer", f"{k}:mean"]
    ax.axvline(ref, color="#257de0", lw=0.8, ls="--")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(y, order)
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAM_COL.items()]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7.5, bbox_to_anchor=(0.55, -0.02))
plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.savefig(FIG / "benchmark_dotplot.pdf", bbox_inches="tight")

# --- Figure: accuracy by exit depth (adaptive models, mean over seeds) -------------------------------------
ad = [n for n in summary.index if MODELS[n][0] == "adaptive"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
pal = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600"]
for i, n in enumerate(ad):
    a = [summary.loc[n, f"depth{t}:sample_auprc:mean"] for t in (1, 2, 3, 4)]
    q = [summary.loc[n, f"depth{t}:Q1:mean"] for t in (1, 2, 3, 4)]
    axes[0].plot([1, 2, 3, 4], a, marker="o", ms=3, lw=1.6, color=pal[i], label=n)
    axes[1].plot([1, 2, 3, 4], q, marker="o", ms=3, lw=1.6, color=pal[i])
axes[0].set_title("(a) all labels", loc="left")
axes[1].set_title("(b) rarest quartile", loc="left")
for ax in axes:
    ax.set_xlabel("block applications at exit")
    ax.set_xticks([1, 2, 3, 4])
axes[0].set_ylabel("test sample-AUPRC")
axes[0].legend(fontsize=6.5)
plt.tight_layout()
plt.savefig(FIG / "benchmark_depth_curves.pdf", bbox_inches="tight")

# --- Adaptive exit table ------------------------------------------------------------------------------------
lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"model & full depth & adaptive & $\Delta$ & compute saved & exit depth, Q1 samples & exit depth, others\\",
         r"\midrule"]
for n in ad:
    r = summary.loc[n]
    full = r["sample_auprc:mean"]
    a = r["entropy@m:sample_auprc:mean"]
    lines.append(f"\\texttt{{{n.replace('_', chr(92) + '_')}}} & {full:.3f} & {a:.3f} & {a - full:+.3f} & "
                 f"{100 * (1 - r['entropy@m:mean_depth:mean'] / 4):.0f}\\% & {r['entropy@m:depth_q1:mean']:.2f} & "
                 f"{r['entropy@m:depth_other:mean']:.2f}\\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "benchmark_adaptive.tex").write_text("\n".join(lines) + "\n")
print("written:", sorted(p.name for p in TAB.glob("benchmark_*.tex")), "and figures in", FIG)
