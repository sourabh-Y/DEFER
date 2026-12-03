"""
make_figures.py - accuracy-rejection curves for every dataset, confidence vs. variance.

Run from the folder that contains runs/:
    python make_figures.py
Writes figs/rejection_curves.pdf (and .png).
Solid lines: confidence score (1 - max prob); dashed lines: predictive variance.
Mean over seeds (ensembles: over disjoint ensembles); shaded band = +/- 1 std.
"""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from significance import load_runs
from defer_exp import rejection_curve

DATASETS = [("wikihades", "Wiki-Hades"), ("factchd", "FactCHD"), ("dialogue", "HaluEval-Dialogue"),
            ("general", "HaluEval-General"), ("qa", "HaluEval-QA"), ("summ", "HaluEval-Summ.")]
METHODS = [("det", "Deterministic", "#4C566A"), ("mcd", "MC dropout", "#D08770"),
           ("ens", "Deep ensemble", "#5E81AC"), ("bayes", "Variational", "#A3BE8C")]


def _curves(runs, score):
    acc = []
    for r in runs:
        if score not in r["scores"]:
            return None, None
        rates, a = rejection_curve(r["correct"], r["scores"][score])
        acc.append(a)
    return rates * 100, np.array(acc) * 100


def main(runs_dir="runs", out_dir="figs"):
    roots = {os.path.basename(os.path.dirname(os.path.dirname(p))).lower(): os.path.dirname(p)
             for p in glob.glob(os.path.join(runs_dir, "*", "*", "final_runs.json")) if "_smoke" not in p}
    present = [(k, n) for k, n in DATASETS if k in roots]
    cols = 3
    rows = int(np.ceil(len(present) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.1 * rows), squeeze=False)
    for ax, (key, name) in zip(axes.ravel(), present):
        R = load_runs(roots[key])
        for m, label, color in METHODS:
            if m not in R:
                continue
            for score, ls in (("msp", "-"), ("var", "--")):
                x, acc = _curves(R[m], score)
                if acc is None:
                    continue
                mu, sd = acc.mean(0), acc.std(0)
                ax.plot(x, mu, ls, color=color, lw=1.6,
                        label=f"{label} ({'confidence' if score == 'msp' else 'variance'})")
                ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.12, lw=0)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Rejection rate (%)", fontsize=9)
        ax.set_ylabel("Accuracy on retained (%)", fontsize=9)
        ax.grid(alpha=0.3, lw=0.5)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(present):]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, "rejection_curves.pdf"))
    fig.savefig(os.path.join(out_dir, "rejection_curves.png"), dpi=200)
    print(f"Saved {out_dir}/rejection_curves.pdf")


if __name__ == "__main__":
    main()
