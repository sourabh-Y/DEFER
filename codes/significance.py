"""
significance.py - paired significance tests for the DEFER study.

Run from the folder that contains runs/ (after all datasets have finished):
    python significance.py            # or: from significance import run; run()

Method: paired bootstrap over TEST EXAMPLES (B resamples). In every resample the same
examples are used for all runs being compared; the statistic is the difference of the
seed-averaged metric (A - B). Two-sided p = 2 * min(P(diff <= 0), P(diff >= 0)).
Holm correction is applied across datasets within each comparison.
For score comparisons inside one method (same runs, different score) a paired t-test
across seeds is also reported.

Comparisons
  scores   : within mcd / ens / bayes   -> confidence vs variance, variance vs mutual information (E-AURC)
  methods  : mcd / ens / bayes vs det   -> accuracy, E-AURC (confidence score for all), ECE
  calib    : det_ts vs det              -> ECE, NLL
Writes tables/significance.csv and tables/significance_summary.csv
"""
import os, json, glob
import numpy as np
import pandas as pd
from scipy import stats

from defer_exp import uncertainty_scores, apply_temperature, tag_of, ece_score, EPS


# ---------------------------------------------------------------- loading
def load_runs(root):
    """method -> list of dicts {probs: [T,N,2], y: [N]} for the test set."""
    sel = json.load(open(os.path.join(root, "selected_configs.json")))["selected"]
    rows = json.load(open(os.path.join(root, "final_runs.json")))
    out = {}

    def pred(method, seed):
        d = os.path.join(root, "final", method, tag_of(method, sel[method]), f"seed_{seed}", "pred.npz")
        z = np.load(d)
        return z["test"], z["y_test"]

    for r in rows:
        m, s = r["method"], r["seed"]
        if m in ("det", "mcd", "bayes"):
            p, y = pred(m, s)
        elif m == "det_ts":
            p, y = pred("det", s)
            p = apply_temperature(p, r["temperature"])
        elif m == "ens":
            p = np.load(os.path.join(root, "final", f"ens_group{s}_pred.npz"))["test"]
            y = pred("det", r["members"][0])[1]
        else:
            continue
        mean = p.mean(0)
        out.setdefault(m, []).append({
            "correct": mean.argmax(1) == y, "p1": mean[:, 1], "y": y,
            "ptrue": mean[np.arange(len(y)), y], "scores": uncertainty_scores(p)})
    return out


# ---------------------------------------------------------------- metrics on an index set
def _eaurc(correct, u):
    n = len(u)
    err = (~correct[np.argsort(u, kind="stable")]).astype(float)
    k = np.arange(1, n + 1)
    aurc = np.mean(np.cumsum(err) / k)
    e = err.sum()
    return aurc - np.mean(np.clip(k - (n - e), 0, None) / k)


def metric(run, name, idx):
    if name == "acc":
        return run["correct"][idx].mean()
    if name == "ece":
        return ece_score(run["y"][idx], run["p1"][idx])
    if name == "nll":
        return -np.mean(np.log(run["ptrue"][idx] + EPS))
    if name.startswith("eaurc_"):
        return _eaurc(run["correct"][idx], run["scores"][name[6:]][idx])
    raise ValueError(name)


def seed_mean(runs, name, idx):
    return float(np.mean([metric(r, name, idx) for r in runs]))


# ---------------------------------------------------------------- bootstrap
def boot_diff(runs_a, name_a, runs_b, name_b, B, rng):
    n = len(runs_a[0]["y"])
    full = np.arange(n)
    obs = seed_mean(runs_a, name_a, full) - seed_mean(runs_b, name_b, full)
    diffs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        diffs[b] = seed_mean(runs_a, name_a, idx) - seed_mean(runs_b, name_b, idx)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, lo, hi, max(p, 1.0 / B)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------- main
def run(runs_dir="runs", out_dir="tables", B=1000, seed=0):
    rng = np.random.default_rng(seed)
    roots = [os.path.dirname(r) for r in sorted(glob.glob(os.path.join(runs_dir, "*", "*", "final_runs.json")))
             if "_smoke" not in r and "_lr" not in r]
    recs = []
    for root in roots:
        ds = root.split(os.sep)[-2]
        R = load_runs(root)
        print(f"{ds}: " + ", ".join(f"{m}={len(v)}" for m, v in R.items()))
        tests = []
        for m in ("mcd", "ens", "bayes"):                                    # score comparisons
            tests += [("scores", m, "eaurc_msp", m, "eaurc_var", f"{m}: confidence vs variance"),
                      ("scores", m, "eaurc_var", m, "eaurc_mi", f"{m}: variance vs mutual inf.")]
        for m in ("mcd", "ens", "bayes"):                                    # methods vs deterministic
            for met in ("acc", "eaurc_msp", "ece"):
                tests.append(("methods", m, met, "det", met, f"{m} vs det: {met}"))
        for met in ("ece", "nll"):                                           # temperature scaling
            tests.append(("calib", "det_ts", met, "det", met, f"det_ts vs det: {met}"))

        for fam, a, ma, b, mb, label in tests:
            if a not in R or b not in R:
                continue
            obs, lo, hi, p = boot_diff(R[a], ma, R[b], mb, B, rng)
            p_t = np.nan
            if a == b and len(R[a]) > 1:                                     # same runs: paired t over seeds
                full = np.arange(len(R[a][0]["y"]))
                xa = [metric(r, ma, full) for r in R[a]]
                xb = [metric(r, mb, full) for r in R[b]]
                p_t = float(stats.ttest_rel(xa, xb).pvalue)
            recs.append({"dataset": ds, "family": fam, "comparison": label, "A": a, "metric_A": ma,
                         "B": b, "metric_B": mb, "diff_A_minus_B": obs, "ci_low": lo, "ci_high": hi,
                         "p_boot": p, "p_ttest_seeds": p_t})

    df = pd.DataFrame(recs)
    df["p_holm"] = np.nan
    for comp, g in df.groupby("comparison"):
        df.loc[g.index, "p_holm"] = holm(g["p_boot"].values)
    df["significant_0.05"] = df["p_holm"] < 0.05
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "significance.csv"), index=False)

    # one line per comparison: in how many datasets is A better / worse (Holm p < 0.05)
    lower_better = lambda met: met != "acc"
    summ = []
    for comp, g in df.groupby("comparison", sort=False):
        lb = lower_better(g["metric_A"].iloc[0])
        a_better = ((g["diff_A_minus_B"] < 0) if lb else (g["diff_A_minus_B"] > 0)) & g["significant_0.05"]
        a_worse = ((g["diff_A_minus_B"] > 0) if lb else (g["diff_A_minus_B"] < 0)) & g["significant_0.05"]
        summ.append({"comparison": comp, "datasets": len(g), "A significantly better": int(a_better.sum()),
                     "A significantly worse": int(a_worse.sum()), "no significant difference": int(len(g) - a_better.sum() - a_worse.sum())})
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out_dir, "significance_summary.csv"), index=False)
    print("\n" + summ.to_string(index=False))
    print(f"\nWritten: {out_dir}/significance.csv, {out_dir}/significance_summary.csv")
    return df, summ


if __name__ == "__main__":
    run()
