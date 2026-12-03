"""
make_tables.py - collect every runs/<dataset>/<encoder>/ folder into paper tables.

Usage (from the folder that contains runs/):
    python make_tables.py            # or: from make_tables import build; build()

Writes to tables/:
    main_results.csv / .tex        accuracy, F1, balanced acc., ECE, E-AURC, error-AUROC per dataset x method
    score_comparison.csv / .tex    E-AURC of each uncertainty score (confidence / variance / MI) per method
    deferral.csv / .tex            hallucination share of the deferred set at 20% rejection (confidence score)
    selected_widths.csv / .tex     hyper-parameters selected on validation per dataset x method
"""
import os, json, glob
import numpy as np
import pandas as pd

METHOD_NAMES = {"det": "Deterministic", "det_ts": "Det. + TS", "mcd": "MC dropout",
                "ens": "Deep ensemble", "bayes": "Variational (DEFER)"}
METHOD_ORDER = ["det", "det_ts", "mcd", "ens", "bayes"]
SCORE_NAMES = {"msp": "Confidence", "var": "Variance", "mi": "Mutual inf."}

def _pm(x, scale=1.0, nd=1):
    x = np.asarray(x, dtype=float) * scale
    m, s = np.nanmean(x), (np.nanstd(x, ddof=1) if np.sum(~np.isnan(x)) > 1 else np.nan)
    return f"{m:.{nd}f}" if np.isnan(s) else f"{m:.{nd}f} $\\pm$ {s:.{nd}f}"

def _load(root):
    long = pd.read_csv(os.path.join(root, "final_all_metrics_test.csv"))
    info = json.load(open(os.path.join(root, "run_info.json")))
    sel = json.load(open(os.path.join(root, "selected_configs.json")))
    return long, info, sel

def _vals(long, method, metric):
    return long[(long.method == method) & (long.metric == metric)].value.values

def _to_tex(df, path, caption, label):
    with open(path, "w") as f:
        f.write(df.to_latex(index=False, escape=False, caption=caption, label=label))

def build(runs_dir="runs", out_dir="tables"):
    os.makedirs(out_dir, exist_ok=True)
    roots = sorted(glob.glob(os.path.join(runs_dir, "*", "*", "final_all_metrics_test.csv")))
    roots = [os.path.dirname(r) for r in roots if "_smoke" not in r]
    if not roots:
        raise FileNotFoundError(f"no finished runs under {runs_dir}/")

    main, scores, defer, widths = [], [], [], []
    for root in roots:
        dataset, encoder = root.split(os.sep)[-2], root.split(os.sep)[-1]
        long, info, sel = _load(root)
        base_rate = info["data"]["test"]["pos_rate"]
        for m in METHOD_ORDER:
            if m not in set(long.method):
                continue
            prim = "msp" if m in ("det", "det_ts") else "var"
            main.append({
                "Dataset": dataset, "Method": METHOD_NAMES[m],
                "Acc. (\\%)": _pm(_vals(long, m, "acc"), 100),
                "F1 (\\%)": _pm(_vals(long, m, "f1"), 100),
                "Bal. acc. (\\%)": _pm(_vals(long, m, "bal_acc"), 100),
                "ECE (\\%)": _pm(_vals(long, m, "ece"), 100),
                "E-AURC ($\\times$100)": _pm(_vals(long, m, f"{prim}_eaurc"), 100, 2),
                "Err. AUROC": _pm(_vals(long, m, f"{prim}_err_auroc"), 1, 3),
                "Score": SCORE_NAMES[prim],
            })
            row = {"Dataset": dataset, "Method": METHOD_NAMES[m]}
            for s, name in SCORE_NAMES.items():
                v = _vals(long, m, f"{s}_eaurc")
                row[name] = _pm(v, 100, 2) if len(v) else "--"
            scores.append(row)
            kept = _vals(long, m, "msp_pos_kept_rej20")
            if len(kept):
                share = (1 - kept) * base_rate / 0.2          # hallucination share of the deferred 20%
                defer.append({"Dataset": dataset, "Method": METHOD_NAMES[m],
                              "Base rate (\\%)": f"{100 * base_rate:.1f}",
                              "Halluc. in deferred (\\%)": _pm(share, 100),
                              "Enrichment ($\\times$)": _pm(share / base_rate, 1, 2)})
        for m, hp in sel["selected"].items():
            widths.append({"Dataset": dataset, "Encoder": encoder, "Method": METHOD_NAMES[m],
                           "Width": hp["width"],
                           "Other": ", ".join(f"{k}={v}" for k, v in hp.items() if k != "width"),
                           "Width grid": " ".join(map(str, sel.get("width_grid", [])))})

    specs = [
        (main, "main_results", "Detection and uncertainty results on the test sets (mean $\\pm$ std over seeds). "
                               "E-AURC and error AUROC use each method's primary score.", "tab:main"),
        (scores, "score_comparison", "E-AURC ($\\times$100, lower is better) of each uncertainty score.", "tab:scores"),
        (defer, "deferral", "Hallucination share of the 20\\% most uncertain inputs (confidence score).", "tab:deferral"),
        (widths, "selected_widths", "Hyper-parameters selected on validation NLL.", "tab:selected"),
    ]
    for rows, name, cap, lab in specs:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        _to_tex(df, os.path.join(out_dir, f"{name}.tex"), cap, lab)
    print(f"{len(roots)} dataset folders -> {out_dir}/ :", ", ".join(s[1] for s in specs))
    return {s[1]: pd.DataFrame(s[0]) for s in specs}

if __name__ == "__main__":
    build()
