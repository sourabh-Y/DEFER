"""
shift_eval.py - domain-shift evaluation of saved final models.

Models trained on a SOURCE dataset are tested, without retraining, on the test set
of a TARGET dataset that uses the same encoder (e.g. HaluEval-QA <-> HaluEval-Dialogue, both BERT).

For every method (det, det_ts, mcd, ens, bayes) and every final seed it reports
  * all usual metrics on the target data (accuracy, F1, ECE, AURC, ...), and
  * whether each uncertainty score rises under shift:
      <score>_mean_in / <score>_mean_shift : average score on source test vs target test
      <score>_ood_auroc                    : AUROC for telling target inputs from source inputs
                                             using that score alone (0.5 = cannot tell).

Usage (in the TARGET dataset's notebook, after its data-prep cell):
    from shift_eval import shift_eval
    shift_eval("runs/qa/bert-base-uncased", test_embeds, test_labels, target_name="dialogue")
"""
import os, json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from defer_exp import (Config, build_model, predict, set_seed, all_metrics, with_primary,
                       uncertainty_scores, apply_temperature, tag_of, PRIMARY_SCORE)

SHOW = ["acc", "f1", "bal_acc", "nll", "ece", "aurc", "eaurc", "err_auroc", "ood_auroc"]


def _run_dir(root, method, hp, seed):
    return os.path.join(root, "final", method, tag_of(method, hp), f"seed_{seed}")


def _probs(root, method, hp, seed, X, cfg, device):
    rdir = _run_dir(root, method, hp, seed)
    model = build_model(method, hp, X.shape[1], cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(rdir, "model.pt"), map_location=device))
    set_seed(seed + 54321)
    return predict(model, method, X, 1 if method == "det" else cfg.T)


def _src_test(root, method, hp, seed):
    return np.load(os.path.join(_run_dir(root, method, hp, seed), "pred.npz"))["test"]


def _metrics(method, p_tgt, y_tgt, p_src):
    m = with_primary(all_metrics(p_tgt, y_tgt), method)
    su, tu = uncertainty_scores(p_src), uncertainty_scores(p_tgt)
    lab = np.r_[np.zeros(len(next(iter(su.values())))), np.ones(len(y_tgt))]
    for s in tu:
        m[f"{s}_mean_in"] = float(su[s].mean())
        m[f"{s}_mean_shift"] = float(tu[s].mean())
        try:
            m[f"{s}_ood_auroc"] = float(roc_auc_score(lab, np.r_[su[s], tu[s]]))
        except ValueError:
            m[f"{s}_ood_auroc"] = float("nan")
    m["ood_auroc"] = m[f"{PRIMARY_SCORE[method]}_ood_auroc"]
    return m


def shift_eval(src_root, X_tgt, y_tgt, target_name, T=20, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config(dataset="shift", encoder="shift", T=T)
    selected = json.load(open(os.path.join(src_root, "selected_configs.json")))["selected"]
    runs = json.load(open(os.path.join(src_root, "final_runs.json")))
    X = torch.as_tensor(np.asarray(X_tgt), dtype=torch.float32, device=device)
    y = np.asarray(y_tgt)
    assert set(np.unique(y)) <= {0, 1}, "labels must be 0/1 with 1 = hallucinated"

    rows = []
    for r in runs:
        meth, seed = r["method"], r["seed"]
        if meth in ("det", "mcd", "bayes"):
            hp = selected[meth]
            p_t = _probs(src_root, meth, hp, seed, X, cfg, device)
            p_s = _src_test(src_root, meth, hp, seed)
        elif meth == "det_ts":                       # temperature fitted on SOURCE validation
            hp, t = selected["det"], r["temperature"]
            p_t = apply_temperature(_probs(src_root, "det", hp, seed, X, cfg, device), t)
            p_s = apply_temperature(_src_test(src_root, "det", hp, seed), t)
        elif meth == "ens":
            hp = selected["det"]
            p_t = np.concatenate([_probs(src_root, "det", hp, s, X, cfg, device) for s in r["members"]])
            p_s = np.load(os.path.join(src_root, "final", f"ens_group{seed}_pred.npz"))["test"]
        else:
            continue
        m = _metrics(meth, p_t, y, p_s)
        rows += [{"method": meth, "seed": seed, "metric": k, "value": v}
                 for k, v in m.items() if k != "score"]

    out = os.path.join(src_root, "shift", target_name)
    os.makedirs(out, exist_ok=True)
    long = pd.DataFrame(rows)
    long.to_csv(os.path.join(out, "shift_all_metrics.csv"), index=False)

    order = ["det", "det_ts", "mcd", "ens", "bayes"]
    agg = long.groupby(["method", "metric"]).value.agg(["mean", "std"]).reset_index()
    summ = agg.pivot(index="method", columns="metric", values="mean").reindex(order)
    summ_std = agg.pivot(index="method", columns="metric", values="std").reindex(order)
    summ.to_csv(os.path.join(out, "shift_summary_mean.csv"))
    summ_std.to_csv(os.path.join(out, "shift_summary_std.csv"))

    ind = pd.read_csv(os.path.join(src_root, "final_summary_test.csv")).set_index("method")
    print(f"\nSOURCE {src_root}  ->  TARGET {target_name}   (mean over seeds)")
    tab = pd.DataFrame({c: summ[c] for c in SHOW if c in summ})
    for c in ("acc", "ece", "aurc"):
        tab[f"{c}_in_domain"] = ind[f"{c}_mean"].reindex(order)
    print(tab.round(4).to_string())
    sc = [c for c in summ.columns if c.endswith(("_mean_in", "_mean_shift", "_ood_auroc"))
          and c.split("_")[0] in ("msp", "var", "mi")]
    print("\nUncertainty in-domain vs shifted, and OOD AUROC per score:")
    print(summ[sorted(sc)].round(4).to_string())
    print(f"\nSaved to {out}")
    return summ
