"""
baselines.py - two additional deferral baselines for DEFER, on the same frozen-encoder features.

1. Feature-space scores (no training), used to defer the deterministic classifier's predictions:
     maha : Mahalanobis distance to the nearest class mean, shared covariance with
            Ledoit-Wolf shrinkage, fitted on the training features (Lee et al., NeurIPS 2018)
     knn  : distance to the k-th nearest training feature after L2 normalisation
            (Sun et al., ICML 2022); k selected on validation E-AURC
2. Learned abstention: Deep Gamblers (Liu et al., NeurIPS 2019). The MLP gets a third "abstain"
   output and is trained with  loss = -log(p_y + p_abstain / o).  Score = p_abstain.
   Width = the width selected for the deterministic classifier; payoff o selected on the
   mean validation AURC over the tuning seeds (i.e. selected in the baseline's favour).
   Same optimiser, batch size, epoch budget, patience and class weights as all other stages.

Usage
-----
(a) In each dataset notebook, AFTER run_all has finished, with the same cfg and arrays:
        from baselines import run_baselines
        run_baselines(cfg, (train_embeds, train_labels), (val_embeds, val_labels),
                      (test_embeds, test_labels))

(b) Cross-domain, in the TARGET notebook (run_baselines must have run for the SOURCE):
        from baselines import shift_baselines
        shift_baselines("runs/qa/bert-base-uncased", test_embeds, test_labels, target_name="dialogue")

(c) After all datasets: tables and paired-bootstrap tests against the deterministic confidence:
        from baselines import collect
        collect()
"""
import os, json, glob, copy, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from defer_exp import set_seed, selective_metrics, tag_of, EPS
from significance import boot_diff, holm

PAYOFFS = [1.2, 1.4, 1.6, 1.8]          # Deep Gamblers payoff o, 1 < o < K = 2
PRETRAIN_EPOCHS = 2                     # cross-entropy warm-up before the gambler loss
KNN_KS = [1, 5, 10, 20, 50, 100, 200]


# =============================================================================
# helpers
# =============================================================================
def _root(cfg):
    return os.path.join(cfg.out_root, cfg.dataset, cfg.encoder)


def _det_pred(root, seed):
    sel = json.load(open(os.path.join(root, "selected_configs.json")))["selected"]
    z = np.load(os.path.join(root, "final", "det", tag_of("det", sel["det"]), f"seed_{seed}", "pred.npz"))
    return z["val"][0], z["test"][0], z["y_val"], z["y_test"]          # [N, 2] probabilities


def _sel_metrics(prob2, y, score):
    pred = prob2.argmax(1)
    correct = pred == y
    m = selective_metrics(correct, score, y, pred)
    m["acc"] = float(correct.mean())
    m["enrich20"] = (1.0 - m["pos_kept_rej20"]) / 0.2               # Eq. (9) at rho = 0.2
    return m


# =============================================================================
# 1. feature-space scores
# =============================================================================
def fit_feature_stats(Xtr, ytr):
    X = np.asarray(Xtr, dtype=np.float64)
    y = np.asarray(ytr)
    mus = np.stack([X[y == c].mean(0) for c in (0, 1)])
    prec = LedoitWolf(assume_centered=True).fit(X - mus[y]).precision_
    bank = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    return {"mus": mus, "prec": prec, "bank": bank}


def maha_score(X, st):
    X = np.asarray(X, dtype=np.float64)
    d = [(((X - m) @ st["prec"]) * (X - m)).sum(1) for m in st["mus"]]
    return np.min(d, axis=0)                                           # higher = further from training data


@torch.no_grad()
def knn_score(X, bank, ks, device, chunk=2048):
    X = np.asarray(X, dtype=np.float32)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    B = torch.as_tensor(bank, device=device)
    out = {k: [] for k in ks}
    for i in range(0, len(X), chunk):
        sim = torch.as_tensor(X[i:i + chunk], device=device) @ B.T
        top = sim.topk(max(ks), dim=1).values                          # cosine similarity, descending
        dist = torch.sqrt(torch.clamp(2 - 2 * top, min=0)).cpu().numpy()
        for k in ks:
            out[k].append(dist[:, k - 1])
    return {k: np.concatenate(v) for k, v in out.items()}


# =============================================================================
# 2. Deep Gamblers
# =============================================================================
class GamblerMLP(nn.Module):
    def __init__(self, d_in, width, p_drop):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.fc2 = nn.Linear(width, 3)                                 # class 0, class 1, abstain
        self.p = p_drop

    def forward(self, x):
        h = F.gelu(self.fc1(x))
        return self.fc2(F.dropout(h, self.p, training=self.training))


def gambler_loss(logits, y, o, cw):
    p = torch.softmax(logits, -1)
    loss = -torch.log(p.gather(1, y[:, None]).squeeze(1) + p[:, 2] / o + EPS)
    if cw is None:
        return loss.mean()
    w = cw[y]
    return (w * loss).sum() / w.sum()


@torch.no_grad()
def gambler_predict(model, X):
    model.eval()
    p = torch.softmax(model(X), -1).cpu().numpy()
    prob2 = p[:, :2] / p[:, :2].sum(1, keepdims=True)
    return p, prob2, p[:, 2]


def train_gambler(o, width, data, seed, cfg, device, cw):
    set_seed(seed)
    Xtr, ytr, Xva, yva = data["Xtr"], data["ytr"], data["Xva"], data["yva"]
    N = len(ytr)
    model = GamblerMLP(Xtr.shape[1], width, cfg.det_dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    yv = yva.cpu().numpy()
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(N, generator=gen).to(device)
        for i in range(0, N, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            logits = model(Xtr[idx])
            if epoch <= PRETRAIN_EPOCHS:
                loss = F.cross_entropy(logits[:, :2], ytr[idx], weight=cw)
            else:
                loss = gambler_loss(logits, ytr[idx], o, cw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch <= PRETRAIN_EPOCHS:
            continue
        _, prob2, abst = gambler_predict(model, Xva)
        val_aurc = _sel_metrics(prob2, yv, abst)["aurc"]
        history.append({"epoch": epoch, "val_aurc": val_aurc, "val_acc": float((prob2.argmax(1) == yv).mean()),
                        "mean_abstain": float(abst.mean())})
        if val_aurc < best - 1e-5:
            best, best_state, bad = val_aurc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, history, best


def _gambler_run(phase, o, width, seed, data, cfg, root, device, cw):
    rdir = os.path.join(root, "baselines", "gambler", phase, f"o{o}_h{width}", f"seed_{seed}")
    done = os.path.join(rdir, "result.json")
    if os.path.exists(done):
        res = json.load(open(done))
        if res["fingerprint"] != data["fingerprint"]:
            raise RuntimeError(f"{rdir} was produced with different data or settings; delete it and rerun.")
        return res
    os.makedirs(rdir, exist_ok=True)
    t0 = time.time()
    model, history, best = train_gambler(o, width, data, seed, cfg, device, cw)
    pv, _, _ = gambler_predict(model, data["Xva"])
    pt, _, _ = gambler_predict(model, data["Xte"])
    np.savez_compressed(os.path.join(rdir, "pred.npz"), val=pv.astype(np.float32), test=pt.astype(np.float32))
    torch.save(model.state_dict(), os.path.join(rdir, "model.pt"))
    json.dump({"history": history}, open(os.path.join(rdir, "history.json"), "w"), indent=1)
    res = {"o": o, "width": width, "seed": seed, "val_aurc": best, "train_time_s": time.time() - t0,
           "fingerprint": data["fingerprint"]}
    json.dump(res, open(done, "w"), indent=1)
    return res


# =============================================================================
# (a) per-dataset run
# =============================================================================
def run_baselines(cfg, train, val, test, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = _root(cfg)
    info = json.load(open(os.path.join(root, "run_info.json")))
    sel = json.load(open(os.path.join(root, "selected_configs.json")))["selected"]
    out = os.path.join(root, "baselines")
    os.makedirs(out, exist_ok=True)

    (Xtr, ytr), (Xva, yva), (Xte, yte) = train, val, test
    ytr, yva, yte = map(np.asarray, (ytr, yva, yte))
    T_ = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
    data = {"Xtr": T_(Xtr, torch.float32), "ytr": T_(ytr, torch.long),
            "Xva": T_(Xva, torch.float32), "yva": T_(yva, torch.long),
            "Xte": T_(Xte, torch.float32), "yte": T_(yte, torch.long),
            "fingerprint": info["fingerprint"]}
    cw = None
    if cfg.class_weights:
        counts = np.bincount(ytr, minlength=2)
        cw = torch.tensor(len(ytr) / (2.0 * counts), dtype=torch.float32, device=device)

    # ---- check that these are the data used by run_all. Re-extracted GPU embeddings are often not
    #      bit-identical, so instead of an exact hash the saved deterministic models are re-applied to
    #      the given features and must reproduce their saved test predictions.
    from defer_exp import build_model, predict
    for s in cfg.final_seeds:
        pv_old, pt_old, yv_old, yt_old = _det_pred(root, s)
        if not (np.array_equal(yv_old, yva) and np.array_equal(yt_old, yte)):
            raise RuntimeError("validation/test labels differ from those used by run_all.")
        d = os.path.join(root, "final", "det", tag_of("det", sel["det"]), f"seed_{s}")
        m = build_model("det", sel["det"], data["Xte"].shape[1], cfg).to(device)
        m.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location=device))
        diff = np.abs(predict(m, "det", data["Xte"], 1)[0] - pt_old).max()
        if diff > 1e-3:
            raise RuntimeError(f"test features differ from those used by run_all (max prob. diff {diff:.4f}).")
    print(f"[{cfg.dataset}] features match the saved runs.")

    # ---- 1. feature-space scores
    print(f"[{cfg.dataset}] fitting Mahalanobis and kNN on {len(ytr)} training features ...")
    st = fit_feature_stats(Xtr, ytr)
    maha_v, maha_t = maha_score(Xva, st), maha_score(Xte, st)
    knn_v, knn_t = knn_score(Xva, st["bank"], KNN_KS, device), knn_score(Xte, st["bank"], KNN_KS, device)

    seeds = list(cfg.final_seeds)
    det = {s: _det_pred(root, s) for s in seeds}
    k_val = {k: np.mean([_sel_metrics(det[s][0], det[s][2], knn_v[k])["eaurc"] for s in seeds]) for k in KNN_KS}
    k_best = min(k_val, key=k_val.get)
    print(f"[{cfg.dataset}] kNN: validation E-AURC per k {dict((k, round(v, 5)) for k, v in k_val.items())}"
          f" -> k = {k_best}")
    np.savez_compressed(os.path.join(out, "feature_stats.npz"), mus=st["mus"], prec=st["prec"],
                        bank=st["bank"], k=k_best, maha_test=maha_t, knn_test=knn_t[k_best])

    # ---- 2. Deep Gamblers
    width = sel["det"]["width"]
    tune = {}
    for o in PAYOFFS:
        rs = [_gambler_run("tune", o, width, s, data, cfg, root, device, cw) for s in cfg.tune_seeds]
        tune[o] = float(np.mean([r["val_aurc"] for r in rs]))
        print(f"[{cfg.dataset}] gambler o={o}: mean validation AURC {tune[o]:.5f}")
    o_best = min(tune, key=tune.get)
    print(f"[{cfg.dataset}] gambler: selected o = {o_best} (width {width})")
    for s in seeds:
        _gambler_run("final", o_best, width, s, data, cfg, root, device, cw)
    json.dump({"knn_k": k_best, "knn_val_eaurc": {str(k): v for k, v in k_val.items()},
               "gambler_o": o_best, "gambler_width": width, "gambler_pretrain_epochs": PRETRAIN_EPOCHS,
               "gambler_val_aurc": {str(o): v for o, v in tune.items()}},
              open(os.path.join(out, "selected.json"), "w"), indent=1)

    # ---- per-seed test metrics
    rows, per_seed = [], {}
    for s in seeds:
        _, pt, _, yt = det[s]
        g = np.load(os.path.join(out, "gambler", "final", f"o{o_best}_h{width}", f"seed_{s}", "pred.npz"))["test"]
        g2 = g[:, :2] / g[:, :2].sum(1, keepdims=True)
        variants = {"det_conf": (pt, 1 - pt.max(1)),
                    "det_maha": (pt, maha_t),
                    "det_knn": (pt, knn_t[k_best]),
                    "gambler_abstain": (g2, g[:, 2]),
                    "gambler_conf": (g2, 1 - g2.max(1))}
        per_seed[s] = {"y": yt, "det_correct": pt.argmax(1) == yt, "gam_correct": g2.argmax(1) == yt,
                       "det_conf": 1 - pt.max(1), "maha": maha_t, "knn": knn_t[k_best],
                       "abstain": g[:, 2], "gam_conf": 1 - g2.max(1)}
        for name, (p2, u) in variants.items():
            m = _sel_metrics(p2, yt, u)
            rows += [{"variant": name, "seed": s, "metric": k, "value": v} for k, v in m.items()]
    np.savez_compressed(os.path.join(out, "per_seed_scores.npz"),
                        **{f"{k}_{s}": v for s, d in per_seed.items() for k, v in d.items()})
    long = pd.DataFrame(rows)
    long.to_csv(os.path.join(out, "baselines_all_metrics_test.csv"), index=False)
    show = ["acc", "eaurc", "err_auroc", "enrich20", "acc_rej20"]
    agg = long[long.metric.isin(show)].groupby(["variant", "metric"]).value.agg(["mean", "std"]).unstack()
    agg.to_csv(os.path.join(out, "baselines_summary_test.csv"))
    print(f"\n[{cfg.dataset}] TEST (mean over seeds {seeds}):")
    print(agg["mean"][show].round(4).to_string())
    return agg


# =============================================================================
# (b) cross-domain
# =============================================================================
def shift_baselines(src_root, X_tgt, y_tgt, target_name, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b = os.path.join(src_root, "baselines")
    z = np.load(os.path.join(b, "feature_stats.npz"))
    st = {"mus": z["mus"], "prec": z["prec"], "bank": z["bank"]}
    k = int(z["k"])
    sel = json.load(open(os.path.join(b, "selected.json")))
    y = np.asarray(y_tgt)
    lab = lambda n_src: np.r_[np.zeros(n_src), np.ones(len(y))]

    res = {}
    for name, s_src, s_tgt in (("maha", z["maha_test"], maha_score(X_tgt, st)),
                               ("knn", z["knn_test"], knn_score(X_tgt, st["bank"], [k], device)[k])):
        res[f"{name}_ood_auroc"] = float(roc_auc_score(lab(len(s_src)), np.r_[s_src, s_tgt]))
        res[f"{name}_mean_in"], res[f"{name}_mean_shift"] = float(s_src.mean()), float(s_tgt.mean())

    o, width = sel["gambler_o"], sel["gambler_width"]
    X = torch.as_tensor(np.asarray(X_tgt), dtype=torch.float32, device=device)
    gam = []
    for d in sorted(glob.glob(os.path.join(b, "gambler", "final", f"o{o}_h{width}", "seed_*"))):
        model = GamblerMLP(X.shape[1], width, 0.0).to(device)
        model.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location=device))
        _, p2, a_tgt = gambler_predict(model, X)
        a_src = np.load(os.path.join(d, "pred.npz"))["test"][:, 2]
        gam.append({"acc": float((p2.argmax(1) == y).mean()),
                    "ood_auroc": float(roc_auc_score(lab(len(a_src)), np.r_[a_src, a_tgt])),
                    "mean_in": float(a_src.mean()), "mean_shift": float(a_tgt.mean())})
    for key in gam[0]:
        vals = [g[key] for g in gam]
        res[f"gambler_{key}"], res[f"gambler_{key}_std"] = float(np.mean(vals)), float(np.std(vals, ddof=1))

    out = os.path.join(b, f"shift_{target_name}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"\n{src_root} -> {target_name}")
    for key, v in res.items():
        print(f"  {key:28s} {v:.4f}")
    print(f"Saved to {out}")
    return res


# =============================================================================
# (c) collect all datasets + significance against the deterministic confidence
# =============================================================================
def collect(runs_dir="runs", out_dir="tables", B=1000, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    summ, recs = [], []
    for b in sorted(glob.glob(os.path.join(runs_dir, "*", "*", "baselines", "per_seed_scores.npz"))):
        ds = b.split(os.sep)[-4]
        s = pd.read_csv(os.path.join(os.path.dirname(b), "baselines_summary_test.csv"), header=[0, 1], index_col=0)
        s.insert(0, "dataset", ds)
        summ.append(s)

        z = np.load(b)
        seeds = sorted({int(k.rsplit("_", 1)[1]) for k in z.files})
        # runs in the format expected by significance.boot_diff (metric names "acc" and "eaurc_<score>")
        det = [{"y": z[f"y_{s}"], "correct": z[f"det_correct_{s}"],
                "scores": {"conf": z[f"det_conf_{s}"], "maha": z[f"maha_{s}"], "knn": z[f"knn_{s}"]}} for s in seeds]
        gam = [{"y": z[f"y_{s}"], "correct": z[f"gam_correct_{s}"],
                "scores": {"abstain": z[f"abstain_{s}"], "conf": z[f"gam_conf_{s}"]}} for s in seeds]
        tests = [(det, "eaurc_maha", det, "eaurc_conf", "Mahalanobis vs confidence (det): E-AURC"),
                 (det, "eaurc_knn", det, "eaurc_conf", "kNN vs confidence (det): E-AURC"),
                 (gam, "eaurc_abstain", det, "eaurc_conf", "Gambler abstain vs det confidence: E-AURC"),
                 (gam, "acc", det, "acc", "Gambler vs det: accuracy")]
        for ra, ma, rb, mb, label in tests:
            obs, lo, hi, p = boot_diff(ra, ma, rb, mb, B, rng)
            recs.append({"dataset": ds, "comparison": label, "diff_A_minus_B": obs,
                         "ci_low": lo, "ci_high": hi, "p_boot": p})
        print(f"{ds}: done")

    df = pd.DataFrame(recs)
    df["p_holm"] = np.nan
    for comp, g in df.groupby("comparison"):
        df.loc[g.index, "p_holm"] = holm(g["p_boot"].values)
    df["significant_0.05"] = df["p_holm"] < 0.05
    df.to_csv(os.path.join(out_dir, "baseline_significance.csv"), index=False)
    pd.concat(summ).to_csv(os.path.join(out_dir, "baselines_summary.csv"))
    better = lambda r: (r.diff_A_minus_B > 0) if r.comparison.endswith("accuracy") else (r.diff_A_minus_B < 0)
    cnt = df.assign(b=df.apply(better, axis=1)).groupby("comparison").apply(
        lambda g: f"{int((g.b & g['significant_0.05']).sum())}/{int((~g.b & g['significant_0.05']).sum())}"
                  f"/{int((~g['significant_0.05']).sum())}")
    print("\nA better / A worse / n.s. (Holm, p < 0.05) over datasets:")
    print(cnt.to_string())
    print(f"\nSaved {out_dir}/baselines_summary.csv and {out_dir}/baseline_significance.csv")
    return df
