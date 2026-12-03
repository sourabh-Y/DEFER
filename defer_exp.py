"""
defer_exp.py
============
Clean, reproducible experiments for DEFER and uncertainty baselines on
frozen-encoder features (one call per dataset notebook).

Pipeline (run_all):
  1. TUNE   - every method x hyperparameter grid (incl. hidden width) x tune seeds.
              Hyperparameters are selected on the VALIDATION set only.
  2. SELECT - per method, pick the config with the best mean validation metric.
  3. FINAL  - retrain the selected config with fresh seeds; evaluate once on TEST.
  4. DERIVE - temperature-scaled deterministic model and deep ensembles
              from the saved final deterministic runs (no extra training).
  5. REPORT - summary CSVs, rejection curves, run log, environment info.

Methods (all share the same MLP shape: d -> width -> GELU -> 2):
  det     deterministic MLP (dropout during training only); score = 1 - max prob
  det_ts  det + temperature scaling fitted on validation NLL
  mcd     Monte Carlo dropout (dropout kept on at test time, T passes)
  ens     deep ensemble of `ens_size` det models
  bayes   DEFER: mean-field Gaussian (variational) MLP, T weight samples

Everything is written under  <out_root>/<dataset>/<encoder>/  and runs are
resumable: finished (method, config, seed) runs are loaded, not retrained.
"""
import os, json, time, copy, random, hashlib, platform, logging
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score)

EPS = 1e-12


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Config:
    dataset: str                      # e.g. "wikihades", "factchd", "qa"
    encoder: str                      # e.g. "deberta-v3-base"
    out_root: str = "runs"

    # --- search grids (selected on validation) ---
    widths: list = field(default_factory=lambda: [64, 128, 256, 512, 1024])
    extra_widths: list = field(default_factory=lambda: [2048, 3072])  # added if a best width hits the grid edge
    extend_if_boundary: bool = True
    kl_scales: list = field(default_factory=lambda: [1.0, 0.1, 0.01])   # DEFER: loss = CE + kl_scale * KL / N
    mcd_rates: list = field(default_factory=lambda: [0.1, 0.3])         # MC dropout rates
    det_dropout: float = 0.1                                             # train-time dropout of det baseline

    # --- seeds ---
    tune_seeds: list = field(default_factory=lambda: [0, 1, 2])
    final_seeds: list = field(default_factory=lambda: [100, 101, 102, 103, 104])
    ens_size: int = 5                 # members per ensemble
    ens_groups: int = 3               # number of disjoint ensembles (gives a std)

    # --- optimisation (shared by all methods) ---
    lr: float = 1e-4
    batch_size: int = 8
    max_epochs: int = 20
    patience: int = 3                 # early stopping on validation NLL
    T: int = 20                       # stochastic passes at evaluation
    T_val: int = 5                    # stochastic passes for per-epoch validation
    class_weights: bool = False       # balanced class weights in the CE loss (all methods)

    # --- variational layer ---
    prior_std: float = 1.0
    init_logvars: list = field(default_factory=lambda: [-10.0, -6.0])  # initial log-variance (searched)
    rho_lr: float = 1e-3              # learning rate of the log-variances (means use `lr`)

    # --- selection / saving ---
    select_metric: str = "nll"        # "nll" | "aurc" | "brier" | "acc"
    save_models: bool = True          # save final models (needed for cross-dataset tests)


LOWER_IS_BETTER = {"nll": True, "aurc": True, "brier": True, "ece": True, "acc": False}


# =============================================================================
# Models
# =============================================================================
class MLP(nn.Module):
    """Deterministic MLP. With mc=True dropout stays active (MC dropout)."""
    def __init__(self, d_in, width, p_drop):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.fc2 = nn.Linear(width, 2)
        self.p = p_drop

    def forward(self, x, mc=False):
        h = F.gelu(self.fc1(x))
        h = F.dropout(h, self.p, training=self.training or mc)
        return self.fc2(h)


class BayesLinear(nn.Module):
    """Mean-field Gaussian linear layer with reparameterisation."""
    def __init__(self, d_in, d_out, prior_std, init_logvar):
        super().__init__()
        ref = nn.Linear(d_in, d_out)                      # same init as the deterministic layer
        self.w_mu = nn.Parameter(ref.weight.detach().clone())
        self.b_mu = nn.Parameter(ref.bias.detach().clone())
        self.w_rho = nn.Parameter(torch.full_like(self.w_mu, init_logvar))  # log-variance
        self.b_rho = nn.Parameter(torch.full_like(self.b_mu, init_logvar))
        self.prior_var = prior_std ** 2

    def forward(self, x):
        w = self.w_mu + torch.exp(0.5 * self.w_rho) * torch.randn_like(self.w_mu)
        b = self.b_mu + torch.exp(0.5 * self.b_rho) * torch.randn_like(self.b_mu)
        return F.linear(x, w, b)

    def kl(self):
        pv = self.prior_var
        def _kl(mu, rho):
            return 0.5 * torch.sum((mu ** 2 + torch.exp(rho)) / pv - 1.0 - rho + np.log(pv))
        return _kl(self.w_mu, self.w_rho) + _kl(self.b_mu, self.b_rho)


class BayesMLP(nn.Module):
    def __init__(self, d_in, width, prior_std, init_logvar):
        super().__init__()
        self.fc1 = BayesLinear(d_in, width, prior_std, init_logvar)
        self.fc2 = BayesLinear(width, 2, prior_std, init_logvar)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

    def kl(self):
        return self.fc1.kl() + self.fc2.kl()


def build_model(method, hp, d_in, cfg):
    if method == "bayes":
        return BayesMLP(d_in, hp["width"], cfg.prior_std, hp["init_logvar"])
    return MLP(d_in, hp["width"], hp["p"])


# =============================================================================
# Utilities
# =============================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def _versions():
    v = {"python": platform.python_version(), "torch": torch.__version__,
         "numpy": np.__version__, "pandas": pd.__version__}
    for mod in ("sklearn", "transformers", "datasets"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            pass
    return v


def fingerprint(cfg, data_md5):
    """Settings that change a run's result. Stored with each run and checked on resume."""
    keys = ["lr", "batch_size", "max_epochs", "patience", "T", "T_val", "class_weights",
            "prior_std", "rho_lr"]
    d = {k: getattr(cfg, k) for k in keys}
    d["data"] = data_md5
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def tag_of(method, hp):
    if method == "bayes":
        return f"h{hp['width']}_kl{hp['kl_scale']:g}_lv{hp['init_logvar']:g}"
    return f"h{hp['width']}_p{hp['p']:g}"


def entropy(p):
    return -(p * np.log(p + EPS)).sum(-1)


# =============================================================================
# Training and prediction
# =============================================================================
@torch.no_grad()
def predict(model, method, X, T):
    """Returns probabilities of shape [T, N, 2] (T = 1 for det)."""
    model.eval()
    if method == "det":
        return torch.softmax(model(X), -1).unsqueeze(0).cpu().numpy()
    out = []
    for _ in range(T):
        logits = model(X, mc=True) if method == "mcd" else model(X)   # bayes: one weight sample per pass
        out.append(torch.softmax(logits, -1))
    return torch.stack(out).cpu().numpy()


def train_model(method, hp, data, seed, cfg, device, cw):
    set_seed(seed)
    Xtr, ytr, Xva, yva = data["Xtr"], data["ytr"], data["Xva"], data["yva"]
    N = len(ytr)
    model = build_model(method, hp, Xtr.shape[1], cfg).to(device)
    rho = [p for n, p in model.named_parameters() if n.endswith("_rho")]
    rest = [p for n, p in model.named_parameters() if not n.endswith("_rho")]
    groups = [{"params": rest, "lr": cfg.lr}] + ([{"params": rho, "lr": cfg.rho_lr}] if rho else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)

    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(N, generator=gen).to(device)
        run_loss, n_b = torch.zeros((), device=device), 0
        for i in range(0, N, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            logits = model(Xtr[idx])
            loss = F.cross_entropy(logits, ytr[idx], weight=cw)
            if method == "bayes":
                loss = loss + hp["kl_scale"] * model.kl() / N
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.detach(); n_b += 1           # no per-step GPU sync

        probs = predict(model, method, Xva, cfg.T_val).mean(0)
        y = yva.cpu().numpy()
        val_nll = float(-np.mean(np.log(probs[np.arange(len(y)), y] + EPS)))
        val_acc = float((probs.argmax(1) == y).mean())
        rec = {"epoch": epoch, "train_loss": float(run_loss) / n_b, "val_nll": val_nll, "val_acc": val_acc}
        if method == "bayes":
            with torch.no_grad():
                rec["kl_per_n"] = float(model.kl()) / N
                rec["sigma_fc1_mean"] = float(torch.exp(0.5 * model.fc1.w_rho).mean())
                rec["sigma_fc1_median"] = float(torch.exp(0.5 * model.fc1.w_rho).median())
        history.append(rec)
        if val_nll < best - 1e-4:
            best, best_state, bad = val_nll, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, history


def fit_temperature(probs_val, y_val):
    """Temperature scaling on log-probabilities (= logits up to a shift)."""
    logp = torch.tensor(np.log(probs_val[0] + EPS), dtype=torch.float64)
    y = torch.tensor(y_val, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logp / torch.exp(log_t), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(log_t).detach().item())


def apply_temperature(probs, t):
    logp = np.log(probs + EPS) / t
    logp -= logp.max(-1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(-1, keepdims=True)


# =============================================================================
# Metrics
# =============================================================================
def uncertainty_scores(probs_T):
    mean = probs_T.mean(0)
    s = {"msp": 1.0 - mean.max(1), "entropy": entropy(mean)}
    if probs_T.shape[0] > 1:
        s["var"] = probs_T[:, :, 1].var(0, ddof=1)        # DEFER score (binary: equals class-averaged variance)
        s["mi"] = entropy(mean) - entropy(probs_T).mean(0)
    return s


def ece_score(y_true, y_prob, n_bins=10):
    ece, edges = 0.0, np.linspace(0, 1, n_bins + 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (y_prob >= lo) & ((y_prob <= hi) if i == n_bins - 1 else (y_prob < hi))
        if m.any():
            ece += abs(y_prob[m].mean() - y_true[m].mean()) * m.mean()
    return float(ece)


def selective_metrics(correct, u, y, pred):
    n = len(u)
    order = np.argsort(u, kind="stable")                  # most certain first
    err = (~correct[order]).astype(float)
    aurc = float(np.mean(np.cumsum(err) / np.arange(1, n + 1)))
    e = int(err.sum())                                    # optimal ranking puts all errors last
    k = np.arange(1, n + 1)
    aurc_opt = float(np.mean(np.clip(k - (n - e), 0, None) / k))
    out = {"aurc": aurc, "eaurc": aurc - aurc_opt}
    for rej in (0.2, 0.5):
        keep = order[: n - int(round(n * rej))]
        tag = int(rej * 100)
        out[f"acc_rej{tag}"] = float(correct[keep].mean())
        out[f"f1_rej{tag}"] = float(f1_score(y[keep], pred[keep], zero_division=0))
        try:
            out[f"bal_acc_rej{tag}"] = float(balanced_accuracy_score(y[keep], pred[keep]))
        except ValueError:
            out[f"bal_acc_rej{tag}"] = float("nan")
        out[f"pos_kept_rej{tag}"] = float((y[keep] == 1).sum() / max((y == 1).sum(), 1))  # share of hallucinated inputs not deferred
    try:
        out["err_auroc"] = float(roc_auc_score((~correct).astype(int), u))
    except ValueError:
        out["err_auroc"] = float("nan")
    uc = u[correct].mean() if correct.any() else np.nan
    ui = u[~correct].mean() if (~correct).any() else np.nan
    out["safety_ratio"] = float(ui / uc) if uc and uc > 0 else float("nan")
    return out


def rejection_curve(correct, u, max_rate=0.5, step=0.01):
    n, order = len(u), np.argsort(u, kind="stable")
    rates = np.round(np.arange(0, max_rate + 1e-9, step), 4)
    accs = [float(correct[order[: n - int(round(n * r))]].mean()) for r in rates]
    return rates, accs


def all_metrics(probs_T, y):
    mean = probs_T.mean(0)
    pred, p1, conf = mean.argmax(1), mean[:, 1], mean.max(1)
    correct = pred == y
    def safe(fn, *a, **k):
        try:
            return float(fn(*a, **k))
        except ValueError:
            return float("nan")
    m = {
        "acc": float(correct.mean()),
        "bal_acc": safe(balanced_accuracy_score, y, pred),
        "precision": safe(precision_score, y, pred, zero_division=0),
        "recall": safe(recall_score, y, pred, zero_division=0),
        "f1": safe(f1_score, y, pred, zero_division=0),
        "f1_macro": safe(f1_score, y, pred, average="macro", zero_division=0),
        "mcc": safe(matthews_corrcoef, y, pred),
        "roc_auc": safe(roc_auc_score, y, p1),
        "auprc": safe(average_precision_score, y, p1),
        "nll": float(-np.mean(np.log(mean[np.arange(len(y)), y] + EPS))),
        "brier": float(np.mean((p1 - y) ** 2)),
        "ece": ece_score(y, p1),                              # reliability of P(hallucinated)
        "ece_top": ece_score(correct.astype(float), conf),    # top-label ECE
        "pos_rate": float((pred == 1).mean()),
        "tp": int(((pred == 1) & (y == 1)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()), "fn": int(((pred == 0) & (y == 1)).sum()),
    }
    for name, u in uncertainty_scores(probs_T).items():
        for k, v in selective_metrics(correct, u, y, pred).items():
            m[f"{name}_{k}"] = v
    return m


PRIMARY_SCORE = {"det": "msp", "det_ts": "msp", "mcd": "var", "ens": "var", "bayes": "var"}


def with_primary(m, method):
    """Copy the primary score's selective metrics to un-prefixed keys."""
    s = PRIMARY_SCORE[method]
    out = dict(m)
    for k in ("aurc", "eaurc", "acc_rej20", "acc_rej50", "f1_rej20", "f1_rej50", "bal_acc_rej20",
              "bal_acc_rej50", "pos_kept_rej20", "pos_kept_rej50", "err_auroc", "safety_ratio"):
        out[k] = m.get(f"{s}_{k}", float("nan"))
    out["score"] = s
    return out


# =============================================================================
# One run (train -> evaluate -> save), resumable
# =============================================================================
def run_one(phase, method, hp, seed, data, cfg, root, device, cw, log, save_full):
    rdir = os.path.join(root, phase, method, tag_of(method, hp), f"seed_{seed}")
    done = os.path.join(rdir, "result.json")
    fp = data["fingerprint"]
    if os.path.exists(done):
        with open(done) as f:
            res = json.load(f)
        if res.get("fingerprint") != fp:
            raise RuntimeError(f"{rdir} was produced with different settings or data. "
                               f"Delete {root} (or use a new `dataset` name) and run again.")
        return res

    os.makedirs(rdir, exist_ok=True)
    t0 = time.time()
    model, history = train_model(method, hp, data, seed, cfg, device, cw)
    train_time = time.time() - t0

    set_seed(seed + 12345)                                    # reproducible MC sampling
    T = 1 if method == "det" else cfg.T
    t0 = time.time()
    pv = predict(model, method, data["Xva"], T)
    pt = predict(model, method, data["Xte"], T)
    infer_time = time.time() - t0
    yv, yt = data["yva"].cpu().numpy(), data["yte"].cpu().numpy()
    mv, mt = with_primary(all_metrics(pv, yv), method), with_primary(all_metrics(pt, yt), method)

    if save_full:      # final runs: keep every stochastic pass
        np.savez_compressed(os.path.join(rdir, "pred.npz"), val=pv.astype(np.float32),
                            test=pt.astype(np.float32), y_val=yv, y_test=yt)
        if cfg.save_models:
            torch.save(model.state_dict(), os.path.join(rdir, "model.pt"))
    else:              # tuning runs: keep averaged probabilities only (small)
        np.savez_compressed(os.path.join(rdir, "pred_mean.npz"),
                            val=pv.mean(0).astype(np.float32), test=pt.mean(0).astype(np.float32))

    n_params = sum(p.numel() for p in model.parameters())
    res = {"phase": phase, "method": method, "tag": tag_of(method, hp), "hp": hp, "seed": seed,
           "fingerprint": fp,
           "n_params": n_params, "epochs_run": len(history), "train_time_s": train_time,
           "infer_time_s": infer_time, "val": mv, "test": mt}
    with open(os.path.join(rdir, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    with open(done, "w") as f:                                # written last = done marker
        json.dump(res, f, indent=1)
    log.info(f"[{phase}] {method:5s} {tag_of(method, hp):14s} seed {seed:3d} | "
             f"val nll {mv['nll']:.4f} acc {mv['acc']:.4f} | test acc {mt['acc']:.4f} "
             f"aurc {mt['aurc']:.4f} | {len(history)} ep, {train_time:.0f}s"
             + (f" | sigma {history[-1]['sigma_fc1_median']:.4f}" if method == "bayes" else ""))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


# =============================================================================
# Summaries
# =============================================================================
KEY_METRICS = ["acc", "bal_acc", "precision", "recall", "f1", "f1_macro", "mcc", "roc_auc", "auprc",
               "nll", "brier", "ece", "ece_top", "aurc", "eaurc", "acc_rej20", "acc_rej50",
               "f1_rej20", "f1_rej50", "bal_acc_rej20", "bal_acc_rej50", "err_auroc", "safety_ratio"]


def summarise(rows, split, group_cols):
    recs = []
    for r in rows:
        rec = {c: r[c] for c in group_cols}
        rec.update({k: r[split].get(k, np.nan) for k in KEY_METRICS})
        recs.append(rec)
    df = pd.DataFrame(recs)
    agg = df.groupby(group_cols, sort=False)[KEY_METRICS].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def fmt_table(df, cols):
    out = pd.DataFrame({"method": df["method"]})
    for c in cols:
        out[c] = [f"{m:.4f} ± {s:.4f}" if np.isfinite(s) else f"{m:.4f}"
                  for m, s in zip(df[f"{c}_mean"], df[f"{c}_std"].fillna(np.nan))]
    return out.to_string(index=False)


# =============================================================================
# Main entry point
# =============================================================================
def _tune_and_select(widths, cfg, data, root, device, cw, log):
    grid = []
    for w in widths:
        grid.append(("det", {"width": w, "p": cfg.det_dropout}))
        for p in cfg.mcd_rates:
            grid.append(("mcd", {"width": w, "p": p}))
        for k in cfg.kl_scales:
            for lv in cfg.init_logvars:
                grid.append(("bayes", {"width": w, "kl_scale": k, "init_logvar": lv}))
    log.info(f"TUNE: widths {widths} -> {len(grid)} configs x {len(cfg.tune_seeds)} seeds")
    tune_rows = [run_one("tune", m, hp, s, data, cfg, root, device, cw, log, save_full=False)
                 for (m, hp) in grid for s in cfg.tune_seeds]

    tv = summarise(tune_rows, "val", ["method", "tag"])
    tt = summarise(tune_rows, "test", ["method", "tag"])
    tuning = tv.merge(tt, on=["method", "tag"], suffixes=("_val", "_test"))
    tuning.to_csv(os.path.join(root, "tuning_summary.csv"), index=False)

    sel_col = f"{cfg.select_metric}_mean_val"
    asc = LOWER_IS_BETTER[cfg.select_metric]
    selected = {}
    for m in ("det", "mcd", "bayes"):
        sub = tuning[tuning["method"] == m].sort_values(sel_col, ascending=asc)
        best_tag = sub.iloc[0]["tag"]
        selected[m] = next(r["hp"] for r in tune_rows if r["method"] == m and r["tag"] == best_tag)

    tuning["width"] = tuning["tag"].str.extract(r"h(\d+)_").astype(int)
    sweep = (tuning.sort_values(sel_col, ascending=asc).groupby(["method", "width"]).first()
             .reset_index()[["method", "width", "tag", sel_col, "acc_mean_val", "aurc_mean_val"]])
    sweep.to_csv(os.path.join(root, "width_sweep_val.csv"), index=False)
    return tune_rows, tuning, selected, sweep


def run_all(cfg, train, val, test, device=None):
    """
    cfg   : Config
    train, val, test : (embeddings [N, d] array, labels [N] array with 1 = hallucinated)
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = os.path.join(cfg.out_root, cfg.dataset, cfg.encoder)
    os.makedirs(root, exist_ok=True)

    # ---------------- logging ----------------
    log = logging.getLogger(f"defer.{cfg.dataset}.{cfg.encoder}")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(os.path.join(root, "log.txt")), logging.StreamHandler()):
        h.setFormatter(fmt); log.addHandler(h)

    # ---------------- data ----------------
    (Xtr, ytr), (Xva, yva), (Xte, yte) = train, val, test
    for y in (ytr, yva, yte):
        assert set(np.unique(y)) <= {0, 1}, "labels must be 0/1 with 1 = hallucinated"
    T_ = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
    data = {"Xtr": T_(Xtr, torch.float32), "ytr": T_(ytr, torch.long),
            "Xva": T_(Xva, torch.float32), "yva": T_(yva, torch.long),
            "Xte": T_(Xte, torch.float32), "yte": T_(yte, torch.long)}
    cw = None
    if cfg.class_weights:
        counts = np.bincount(np.asarray(ytr), minlength=2)
        cw = torch.tensor(len(ytr) / (2.0 * counts), dtype=torch.float32, device=device)

    # ---------------- run info (for the repo) ----------------
    info = {"config": asdict(cfg), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "versions": _versions(),
            "data": {s: {"n": int(len(y)), "pos_rate": float(np.mean(y)), "dim": int(np.asarray(X).shape[1]),
                         "md5_X": md5(np.asarray(X, dtype=np.float32)), "md5_y": md5(np.asarray(y))}
                     for s, X, y in (("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte))},
            "class_weights": None if cw is None else cw.tolist(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    data["fingerprint"] = fingerprint(cfg, {s: (v["md5_X"], v["md5_y"]) for s, v in info["data"].items()})
    info["fingerprint"] = data["fingerprint"]
    with open(os.path.join(root, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    log.info(f"=== {cfg.dataset} / {cfg.encoder} on {info['gpu']} | "
             f"train {len(ytr)}, val {len(yva)}, test {len(yte)} ===")

    # ---------------- 1-2. tuning grid + selection on validation ----------------
    widths = list(cfg.widths)
    while True:
        tune_rows, tuning, selected, sweep = _tune_and_select(widths, cfg, data, root, device, cw, log)
        best_w = {m: hp["width"] for m, hp in selected.items()}
        extra = [w for w in cfg.extra_widths if w not in widths]
        if cfg.extend_if_boundary and extra and max(best_w.values()) == max(widths):
            log.info(f"Best width at grid edge ({best_w}); extending grid with {extra}")
            widths += extra
            continue
        break
    with open(os.path.join(root, "selected_configs.json"), "w") as f:
        json.dump({"select_metric": cfg.select_metric, "width_grid": widths, "selected": selected}, f, indent=1)
    log.info("\nWIDTH SWEEP (validation, best config per width):\n"
             + sweep.pivot(index="width", columns="method", values=f"{cfg.select_metric}_mean_val").to_string())
    log.info(f"SELECTED: {json.dumps(selected)}")

    # ---------------- 3. final runs ----------------
    det_seeds = list(range(cfg.final_seeds[0], cfg.final_seeds[0] + cfg.ens_size * cfg.ens_groups))
    det_seeds = sorted(set(det_seeds) | set(cfg.final_seeds))
    final_rows = [run_one("final", "det", selected["det"], s, data, cfg, root, device, cw, log, True)
                  for s in det_seeds]
    for m in ("mcd", "bayes"):
        final_rows += [run_one("final", m, selected[m], s, data, cfg, root, device, cw, log, True)
                       for s in cfg.final_seeds]

    # ---------------- 4. derived: temperature scaling and ensembles ----------------
    def load_pred(method, hp, seed):
        d = np.load(os.path.join(root, "final", method, tag_of(method, hp), f"seed_{seed}", "pred.npz"))
        return d["val"], d["test"], d["y_val"], d["y_test"]

    derived, curves = [], []
    for s in cfg.final_seeds:                                  # det + temperature scaling
        pv, pt, yv, yt = load_pred("det", selected["det"], s)
        t = fit_temperature(pv, yv)
        pt_ts = apply_temperature(pt, t)
        derived.append({"method": "det_ts", "seed": s, "temperature": t,
                        "val": with_primary(all_metrics(apply_temperature(pv, t), yv), "det_ts"),
                        "test": with_primary(all_metrics(pt_ts, yt), "det_ts")})
    for g in range(cfg.ens_groups):                            # disjoint deep ensembles
        members = det_seeds[g * cfg.ens_size:(g + 1) * cfg.ens_size]
        preds = [load_pred("det", selected["det"], s) for s in members]
        pv = np.concatenate([p[0] for p in preds]); pt = np.concatenate([p[1] for p in preds])
        yv, yt = preds[0][2], preds[0][3]
        derived.append({"method": "ens", "seed": g, "members": members,
                        "val": with_primary(all_metrics(pv, yv), "ens"),
                        "test": with_primary(all_metrics(pt, yt), "ens")})
        np.savez_compressed(os.path.join(root, "final", f"ens_group{g}_pred.npz"), val=pv, test=pt)

    # ---------------- 5. report ----------------
    # metrics are always recomputed from the saved predictions, so re-running the cell
    # after a code update refreshes every table without retraining
    base_rows = []
    for r in final_rows:
        if r["method"] == "det" and r["seed"] not in cfg.final_seeds:
            continue
        pv, pt, yv, yt = load_pred(r["method"], r["hp"], r["seed"])
        r = dict(r)
        r["val"] = with_primary(all_metrics(pv, yv), r["method"])
        r["test"] = with_primary(all_metrics(pt, yt), r["method"])
        base_rows.append(r)
    report_rows = base_rows + derived
    for r in report_rows:
        r.setdefault("tag", tag_of(r["method"], selected[r["method"]]) if r["method"] in selected
                     else tag_of("det", selected["det"]))
    final = summarise(report_rows, "test", ["method"])
    order = {"det": 0, "det_ts": 1, "mcd": 2, "ens": 3, "bayes": 4}
    final = final.sort_values("method", key=lambda c: c.map(order)).reset_index(drop=True)
    final.to_csv(os.path.join(root, "final_summary_test.csv"), index=False)
    summarise(report_rows, "val", ["method"]).to_csv(os.path.join(root, "final_summary_val.csv"), index=False)

    long = []                                                  # every score for every run (long format)
    for r in report_rows:
        for k, v in r["test"].items():
            if k != "score":
                long.append({"method": r["method"], "seed": r["seed"], "metric": k, "value": v})
    pd.DataFrame(long).to_csv(os.path.join(root, "final_all_metrics_test.csv"), index=False)

    # rejection curves with each method's primary score
    for r in report_rows:
        m = r["method"]
        if m in ("det", "det_ts", "mcd", "bayes"):
            base = "det" if m == "det_ts" else m
            _, pt, _, yt = load_pred(base, selected[base], r["seed"])
            if m == "det_ts":
                pt = apply_temperature(pt, r["temperature"])
        else:
            pt = np.load(os.path.join(root, "final", f"ens_group{r['seed']}_pred.npz"))["test"]
            yt = data["yte"].cpu().numpy()
        correct = pt.mean(0).argmax(1) == yt
        rates, accs = rejection_curve(correct, uncertainty_scores(pt)[PRIMARY_SCORE[m]])
        curves += [{"method": m, "seed": r["seed"], "rejection_rate": a, "accuracy": b}
                   for a, b in zip(rates, accs)]
    pd.DataFrame(curves).to_csv(os.path.join(root, "final_rejection_curves.csv"), index=False)

    with open(os.path.join(root, "final_runs.json"), "w") as f:
        json.dump(report_rows, f, indent=1, default=float)

    log.info("\nFINAL TEST RESULTS (mean ± std over seeds / ensembles):\n"
             + fmt_table(final, ["acc", "f1", "nll", "ece", "aurc", "acc_rej20", "err_auroc", "safety_ratio"]))
    log.info(f"All outputs written to {root}")
    return final


# =============================================================================
# Re-evaluate a saved final model on other embeddings (cross-dataset / shift)
# =============================================================================
def evaluate_saved(run_dir, X, y, cfg, device=None):
    """run_dir = <root>/final/<method>/<tag>/seed_<s>; X, y from another dataset (same encoder)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(run_dir, "result.json")) as f:
        res = json.load(f)
    method, hp = res["method"], res["hp"]
    model = build_model(method, hp, np.asarray(X).shape[1], cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    set_seed(res["seed"] + 12345)
    probs = predict(model, method, torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device),
                    1 if method == "det" else cfg.T)
    return with_primary(all_metrics(probs, np.asarray(y)), method)
