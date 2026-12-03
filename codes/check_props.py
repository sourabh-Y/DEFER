"""Numerical checks of Propositions 1-3 (Section 4.5) and the temperature-scaling remark.

Run: python check_props.py
All probabilities are computed in a numerically stable way (p and 1-p separately),
so very confident inputs (p_bar near 0 or 1) are handled correctly.
"""
import numpy as np
from scipy.special import expit, xlogy

rng = np.random.default_rng(0)


def stats(z):
    """z: (n, T) logit differences -> p_bar(1-p_bar), u, I, v, delta (all per row)."""
    T = z.shape[1]
    p, q = expit(z), expit(-z)                     # p_t and 1 - p_t, both accurate
    pb, qb = p.mean(1), q.mean(1)
    amb = pb * qb                                  # p_bar (1 - p_bar)
    small = np.where((pb < qb)[:, None], p, q)     # use the small side for the variance
    u = small.var(1, ddof=1)
    def H(a, b):                                   # binary entropy in nats, stable near 0 and 1
        lo = np.minimum(a, b)
        return -xlogy(lo, lo) - (1 - lo) * np.log1p(-lo)
    I = H(pb, qb) - H(p, q).mean(1)
    zc = z - z.mean(1, keepdims=True)
    v = zc.var(1, ddof=1)
    delta = np.abs(zc).max(1)
    return amb, u, I, v, delta


# ---------------------------------------------------------------- Props 1 and 2
print("Propositions 1 and 2 (arbitrary predictions, including very confident ones)")
for T in (2, 5, 20):
    n = 200_000
    zbar = rng.uniform(-12, 12, (n, 1))            # p_bar down to about 6e-6 from 0 or 1
    spread = 10 ** rng.uniform(-2, 0.7, (n, 1))    # from little to very large disagreement
    z = zbar + spread * rng.standard_normal((n, T))
    amb, u, I, v, d = stats(z)
    r1 = (I / (2 * (T - 1) / T * u)).min()
    r2 = (u / (T / (T - 1) * amb)).max()
    print(f"  T={T:2d}: min I / (2(T-1)/T u) = {r1:.4f} (>= 1),  "
          f"max u / (T/(T-1) pb(1-pb)) = {r2:.4f} (<= 1)")

# ---------------------------------------------------------------- Prop 3 (relative form)
print("\nProposition 3, relative form: |eps| <= C * delta for delta <= 1")
worst_u = worst_I = 0.0
for T in (2, 5, 20):
    n = 200_000
    zbar = rng.uniform(-12, 12, (n, 1))            # p_bar from about 6e-6 to 1 - 6e-6
    w = rng.standard_normal((n, T))
    w -= w.mean(1, keepdims=True)
    w /= np.abs(w).max(1, keepdims=True)
    delta = 10 ** rng.uniform(-2, 0, (n, 1))       # 0.01 <= delta <= 1
    z = zbar + delta * w
    amb, u, I, v, d = stats(z)
    eps_u = u / (amb ** 2 * v) - 1
    eps_I = I / ((T - 1) / (2 * T) * amb * v) - 1
    cu, cI = np.max(np.abs(eps_u) / d), np.max(np.abs(eps_I) / d)
    worst_u, worst_I = max(worst_u, cu), max(worst_I, cI)
    conf = np.minimum(expit(zbar[:, 0]), expit(-zbar[:, 0])) < 1e-3
    print(f"  T={T:2d}: max |eps_u|/delta = {cu:.3f}, max |eps_I|/delta = {cI:.3f}  "
          f"(confident subset s_c<1e-3: {np.max(np.abs(eps_u[conf]) / d[conf]):.3f}, "
          f"{np.max(np.abs(eps_I[conf]) / d[conf]):.3f})")
print(f"  empirical C: variance {worst_u:.3f}, mutual information {worst_I:.3f}")

# Why the absolute form is too weak: at p_bar = 0.99 the leading term is tiny
zb = np.log(0.99 / 0.01)
z = np.array([[zb - 0.5, zb + 0.5]])
amb, u, I, v, d = stats(z)
print(f"\n  example p_bar~0.99, delta=0.5: leading term {amb[0]**2 * v[0]:.3e}, "
      f"u = {u[0]:.3e}, delta^3 = {d[0]**3:.3e}  -> an O(delta^3) bound says nothing here")

# ---------------------------------------------------------------- Temperature scaling
print("\nTemperature scaling and the confidence ranking")
softmax = lambda x, th: np.exp(x / th - (x / th).max()) / np.exp(x / th - (x / th).max()).sum()
# Binary: max prob = sigmoid(|z|/theta), monotone in |z| for every theta > 0
zz = rng.normal(0, 1, 10_000)                      # moderate logits: no floating-point saturation
ranks = [np.argsort(expit(np.abs(zz) / th), kind="stable") for th in (0.3, 1, 5)]
print("  binary: ranking identical for theta in {0.3, 1, 5}:",
      all(np.array_equal(ranks[0], r) for r in ranks[1:]))
# Three classes: the ranking flips
A, B = np.array([1.0, 0.0, 0.0]), np.array([0.0, -0.1, -10.0])
for th in (1.0, 10.0):
    print(f"  3 classes, theta={th:4.1f}: max prob A = {softmax(A, th).max():.3f}, "
          f"B = {softmax(B, th).max():.3f}")