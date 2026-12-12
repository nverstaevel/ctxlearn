"""05: reading the organisation (ctxlearn.inspect) on a system whose truth is known.

A 6-input system with 4 cells (boundaries x0 = 0.5, x3 = 0.5 on the left, oblique x4 + x5 = 1 on the right) and a
hidden mode A B A C A: in B the two left cells change function, in C the two right cells. Each regime depends on two
inputs, none of which is a boundary input of its cell. We learn the stream once, then ask the organisation what it
knows and compare with the truth, and with KernelSHAP on the same predictor.

It runs twice: with the classic collective, and with the two mechanisms added after reading the first run
(boundary_split: hidden boundaries become zone boundaries; dormancy: agents in lasting conflict step aside and
wake up when their regime returns). Then it puts the organisation side by side with KernelSHAP and LIME.

    python examples/05_reading_the_organisation.py      (about 15 minutes; needs `pip install shap lime`)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ctxlearn as cl
from ctxlearn import inspect as ins

OUT = __import__("os").environ.get("OUT", "docs/assets/")
D = 6
PAIRS = {0: (1, 2), 1: (4, 5), 2: (2, 5), 3: (1, 4), 4: (1, 2), 5: (2, 3), 6: (1, 3), 7: (2, 3)}
LEVEL = np.array([0.0, 1.0, -1.0, 0.5])
F = {0: lambda x: np.sin(2 * np.pi * x[:, 1]) + 2 * (x[:, 2] - 0.5),
     1: lambda x: 1.5 * np.cos(2 * np.pi * x[:, 4]) * x[:, 5],
     2: lambda x: 2 * x[:, 2] * x[:, 5] - 0.5,
     3: lambda x: 0.8 * np.sin(3 * np.pi * x[:, 1]) + x[:, 4],
     4: lambda x: 1.2 * np.sin(2 * np.pi * (x[:, 1] + x[:, 2])),
     5: lambda x: 2 * (x[:, 2] - x[:, 3]),
     6: lambda x: 2 * np.exp(-8 * ((x[:, 1] - 0.5) ** 2 + (x[:, 3] - 0.5) ** 2)) - 1,
     7: lambda x: np.sin(2 * np.pi * x[:, 2]) * np.cos(2 * np.pi * x[:, 3])}
PHASES = [("A", 0), ("B", 40000), ("A", 80000), ("C", 120000), ("A", 160000)]
T = int(__import__("os").environ.get("T", 200000))   # T=... for a quick try (figures not meaningful)
CHANGES = [a for _, a in PHASES[1:]]


def cell(X):
    return np.where(X[:, 0] < 0.5, np.where(X[:, 3] < 0.5, 0, 1), np.where(X[:, 4] + X[:, 5] < 1, 2, 3))


def regime(X, phase):
    c = cell(X)
    v = np.where(c < 2, phase == "B", phase == "C").astype(int)
    return 2 * c + v


def f(X, r):
    out = np.empty(len(X))
    for k in range(8):
        m = r == k
        if m.any():
            out[m] = F[k](X[m]) + LEVEL[k // 2]
    return out


def true_gradient(x, phase, h=1e-5):
    r = regime(x[None], phase)
    return np.array([(f((x + h * e)[None], r) - f((x - h * e)[None], r))[0] / (2 * h) for e in np.eye(D)])


rng = np.random.default_rng(0)
X = rng.uniform(0, 1, (T, D))
phase = np.empty(T, "<U1")
for (p, a), (_, b) in zip(PHASES, PHASES[1:] + [("", T)]):
    phase[a:b] = p
R = np.empty(T, int)
for p in "ABC":
    R[phase == p] = regime(X[phase == p], p)
Y = f(X, R) + 0.1 * rng.normal(size=T)

import time
MECH = dict(boundary_split=0.05, dormancy=True)
BASE = dict(capacity=100, memory=200, radius=0.5, length_scale=0.3, noise=0.01, tau=3.0, overflow="forget",
            n_min=10, destroy=100.0, zone_follows=False, adapt_every=50, adapt_steps=5)
src = cl.sources.RecursiveLinear(D, lam=0.999)
S = np.empty(T)
for t in range(T):
    S[t] = src.predict_one(X[t])
    src.learn_one(X[t], Y[t])


def run(extra):
    c = cl.Collective(D, cl.Params(**BASE, **extra))
    h = ins.History()
    P = np.empty(T)
    for a in range(0, T, 2000):
        P[a:a + 2000] = c.learn(X[a:a + 2000], Y[a:a + 2000], S[a:a + 2000])[0]
        h.record(c)
    return c, h, P


runs = {}
for name, extra in (("classic", {}), ("with the two mechanisms", MECH)):
    t0 = time.time()
    runs[name] = run(extra)
    P = runs[name][2]
    s = runs[name][0].snapshot()
    print(f"{name}: prequential RMSE {np.sqrt(np.mean((P - Y) ** 2)):.3f}, agents {len(s['id'])}, "
          f"boundary splits {s['boundary_splits']}, dormant {int(s['dormant'].sum())}, "
          f"wakes {int(s['wakes'].sum())}, {time.time() - t0:.0f} s")

B = (np.zeros(D), np.ones(D))
fin = "A"
names = ["cell 0", "cell 1", "cell 2", "cell 3"]


def grid(dims, fixed, n=120):
    u = np.linspace(0, 1, n)
    Q = np.tile(fixed, (n * n, 1))
    Q[:, dims[0]] = np.repeat(u, n)
    Q[:, dims[1]] = np.tile(u, n)
    return Q


def boundaries(ax, dims):
    if dims == (0, 3):
        ax.axvline(0.5, color="k", ls="--", lw=0.8)
        ax.plot([0, 0.5], [0.5, 0.5], "k--", lw=0.8)
    else:
        ax.plot([0, 1], [1, 0], "k--", lw=0.8)


# ---- 1. who answers where, against the truth, before and after
slices = [((0, 3), np.full(D, 0.5), "(x0, x3)"), ((4, 5), np.r_[0.75, 0.5, 0.5, 0.5, 0.5, 0.5], "(x4, x5) at x0 = 0.75")]
fig, axs = plt.subplots(2, 3, figsize=(13, 8.4))
for k, (dims, fixed, title) in enumerate(slices):
    Q = grid(dims, fixed)
    axs[k, 0].imshow(regime(Q, fin).reshape(120, 120).T, origin="lower", extent=[0, 1, 0, 1], cmap="Pastel1",
                     vmin=0, vmax=8, interpolation="nearest")
    axs[k, 0].set_title(f"true regime, {title}", fontsize=9)
    for j, name in enumerate(runs):
        ins.plot_map(runs[name][0], dims, fixed, "agent", ax=axs[k, j + 1], bounds=B)
        axs[k, j + 1].set_title(f"answering agent, {name}", fontsize=9)
    for ax in axs[k]:
        boundaries(ax, dims)
        ax.set_xlabel(f"x{dims[0]}")
        ax.set_ylabel(f"x{dims[1]}")
fig.tight_layout()
fig.savefig(OUT + "inspect_map.png", dpi=100)
plt.close(fig)

# ---- 2. life of the organisation, before and after
fig, axs = plt.subplots(3, 2, figsize=(15, 9), sharex=True)
for j, name in enumerate(runs):
    h = runs[name][1]
    ins.plot_timeline(h, cell, 4, "births", ax=axs[0, j], events=CHANGES, region_names=names)
    axs[0, j].set_title(f"{name}: births per cell (B changes cells 0, 1; C changes 2, 3)", fontsize=9)
    what = "dormancies" if name != "classic" else "criticality"
    ins.plot_timeline(h, cell, 4, what, ax=axs[1, j], events=CHANGES, region_names=names)
    axs[1, j].set_title(f"{name}: " + ("agents going dormant per cell" if what == "dormancies"
                                       else "median criticality err / errsrc per cell"), fontsize=9)
    ins.plot_recurrence(h, ax=axs[2, j], events=CHANGES, top=60)
    axs[2, j].set_title(f"{name}: activity of the 60 most active agents (by birth)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT + "inspect_life.png", dpi=100)
plt.close(fig)

c, h, _ = runs["with the two mechanisms"]
snap = c.snapshot()
lab, prof = ins.families(snap)

# ---- 3. summary of sensitivities
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, name in zip(axs, runs):
    sn = runs[name][0].snapshot()
    ins.plot_sensitivities(sn, families_=ins.families(sn)[0], ax=ax)
    ax.set_title(f"relevance per agent, {name} (colour: family)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT + "inspect_sensitivities.png", dpi=100)
plt.close(fig)

# ---- 4. local cards: exact gradient vs true gradient vs KernelSHAP vs LIME at the same points
import shap  # noqa: E402
from lime.lime_tabular import LimeTabularExplainer  # noqa: E402
bg = X[-2000:][np.random.default_rng(1).choice(2000, 50, replace=False)]
pts = [np.array([0.25, 0.3, 0.6, 0.25, 0.5, 0.5]), np.array([0.25, 0.3, 0.6, 0.75, 0.5, 0.5]),
       np.array([0.75, 0.3, 0.6, 0.5, 0.2, 0.2]), np.array([0.75, 0.3, 0.6, 0.5, 0.8, 0.8])]
at = ins.attributions(c, np.array(pts), bg, shap_samples=500)
fig, axs = plt.subplots(3, 4, figsize=(17, 9.5))
for k, x in enumerate(pts):
    info = ins.card(c, x, bounds=B)
    rg = regime(x[None], fin)[0]
    ins.plot_card(info, ax=axs[0, k], truth=true_gradient(x, fin))
    axs[0, k].set_title(f"true regime {rg} (needs x{PAIRS[rg][0]}, x{PAIRS[rg][1]})\n" + axs[0, k].get_title(), fontsize=8)
    for row, m, lbl in ((1, "shap", "KernelSHAP value (500 samples)"), (2, "lime", "LIME weight (1000 samples)")):
        phi = at[m][0][k]
        axs[row, k].barh(range(D), phi, color=["#3b6fb6" if v >= 0 else "#c0504d" for v in phi], height=0.6)
        axs[row, k].set_yticks(range(D), [f"x{j}" for j in range(D)])
        axs[row, k].invert_yaxis()
        axs[row, k].axvline(0, color="0.6", lw=0.8)
        axs[row, k].set_xlabel(lbl, fontsize=8)
        for j in PAIRS[rg]:
            axs[row, k].get_yticklabels()[j].set_color("#d9822b")
    for j in PAIRS[rg]:
        axs[0, k].get_yticklabels()[j].set_color("#d9822b")
fig.suptitle("same predictor, same points: the organisation (top), KernelSHAP (middle), LIME (bottom); "
             "orange labels: the inputs the true regime depends on", fontsize=10)
fig.tight_layout()
fig.savefig(OUT + "inspect_cards.png", dpi=100)
plt.close(fig)

# ---- 5. many points side by side: row-normalised |attribution| against the truth
rq = np.random.default_rng(2)
Xq = rq.uniform(0, 1, (400, D))
rr = regime(Xq, fin)
Xq = np.vstack([Xq[rr == g][:15] for g in (0, 2, 4, 6)])
rr = regime(Xq, fin)
truth = np.array([true_gradient(x, fin) for x in Xq])
rel = np.array([[j in PAIRS[g] for j in range(D)] for g in rr])
sel = np.array([[j in ({0, 3} if g < 4 else {0, 4, 5}) for j in range(D)] for g in rr])
at = ins.attributions(c, Xq, bg, shap_samples=300)
fig, axs = plt.subplots(1, 4, figsize=(13, 6), sharey=True)
ins.plot_compare(at, truth=truth, groups=rr, relevant=rel, axs=axs,
                 titles={"truth": "true |gradient|", "agents": "agents (exact gradient)", "shap": "KernelSHAP",
                         "lime": "LIME"})
fig.suptitle("60 points, 15 per regime (blue lines), row-normalised |attribution|; orange: inputs of the regime",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT + "inspect_compare.png", dpi=100)
plt.close(fig)
# ---- 5b. who is right? Two questions, two truths, scored on the same 60 points
# local mechanism: the true gradient of f at x. Replacement effect: exact interventional SHAP values of the TRUE
# function with the same background (KernelSHAP on f itself, many samples: nearly exact on 6 inputs).
f_true = lambda Z: f(Z, regime(Z, fin))
t = time.perf_counter()
shap_true = np.asarray(shap.KernelExplainer(f_true, bg).shap_values(Xq, nsamples=2000, silent=True))
cos = lambda A, Bm: np.array([np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12) if np.isfinite(a).all()
                              else np.nan for a, b in zip(A, Bm)])
scores = {}
for k, (A, sec) in at.items():
    scores[k] = dict(cos_gradient=cos(A, truth), cos_true_shap=cos(A, shap_true))
calls = {"agents": 0, "shap": 300 * len(bg), "lime": 1000}      # model evaluations per explained point
fig, axs = plt.subplots(1, 4, figsize=(17, 4))
meth = list(at)
col = {"agents": "#3b6fb6", "shap": "#c0504d", "lime": "#6a9f58"}
for ax, key, title in ((axs[0], "cos_gradient", "question 1, local mechanism:\ncosine with the TRUE GRADIENT"),
                       (axs[1], "cos_true_shap", "question 2, replacement effect:\ncosine with the TRUE SHAP VALUES")):
    data = [scores[m][key][np.isfinite(scores[m][key])] for m in meth]
    bp = ax.boxplot(data, tick_labels=meth, widths=0.5, patch_artist=True, showfliers=False)
    for patch, m in zip(bp["boxes"], meth):
        patch.set_facecolor(col[m]); patch.set_alpha(0.5)
    for i, dd in enumerate(data):
        ax.scatter(np.full(len(dd), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(dd)), dd, s=6,
                   color="k", alpha=0.5)
        ax.text(i + 1, 1.08, f"{np.median(dd):.2f}", ha="center", fontsize=9)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_ylim(-1.05, 1.15)
    ax.set_title(title, fontsize=9)
auc1, auc2 = ins.agreement(at, rel), ins.agreement(at, rel | sel)
xx = np.arange(len(meth))
axs[2].bar(xx - 0.2, [auc1[m] for m in meth], 0.4, color=[col[m] for m in meth], label="inputs of the regime")
axs[2].bar(xx + 0.2, [auc2[m] for m in meth], 0.4, color=[col[m] for m in meth], alpha=0.4,
           label="+ inputs that select the regime")
axs[2].axhline(0.5, color="0.6", ls="--", lw=0.8)
axs[2].set_xticks(xx, meth)
axs[2].set_ylim(0, 1)
axs[2].legend(fontsize=7, loc="lower right")
axs[2].set_title("ranking of the relevant inputs (AUC, 0.5 = chance)", fontsize=9)
ms = [max(at[m][1] * 1e3, 1e-4) for m in meth]
axs[3].bar(xx, ms, color=[col[m] for m in meth])
axs[3].set_yscale("log")
axs[3].set_xticks(xx, meth)
for i, m in enumerate(meth):
    axs[3].text(i, ms[i] * 1.3, f"{ms[i]:.3g} ms\n{calls[m]} model calls", ha="center", fontsize=8)
axs[3].set_ylim(1e-4, max(ms) * 20)
axs[3].set_title("cost per explained point (log scale)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT + "inspect_scores.png", dpi=100)
plt.close(fig)
print("\nwho is right (median over 60 points):")
for m in meth:
    print(f"  {m:6s} cos(true gradient) {np.nanmedian(scores[m]['cos_gradient']):+.2f}  "
          f"cos(true SHAP) {np.nanmedian(scores[m]['cos_true_shap']):+.2f}  "
          f"AUC regime {auc1[m]:.2f}  AUC +selectors {auc2[m]:.2f}  {at[m][1] * 1e3:.3g} ms/point, {calls[m]} calls")
print("  (true SHAP values: KernelSHAP on the true function, 2000 samples, "
      f"{(time.perf_counter() - t) / len(Xq) * 1e3:.0f} ms/point)")
print("\nagreement with the truth (AUC of |attribution| for the regime's inputs, 0.5 = chance):")
print("  mechanism only :", {k: round(v, 3) for k, v in ins.agreement(at, rel).items()})
print("  with selectors :", {k: round(v, 3) for k, v in ins.agreement(at, rel | sel).items()})
print("  time per point :", {k: f"{v[1] * 1e3:.1f} ms" for k, v in at.items()})

# ---- 6. stability: the same points explained twice
at2 = ins.attributions(c, Xq[:30], bg, shap_samples=300, seed=1)
at1 = {k: (v[0][:30], v[1]) for k, v in at.items()}
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, k in zip(axs, ("agents", "shap", "lime")):
    a, b = at1[k][0].ravel(), at2[k][0].ravel()
    m = np.isfinite(a) & np.isfinite(b)
    ax.scatter(a[m], b[m], s=8, alpha=0.6)
    lim = [min(a[m].min(), b[m].min()), max(a[m].max(), b[m].max())]
    ax.plot(lim, lim, color="0.6", lw=0.8)
    ax.set_title(f"{k}: run 1 vs run 2 (corr. {np.corrcoef(a[m], b[m])[0, 1]:.3f})", fontsize=9)
    ax.set_xlabel("run 1")
    ax.set_ylabel("run 2")
fig.tight_layout()
fig.savefig(OUT + "inspect_stability.png", dpi=100)
plt.close(fig)

# ---- 7. regimes recovered on a slice: agents' map vs clusters of SHAP and LIME attributions
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, homogeneity_score  # noqa: E402
dims, fixed = (0, 3), np.r_[0.5, 0.5, 0.5, 0.5, 0.3, 0.3]
Qs = grid(dims, fixed, n=24)
truth_s = regime(Qs, fin)
_, _, who = c.predict(Qs, np.zeros(len(Qs)))
ats = ins.attributions(c, Qs, bg, methods=("shap", "lime"), shap_samples=200)
k_true = len(set(truth_s.tolist()))
fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
panels = [("true regime", truth_s), ("answering agent (organisation)", who)]
for m in ("shap", "lime"):
    Z = np.abs(ats[m][0]) / np.maximum(np.abs(ats[m][0]).sum(1, keepdims=True), 1e-12)
    panels.append((f"{m.upper()}: k-means on |attribution|, k = {k_true}",
                   KMeans(k_true, n_init=10, random_state=0).fit_predict(Z)))
for ax, (t, L) in zip(axs, panels):
    _, inv = np.unique(L, return_inverse=True)
    ax.imshow(inv.reshape(24, 24).T, origin="lower", extent=[0, 1, 0, 1], cmap="tab20", interpolation="nearest")
    boundaries(ax, dims)
    score = "" if t == "true regime" else (f"\nARI {adjusted_rand_score(truth_s, L):.2f}, "
                                           f"homogeneity {homogeneity_score(truth_s, L):.2f}")
    ax.set_title(t + score, fontsize=9)
    ax.set_xlabel("x0")
    ax.set_ylabel("x3")
fig.tight_layout()
fig.savefig(OUT + "inspect_regimes.png", dpi=100)
plt.close(fig)

# ---- 8. a tree of rules distilled from the organisation, weighted by the agents' quality, against CART on the data
from sklearn.tree import DecisionTreeRegressor, export_text  # noqa: E402
Xr, Yr = X[-20000:], Y[-20000:]
rr_ = regime(Xr, fin)
rt = ins.distill_tree(c, Xr, max_leaves=8)
fig, ax = plt.subplots(figsize=(15, 5.5))
rt.plot(ax=ax)
fig.tight_layout()
fig.savefig(OUT + "inspect_tree.png", dpi=100)
plt.close(fig)
print("\n" + rt.text())
sizes = (3, 4, 6, 8, 12, 16, 24)
curve = {"rule tree (weighted by quality)": [], "rule tree (unweighted)": [], "CART on the data": []}
for L in sizes:
    for key, kw in (("rule tree (weighted by quality)", {}), ("rule tree (unweighted)", dict(weight="none"))):
        curve[key].append(adjusted_rand_score(rr_, ins.distill_tree(c, Xr, max_leaves=L, **kw).leaf_of(Xr)))
    cart = DecisionTreeRegressor(max_leaf_nodes=L, random_state=0).fit(Xr, Yr)
    curve["CART on the data"].append(adjusted_rand_score(rr_, cart.apply(Xr)))
    if L == 8:
        print("\nCART on the data, 8 leaves:\n" + export_text(cart, feature_names=[f"x{j}" for j in range(D)], decimals=2))
fig, ax = plt.subplots(figsize=(6, 4))
for key, sty in zip(curve, ("-o", "--o", ":s")):
    ax.plot(sizes, curve[key], sty, label=key)
ax.set_xlabel("number of leaves")
ax.set_ylabel("ARI of the leaves against the true regimes")
ax.set_ylim(0, 1)
ax.legend(fontsize=8)
ax.set_title("do the leaves follow the regimes?", fontsize=10)
fig.tight_layout()
fig.savefig(OUT + "inspect_tree_curve.png", dpi=100)
plt.close(fig)
print("ARI of the leaves vs true regimes:", {k: [round(v, 2) for v in vals] for k, vals in curve.items()}, "for", sizes)

print("\nrule book, 6 most active agents:")
print("\n".join(ins.rulebook(snap, bounds=B).splitlines()[:6]))
print("\nremembered regimes (dormant agents):")
print("\n".join(ins.rulebook(snap, bounds=B, dormant=True).splitlines()[:6]))
