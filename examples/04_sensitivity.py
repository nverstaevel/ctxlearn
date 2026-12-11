"""Learned sensitivity: each agent learns, from its own memory, which inputs matter where it lives.

8 inputs; the target depends on two of them only (x2 and x3). Same agents with one length scale for all inputs
(adapt_every=0) or with one learned per input (adapt_every=20). Writes docs/assets/sensitivity.png.
Run: python examples/04_sensitivity.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import ctxlearn as cl
from ctxlearn import Params
from ctxlearn.reference import ReferenceAgents
from _common import COLORS, backend

T, d = 2500, 8
r = np.random.default_rng(2)
X = r.uniform(-1, 1, (T, d))
Y = np.sin(3 * X[:, 2]) + X[:, 3] ** 2 + r.normal(0, 0.05, T)
S = np.zeros(T)                                                    # no source: the agents do everything
base = dict(radius=3.0, neighbourhood=0.15, length_scale=1.0, memory=150, capacity=128, overflow="split")
half = slice(T // 2, None)
rm = lambda yh: np.sqrt(np.mean((yh[half] - Y[half]) ** 2))
res = {}
for name, ad in (("one length scale", 0), ("learned sensitivity", 20)):
    yh, st, info = cl.prequential(X, Y, S, Params(**base, adapt_every=ad), backend=backend())
    res[name] = rm(yh); print(f"{name:20s} RMSE (second half) {res[name]:.3f}   {info}")

# global GP on the first half, with one length scale, then with the two true inputs only (it is told which)
def gp(ls):
    k = lambda A, B: np.exp(-0.5 * (((A[:, None] - B[None]) / ls) ** 2).sum(-1))
    tr = slice(0, T // 2); mu = Y[tr].mean()
    a = np.linalg.solve(k(X[tr], X[tr]) + 0.0025 * np.eye(T // 2), Y[tr] - mu)
    return np.sqrt(np.mean((k(X[half], X[tr]) @ a + mu - Y[half]) ** 2))
ls_true = np.full(d, 1e6); ls_true[[2, 3]] = 0.5
print(f"global GP, one length scale: {gp(np.ones(d)):.3f};  told the two useful inputs: {gp(ls_true):.3f}")

# the learned length scales (NumPy reference, to read them)
A = ReferenceAgents(d, Params(**base, adapt_every=20))
for x, y in zip(X, Y):
    A.learn_one(x, y, 0.0)
L = np.array([a.ls for a in A.slots if a is not None and a.n >= 20])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
ax[0].boxplot([L[:, j] for j in range(d)], tick_labels=[f"x{j}" for j in range(d)], showfliers=False)
ax[0].set_yscale("log"); ax[0].axhline(1.0, color="#8a8a8a", lw=0.8, ls="--")
ax[0].set_ylabel("learned length scale (log)"); ax[0].set_title(f"{len(L)} agents: short = sensitive (target uses x2, x3)")
names = ["one length scale", "learned sensitivity", "global GP", "global GP told\nthe useful inputs"]
vals = [res["one length scale"], res["learned sensitivity"], gp(np.ones(d)), gp(ls_true)]
ax[1].barh(names[::-1], vals[::-1], color=["#bbbbbb", "#bbbbbb", COLORS["agents"], "#9ec1e0"])
for i, v in enumerate(vals[::-1]):
    ax[1].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
ax[1].set_xlabel("RMSE, second half (noise 0.05)"); ax[1].set_xlim(0, max(vals) * 1.25)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "docs", "assets", "sensitivity.png")
fig.savefig(out, dpi=130); print("wrote", os.path.normpath(out))
