"""Learning in a changing environment (formalism A).

A 2-D function changes twice, without warning:
  - t = 3000: LOCAL abrupt drift, only in the quadrant x1 > 0.5, x2 > 0.5;
  - t = 6000: GLOBAL abrupt drift, everywhere.
Prequential protocol (predict, then learn). Compared:
  linear (recursive least squares), window kernel (kernel ridge refitted every 250 examples on the last 1500),
  agents with a linear source, agents with the window kernel as source.
Writes docs/assets/drift_error.png and docs/assets/drift_agents.png.  Run: python examples/01_drift.py
"""
import os
import time

import matplotlib.pyplot as plt
import matplotlib.patches as mp
import numpy as np

import ctxlearn as cl
from ctxlearn import Params, sources
from _common import COLORS, backend, rolling_rmse

T, LOCAL, GLOBAL = 9000, 3000, 6000
r = np.random.default_rng(0)
X = r.uniform(0, 1, (T, 2))
g = lambda X: np.sin(6 * X[:, 0]) + np.cos(5 * X[:, 1])
quad = (X[:, 0] > 0.5) & (X[:, 1] > 0.5)
t = np.arange(T)
Y = g(X)
Y = np.where((t >= LOCAL) & quad, -g(X) + 1.5, Y)          # local drift
Y = np.where(t >= GLOBAL, 2 - g(X), Y)                       # global drift
Y = Y + r.normal(0, 0.05, T)

p = Params(radius=0.3, tau=3.0, memory=150, length_scale=0.15, noise=0.01, n_min=10, capacity=256)
runs = {}
S_lin = sources.source_predictions(sources.RecursiveLinear(2, lam=0.999), X, Y)
S_ker = sources.source_predictions(sources.WindowKernel(window=1500, every=250, length_scale=0.15, ridge=1e-6, centres=300), X, Y)
runs["linear"] = S_lin
runs["window kernel"] = S_ker
# a weak source (linear): neighbours may answer for it; a strong source (window kernel): only covering agents
for name, S, pp in (("agents", S_lin, p), ("agents + window kernel", S_ker, Params(**{**p.asdict(), "neighbours_predict": False}))):
    t0 = time.time(); yh, status, info = cl.prequential(X, Y, S, pp, backend=backend())
    runs[name] = yh; print(f"{name:24s} {time.time() - t0:5.1f} s  {info}  source answered {np.mean(status == 2):.0%}")

print("\nRMSE                       all    after local drift (2000)   after global drift (2000)")
for name, yh in runs.items():
    e2 = (yh - Y) ** 2
    print(f"{name:24s} {np.sqrt(e2.mean()):6.3f}   {np.sqrt(e2[LOCAL:LOCAL+2000].mean()):10.3f}   {np.sqrt(e2[GLOBAL:GLOBAL+2000].mean()):18.3f}")

out = os.path.join(os.path.dirname(__file__), "..", "docs", "assets")
fig, ax = plt.subplots(figsize=(9, 3.6))
for name, yh in runs.items():
    ax.plot(rolling_rmse((yh - Y) ** 2), label=name, color=COLORS[name], lw=1.6)
for x0, lab in ((LOCAL, "local drift"), (GLOBAL, "global drift")):
    ax.axvline(x0, color="k", ls=":", lw=1); ax.text(x0 + 60, ax.get_ylim()[1] * 0.92, lab, fontsize=9)
ax.set_xlabel("examples seen"); ax.set_ylabel("rolling RMSE (300)"); ax.set_ylim(0, None)
ax.legend(frameon=False, ncol=2, fontsize=9); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(out, "drift_error.png"), dpi=150)

# agents at the end of the stream (NumPy reference, to read their boxes)
m = cl.ReferenceAgents(2, p)
for k in range(T):
    m.learn_one(X[k], Y[k], S_lin[k])
fig, ax = plt.subplots(figsize=(4.2, 4.2))
for a in m.slots:
    if a is not None:
        ax.add_patch(mp.Rectangle(a.lo, *(a.hi - a.lo), fill=False, lw=1, color=COLORS["agents"]))
ax.add_patch(mp.Rectangle((0.5, 0.5), 0.5, 0.5, color="#d1495b", alpha=0.12, lw=0))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_title(f"{m.n_agents} agents after the stream", fontsize=10)
ax.set_xlabel("x1"); ax.set_ylabel("x2")
fig.tight_layout(); fig.savefig(os.path.join(out, "drift_agents.png"), dpi=150)
