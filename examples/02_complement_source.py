"""Complementing a source model (formalism B).

A physical model is right almost everywhere but misses an effect in one region (a bump near x = (0.7, 0.3)).
The agents learn on the stream and answer only where they measure that they beat the model; elsewhere the model
answers (status 2). Writes docs/assets/complement_map.png.  Run: python examples/02_complement_source.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import ctxlearn as cl
from ctxlearn import Params, sources
from _common import backend

T = 6000
r = np.random.default_rng(1)
X = r.uniform(0, 1, (T, 2))
model = lambda x: np.sin(3 * x[..., 0]) * np.cos(2 * x[..., 1])                       # the physical model
bump = lambda x: 0.8 * np.exp(-((x[..., 0] - 0.7) ** 2 + (x[..., 1] - 0.3) ** 2) / (2 * 0.08 ** 2))
Y = model(X) + bump(X) + r.normal(0, 0.03, T)

S = sources.source_predictions(sources.Frozen(model), X, Y)
p = Params(radius=0.25, tau=3.0, memory=150, length_scale=0.1, noise=0.01, n_min=10, neighbours_predict=False)
yh, status, info = cl.prequential(X, Y, S, p, backend=backend())

last = slice(T // 2, None)
rm = lambda a: np.sqrt(np.mean((a[last] - Y[last]) ** 2))
inb = bump(X[last]) > 0.1
print(f"second half RMSE: model {rm(S):.3f}, model + agents {rm(yh):.3f}   ({info})")
print(f"  inside the bump : model {np.sqrt(np.mean((S[last][inb] - Y[last][inb]) ** 2)):.3f}, "
      f"with agents {np.sqrt(np.mean((yh[last][inb] - Y[last][inb]) ** 2)):.3f}")
print(f"  elsewhere       : model {np.sqrt(np.mean((S[last][~inb] - Y[last][~inb]) ** 2)):.3f}, "
      f"with agents {np.sqrt(np.mean((yh[last][~inb] - Y[last][~inb]) ** 2)):.3f}")
print(f"  the model answered {np.mean(status[last] == 2):.0%} of the second half")

fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.9))
g = np.linspace(0, 1, 120); G = np.stack(np.meshgrid(g, g), -1)
im = ax[0].contourf(g, g, bump(G), levels=12, cmap="Reds"); ax[0].set_title("what the model misses", fontsize=10)
L = X[last]; who = status[last]
ax[1].scatter(L[who == 2, 0], L[who == 2, 1], s=2, color="#bbbbbb", label="model answers")
ax[1].scatter(L[who == 0, 0], L[who == 0, 1], s=3, color="#1b6ca8", label="agents answer")
ax[1].set_title("who answers (second half of the stream)", fontsize=10); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8, markerscale=4, frameon=False)
for a in ax:
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal"); a.set_xlabel("x1")
ax[0].set_ylabel("x2")
fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(__file__), "..", "docs", "assets", "complement_map.png"), dpi=150)
