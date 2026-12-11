"""Many streams at once with JAX (one compiled program, `vmap` over seeds): the GPU use case.

Runs the drift stream of example 01 for several seeds in one call. On a CPU this is not faster than the Rust
engine; on a CUDA GPU the streams run in parallel.  Run: python examples/03_many_streams_jax.py
"""
import time

import numpy as np

from ctxlearn import Params, sources
from ctxlearn import jax_backend as J

T, SEEDS = 3000, 4
Xs, Ys, Ss = [], [], []
for seed in range(SEEDS):
    r = np.random.default_rng(seed); X = r.uniform(0, 1, (T, 2))
    Y = np.sin(6 * X[:, 0]) + np.cos(5 * X[:, 1]); Y = np.where(np.arange(T) >= T // 2, 2 - Y, Y) + r.normal(0, 0.05, T)
    Xs.append(X); Ys.append(Y); Ss.append(sources.source_predictions(sources.RecursiveLinear(2), X, Y))
X, Y, S = map(np.stack, (Xs, Ys, Ss))
p = Params(radius=0.3, memory=100, length_scale=0.15, capacity=64, max_active=8)
t0 = time.time(); yhat, status, state = J.prequential_many(X, Y, S, p); yhat.block_until_ready()
print(f"{SEEDS} streams x {T} examples in {time.time() - t0:.1f} s (compilation included)")
print("RMSE per stream:", np.round(np.sqrt(((np.asarray(yhat) - Y) ** 2).mean(1)), 3))
