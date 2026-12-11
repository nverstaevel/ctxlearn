# User guide

## Install

```bash
pip install ctxlearn             # NumPy reference + Rust engine
pip install "ctxlearn[jax]"      # + JAX engine
```

From source (Rust toolchain from <https://rustup.rs>):

```bash
git clone https://github.com/nverstaevel/ctxlearn && cd ctxlearn
pip install maturin && maturin develop --release
```

The Rust crate can be used directly from Rust (`ctxlearn::Collective`, `ctxlearn::prequential`).

## The prequential loop

All backends run the same loop: **predict** each example, then **learn** it.

```python
import numpy as np
import ctxlearn as cl
from ctxlearn import Params, sources

# 1. predictions of the source you complement, made before each example is learnt
S = sources.source_predictions(sources.RecursiveLinear(X.shape[1], lam=0.999), X, Y)

# 2. the agents
yhat, status, info = cl.prequential(X, Y, S, Params(radius=0.3, length_scale=0.15, memory=150), backend="rust")
```

Example by example (NumPy reference), for instance when you act between predictions:

```python
m = cl.ReferenceAgents(n_features=d, params=Params())
src = sources.RecursiveLinear(d)
for x, y in stream:
    s = src.predict_one(x)
    y_hat, status = m.predict_one(x, s)
    ...                                  # use y_hat
    m.learn_one(x, y, s); src.learn_one(x, y)
```

## Batch use: learn, then predict

For a fixed data set, learn the training rows (shuffled, `passes` times), then predict test rows without learning:

```python
S_train, S_test = my_source.predict(X_train), my_source.predict(X_test)     # or zeros: no source
yhat, status, info = cl.fit_predict(X_train, Y_train, S_train, X_test, S_test,
                                    Params(length_scale=1.0, radius=4.0, overflow="split", adapt_every=20),
                                    backend="rust", passes=1, seed=0)
```

`numpy` and `rust` backends.

## Sources

| source | use |
|---|---|
| `ConstantMean()` | no prior model; the agents do everything |
| `RecursiveLinear(d, lam)` | a cheap trend; `lam < 1` forgets |
| `WindowKernel(window, every, length_scale, ridge, centres)` | a strong global model that follows drift by refitting on a window |
| `Frozen(f)` | any model you already have (physics, a trained network) |

## Parameters

| parameter | role | how to choose |
|---|---|---|
| `length_scale` | kernel scale of every agent | the scale of a good global kernel model on your (normalised) inputs |
| `noise` | kernel noise variance | 1e-3 to 1e-2 on normalised targets |
| `memory` | examples per agent | larger = more accurate, slower to recover after a drift (A2: recovery after `memory` examples) |
| `overflow` | `forget` (dynamic world) or `split` (fixed world) | `forget` unless the world is stationary |
| `radius` | side of a new agent's box | a few `length_scale` |
| `tau` | tolerance before an agent judges itself wrong | 2 to 5; smaller = more retractions |
| `n_min` | examples before an agent can be useful, wrong or destroyed | 10 |
| `destroy` | criticality above which an agent disappears | large (100) keeps young agents alive; destruction too early hurt in our tests |
| `neighbours_predict` | neighbours answer before the source | `True` with a weak source, `False` with a strong one |
| `errors_on_failure` | failures count in the criticality | keep `True` |
| `capacity` | maximum number of agents | when full, a new agent replaces the most critical |
| `refresh` | exact recomputation period of each inverse | 1000 (no measurable drift without it in our tests) |
| `max_active` | JAX only: agents evaluated per step | 4 to 16 |
| `adapt_every` | learned sensitivity: adapt the length scales every k additions (0 = off) | 20; try it when inputs may be irrelevant |
| `adapt_steps`, `adapt_rate` | gradient steps per adaptation, step on log scales | 5 and 0.3 |
| `sensitivity_range` | learned scales stay within `length_scale` / r and × r | 20 |
| `zone_follows` | the box stretches along dimensions the agent ignores | `True` |
| `zone` | `"box"`, or `"kernel"` (elliptic zones, experimental, NumPy only) | `"box"` |

Normalise inputs (and preferably targets) before use. Every length (`radius`, `length_scale`, `neighbourhood`)
is in input units.

## Backends

| backend | speed (10 inputs, `memory`=300) | notes |
|---|---|---|
| `numpy` | ~5 ms per example | the readable reference; the oracle in tests |
| `rust` | ~0.9 ms per example | default; work only on the agents covering the point |
| `jax` | ~15–25 ms per example on CPU | fixed shapes, `vmap` over streams: for many streams on a CUDA GPU. Apple GPUs (Metal) lack float64, which the incremental inverse needs. |

All three make the same decisions and give the same predictions up to rounding (`tests/test_parity.py`). The JAX
backend implements `overflow="forget"` only.
