# ctxlearn

**Self-organising kernel context agents for learning in changing environments, and alongside the models you
already have.**

`ctxlearn` implements *context agents* from the theory of Adaptive Multi-Agent Systems (AMAS). The input
space is covered by agents. Each agent owns a box, a bounded memory of examples and a small Gaussian-process
model, and decides **locally**:

- whether it is competent where an example falls;
- whether it should retract, extend, forget or disappear;
- whether it does better than the **source**, the global model it complements.

When it does not, the source answers.

## Two uses

1. **Learning in a dynamic environment.**
   - The world changes at unknown times and places.
   - Each agent keeps a sliding memory, so after a change only the agents that see it re-learn (locality).
   - They recover exactly once their memory has turned over.
2. **Complementing source models.**
   - You already have a model: physical, linear, a network trained elsewhere, or a kernel refitted on a window.
   - Agents take over only where their measured error is below the source's (criticality < 1).
   - With no useful agent the collective *is* the source, a safe default.

**Documentation, examples and results: <https://nverstaevel.github.io/ctxlearn/>** · **[Live demo in your browser](https://nverstaevel.github.io/ctxlearn/demo/)**

- The two formalisms, with what is proved (Lean 4) and what is not, are on
  [The two formalisms](https://nverstaevel.github.io/ctxlearn/formalisms/).
- Benchmarks, including where the approach is weak, are on
  [Results](https://nverstaevel.github.io/ctxlearn/results/).

## Install

```bash
pip install ctxlearn            # NumPy reference + Rust engine (wheel)
pip install "ctxlearn[jax]"     # + JAX engine (CPU/GPU, vmap over streams)
```

From source, you need a Rust toolchain (<https://rustup.rs>):

```bash
pip install maturin && maturin develop --release
```

## Use

```python
import numpy as np
from ctxlearn import Params, prequential, sources

S = sources.source_predictions(sources.RecursiveLinear(X.shape[1]), X, Y)   # the model you complement
yhat, status, info = prequential(X, Y, S, Params(length_scale=1.0, memory=300), backend="rust")
# status[t]: 0 = covering agents answered, 1 = neighbours, 2 = the source (fallback)
```

The source is independent of the agents, so its predictions are computed once and shared by every backend.
Any callable can serve as a fixed source: `sources.Frozen(f)`.

## Backends

| backend | what | when |
|---|---|---|
| `numpy` | plain reference, readable, slow | checking, teaching |
| `rust` | compiled, per-agent O(M²) incremental updates, parallel over streams | default on CPU |
| `jax` | fixed shapes, `lax.scan`, `vmap` over streams | many streams or seeds at once, on GPU |

All three are tested to give the same decisions, and predictions equal to rounding (`tests/test_parity.py`).

## License

MIT or Apache-2.0, at your option.
