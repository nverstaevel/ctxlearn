# Examples

All examples are in [`examples/`](https://github.com/nverstaevel/ctxlearn/tree/main/examples), run in seconds
with the Rust engine, and produce the figures below.

## 01: a world that changes, locally then globally

`python examples/01_drift.py`

A 2-D function changes at t = 3000 in one quadrant only, then everywhere at t = 6000. Agents with a linear source
and agents complementing a window kernel are compared with the two sources alone.

![rolling RMSE](assets/drift_error.png)

| RMSE | whole stream | 2000 examples after the local drift | 2000 after the global drift |
|---|---|---|---|
| linear (recursive least squares) | 1.039 | 1.474 | 1.001 |
| window kernel | 0.815 | 1.210 | 1.159 |
| agents (linear source) | 0.359 | 0.608 | **0.407** |
| agents + window kernel (`neighbours_predict=False`) | **0.344** | **0.463** | 0.515 |

What to look at:

- After the **local** drift, the agents re-learn only the quadrant. The window kernel must wait until its whole
  window has turned over.
- When the window kernel is good (before 3000, after 8000), agents + window kernel **is** the window kernel: the
  safe default.

![agents' boxes](assets/drift_agents.png)

## 02: a physical model with a blind spot

`python examples/02_complement_source.py`

The model is right everywhere except near (0.7, 0.3), where it misses a bump. The agents learn on the stream and
answer only where they measurably beat it.

![who answers](assets/complement_map.png)

| RMSE, second half of the stream | model | model + agents |
|---|---|---|
| inside the bump | 0.393 | **0.031** |
| elsewhere | 0.033 | 0.033 |

Elsewhere, the agents neither help nor hurt. Where they answer outside the bump, they reproduce the model. The model
still answers 60 % of the time.

## 03: many streams at once (JAX)

`python examples/03_many_streams_jax.py`

One compiled program runs several seeds with `vmap`. This is the GPU use case. On a CPU, the Rust engine is faster.
