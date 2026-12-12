# Examples

!!! tip "Start with the live demo"
    The [live demo](demo.md) runs the agents in your browser on a stream you can change with a click: bend the world
    in one place and watch only the agents there react, while a global model refitted on a window stays wrong for
    a long time. Then give the agents a model of the world as source, and watch them stay silent until that model
    goes wrong.

All the scripts below are in [`examples/`](https://github.com/nverstaevel/ctxlearn/tree/main/examples). Each runs
in seconds with the Rust engine and produces the figure shown.

| example | what it shows | formalism |
|---|---|---|
| [01: a world that changes](#01-a-world-that-changes-locally-then-globally) | local re-learning after a local drift; recovery after a global one | A |
| [02: a model with a blind spot](#02-a-physical-model-with-a-blind-spot) | agents correct a model only where it is wrong | B |
| [03: many streams at once](#03-many-streams-at-once-jax) | one compiled JAX program over many seeds | – |
| [04: learned sensitivity](#04-learned-sensitivity-which-inputs-matter) | each agent finds which inputs matter where it lives | – |
| [05: reading the organisation](inspect.md) | rules, who answers where, exact local gradients against KernelSHAP, the life of the organisation | – |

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

## 04: learned sensitivity, which inputs matter

`python examples/04_sensitivity.py`

There are 8 inputs, and the target depends on only two of them (\(\sin 3x_2 + x_3^2\)). The same agents run with one
length scale for all inputs (`adapt_every=0`) and with one length scale learned per input (`adapt_every=20`). Each
agent adapts its scales on its own memory, by gradient ascent on the marginal likelihood (see
[Concepts](concepts.md#learned-sensitivity)).

```python
yhat, status, info = cl.prequential(X, Y, S, Params(radius=3.0, length_scale=1.0, memory=150,
                                                    overflow="split", adapt_every=20), backend="rust")
```

![learned length scales and errors](assets/sensitivity.png)

| RMSE, second half of the stream (noise 0.05) | |
|---|---|
| agents, one length scale | 0.274 |
| agents, learned sensitivity | **0.058** |
| global GP fitted on the first half | 0.154 |
| global GP fitted on the first half, *told* which two inputs matter | 0.052 |

What to look at:

- The agents find the two useful inputs **on their own**: short length scales on \(x_2\) and \(x_3\), long ones,
  up to the bound of 20, everywhere else. The error falls almost to that of a model told the answer.
- The sensitivity is **per agent**: two regions can depend on different inputs. This helps less than one would hope
  when the regions themselves are separated by an oblique boundary (see the warning in
  [Concepts](concepts.md#learned-sensitivity)).
