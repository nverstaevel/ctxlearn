# API

## Python

### `ctxlearn.Params`
A frozen dataclass of hyper-parameters, shared by every backend. See the [user guide](guide.md#parameters).

### `ctxlearn.prequential(X, Y, S, params=None, backend="numpy", **kw)`
Predicts, then learns, each example of a stream.

- `X`: `(T, d)` inputs.
- `Y`: `(T,)` targets.
- `S`: `(T,)` source predictions, each made before that example was learnt.

Returns `(yhat, status, info)`:

- `status`: 0 = covering agents, 1 = neighbours, 2 = source.
- `info`: number of agents, created, destroyed, splits (and, for JAX, `truncated`).

### `ctxlearn.ReferenceAgents(n_features, params=None, **kw)`
The NumPy reference, one example at a time:

- `predict_one(x, s) -> (y_hat, status)`;
- `learn_one(x, y, s)`;
- `slots`: the agents, with `lo`, `hi`, `X`, `y`, `err`, `errsrc`;
- `n_agents`.

### `ctxlearn.sources`
- `ConstantMean`, `RecursiveLinear`, `WindowKernel`, `Frozen`: each provides `predict_one(x)` and
  `learn_one(x, y)`.
- `source_predictions(source, X, Y)`: the prequential predictions of a source on a stream.

### `ctxlearn.jax_backend`
- `prequential(X, Y, S, params)`: compiled with `jax.jit` and run with `lax.scan`.
- `prequential_many(X, Y, S, params)`: the same over a leading axis of streams, with `vmap`.

### `ctxlearn.backends()`
The list of available backends.

## Rust

```rust
use ctxlearn::{Collective, Params, Overflow};

let mut c = Collective::new(d, Params { length_scale: 0.15, memory: 150, ..Params::default() });
let (y_hat, status) = c.predict_one(&x, s);
c.learn_one(&x, y, s);

// a whole stream (row-major inputs), or many streams in parallel (feature "parallel")
let (yhat, status, info) = ctxlearn::prequential(&xs, &ys, &s, d, &params);
```
