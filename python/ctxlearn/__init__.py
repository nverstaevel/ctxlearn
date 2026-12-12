"""ctxlearn: self-organising kernel context agents (AMAS) for learning in changing environments and alongside
source models.

    from ctxlearn import Params, prequential, sources
    S = sources.source_predictions(sources.RecursiveLinear(d), X, Y)       # what the agents complement
    yhat, status, info = prequential(X, Y, S, Params(length_scale=1.0), backend="jax")

Backends: "numpy" (reference, slow), "jax" (compiled, vmap over streams, GPU), "rust" (compiled CPU, needs the
native extension built with maturin).
"""
from __future__ import annotations

import numpy as np

from . import sources
from .params import Params
from .reference import ReferenceAgents

__all__ = ["Params", "ReferenceAgents", "Collective", "prequential", "fit_predict", "sources", "backends"]
__version__ = "0.1.0.dev0"


class Collective:
    """A live collective (Rust backend), to learn a stream in chunks and look at the organisation in between.

        c = Collective(d, Params(...))
        yhat, status = c.learn(X, Y, S)              # prequential over the chunk
        yhat, status, who = c.predict(Xq, Sq)        # no learning; who = id of the answering agent, 0 = source
        org = c.snapshot()                           # id, lo, hi, ls, err, errsrc, n, useful, retractions, extensions,
                                                     # born, parent, seen, t
        info = c.explain(x)                          # answering agents, their values and exact gradients

    Agent ids are birth numbers, unique within the collective: they let you follow an agent across snapshots."""

    def __init__(self, n_features: int, params: Params | None = None, **kw):
        from . import _core
        p = params or Params(**kw)
        if p.zone != "box":
            raise NotImplementedError("zone='kernel' is experimental and implemented in the NumPy reference only")
        self._c = _core.Collective(int(n_features), p.asdict())

    def learn(self, X, Y, S):
        yh, st = self._c.learn(np.ascontiguousarray(X, float), np.asarray(Y, float), np.asarray(S, float))
        return np.asarray(yh), np.asarray(st)

    def predict(self, X, S):
        yh, st, who = self._c.predict(np.ascontiguousarray(X, float), np.asarray(S, float))
        return np.asarray(yh), np.asarray(st), np.asarray(who)

    def snapshot(self) -> dict:
        return {k: (np.asarray(v) if not isinstance(v, int) else v) for k, v in self._c.snapshot().items()}

    def explain(self, x) -> dict:
        """The agents answering at one point: ids, weights (sum 1), values, gradients (k, d), and the prediction's
        exact gradient = weights @ gradients. Empty arrays when the source answers."""
        ids, w, v, g = self._c.explain(np.ascontiguousarray(x, float))
        ids, w, v, g = np.asarray(ids), np.asarray(w), np.asarray(v), np.asarray(g)
        return {"ids": ids, "weights": w, "values": v, "gradients": g,
                "value": float(w @ v) if len(w) else None, "gradient": w @ g if len(w) else None}

    def memory(self, agent_id: int):
        """Examples held by a living agent, oldest first: (X (n, d), y (n,))."""
        X, y = self._c.memory(int(agent_id))
        return np.asarray(X), np.asarray(y)


def _rust_only(p: Params, backend: str):
    if backend != "rust" and (p.boundary_split > 0 or p.dormancy):
        raise NotImplementedError("boundary_split and dormancy are implemented in the Rust engine only")


def backends() -> list[str]:
    out = ["numpy"]
    try:
        from . import jax_backend  # noqa: F401
        out.append("jax")
    except ImportError:
        pass
    try:
        from . import _core  # noqa: F401
        out.append("rust")
    except ImportError:
        pass
    return out


def fit_predict(X, Y, S, Xt, St, params: Params | None = None, backend: str = "numpy", passes: int = 1,
                seed: int | None = 0, **kw):
    """Batch use: learn the training rows (`passes` times, shuffled with `seed`; None keeps the order), then predict
    the test rows without learning. S, St: source predictions on the training and test rows.

    Returns (yhat, status, info) for the test rows."""
    p = params or Params(**kw)
    X = np.asarray(X, float); Y = np.asarray(Y, float); S = np.asarray(S, float)
    Xt = np.asarray(Xt, float); St = np.asarray(St, float)
    r = np.random.default_rng(seed)
    order = np.concatenate([np.arange(len(X)) if seed is None else r.permutation(len(X)) for _ in range(passes)])
    X, Y, S = X[order], Y[order], S[order]
    _rust_only(p, backend)
    if backend == "numpy":
        m = ReferenceAgents(X.shape[1], p)
        for t in range(len(X)):
            m.learn_one(X[t], Y[t], S[t])
        out = [m.predict_one(x, s) for x, s in zip(Xt, St)]
        return (np.array([o[0] for o in out]), np.array([o[1] for o in out]),
                dict(agents=m.n_agents, created=m.created, destroyed=m.destroyed, splits=m.splits))
    if p.zone != "box":
        raise NotImplementedError("zone='kernel' is experimental and implemented in the NumPy reference only")
    if backend == "rust":
        from . import _core
        yh, stt, info = _core.fit_predict(np.ascontiguousarray(X), Y, S, np.ascontiguousarray(Xt), St, p.asdict())
        return np.asarray(yh), np.asarray(stt), dict(info)
    raise ValueError(f"fit_predict: backend {backend!r} not available (numpy, rust)")


def prequential(X, Y, S, params: Params | None = None, backend: str = "numpy", **kw):
    """Prequential run (predict, then learn, each example). S[t] = source prediction for X[t].

    Returns (yhat, status, info): status 0 = covering agents answered, 1 = neighbours, 2 = source (fallback)."""
    p = params or Params(**kw)
    X = np.asarray(X, float); Y = np.asarray(Y, float); S = np.asarray(S, float)
    _rust_only(p, backend)
    if backend == "numpy":
        m = ReferenceAgents(X.shape[1], p); yh = np.empty(len(X)); stt = np.empty(len(X), int)
        for t in range(len(X)):
            yh[t], stt[t] = m.predict_one(X[t], S[t]); m.learn_one(X[t], Y[t], S[t])
        return yh, stt, dict(agents=m.n_agents, created=m.created, destroyed=m.destroyed, splits=m.splits)
    if p.zone != "box":
        raise NotImplementedError("zone='kernel' is experimental and implemented in the NumPy reference only")
    if backend == "jax":
        from . import jax_backend as J
        yh, stt, st = J.prequential(X, Y, S, p)
        return np.asarray(yh), np.asarray(stt), dict(agents=int(st["alive"].sum()), created=int(st["created"]),
                                                     destroyed=int(st["destroyed"]), truncated=int(st["truncated"]))
    if backend == "rust":
        from . import _core
        yh, stt, info = _core.prequential(X, Y, S, p.asdict())
        return np.asarray(yh), np.asarray(stt), dict(info)
    raise ValueError(f"unknown backend {backend!r}; available: {backends()}")
