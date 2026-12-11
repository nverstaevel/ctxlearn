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

__all__ = ["Params", "ReferenceAgents", "prequential", "sources", "backends"]
__version__ = "0.1.0.dev0"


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


def prequential(X, Y, S, params: Params | None = None, backend: str = "numpy", **kw):
    """Prequential run (predict, then learn, each example). S[t] = source prediction for X[t].

    Returns (yhat, status, info): status 0 = covering agents answered, 1 = neighbours, 2 = source (fallback)."""
    p = params or Params(**kw)
    X = np.asarray(X, float); Y = np.asarray(Y, float); S = np.asarray(S, float)
    if backend == "numpy":
        m = ReferenceAgents(X.shape[1], p); yh = np.empty(len(X)); stt = np.empty(len(X), int)
        for t in range(len(X)):
            yh[t], stt[t] = m.predict_one(X[t], S[t]); m.learn_one(X[t], Y[t], S[t])
        return yh, stt, dict(agents=m.n_agents, created=m.created, destroyed=m.destroyed, splits=m.splits)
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
