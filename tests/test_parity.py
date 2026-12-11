"""The compiled backends must reproduce the NumPy reference: same decisions, predictions within rounding."""
import numpy as np
import pytest

import ctxlearn as cl
from ctxlearn import Params, sources


def stream(T=600, d=3, seed=0, drift_at=300):
    r = np.random.default_rng(seed); X = r.uniform(0, 1, (T, d))
    g1 = lambda X: np.sin(4 * X[:, 0]) + X[:, 1] ** 2
    g2 = lambda X: np.where(X[:, 0] < 0.5, -np.sin(4 * X[:, 0]), g1(X))          # local abrupt drift
    Y = np.where(np.arange(T) < drift_at, g1(X), g2(X)) + r.normal(0, 0.05, T)
    return X, Y


CASES = [
    Params(radius=0.5, memory=40, capacity=32, length_scale=0.3, n_min=5, tau=2.0),
    Params(radius=0.3, memory=20, capacity=8, length_scale=0.2, n_min=5, tau=2.0, destroy=1.5),   # full collective
    Params(radius=1.0, memory=60, capacity=16, length_scale=0.5, refresh=7),                      # frequent refresh
    Params(radius=0.5, memory=40, capacity=32, length_scale=0.3, n_min=5, neighbours_predict=False,
           errors_on_failure=False),                                                              # other rules
]


@pytest.mark.parametrize("p", CASES)
@pytest.mark.parametrize("backend", [b for b in ("jax", "rust") if b in cl.backends()])
def test_parity(p, backend):
    X, Y = stream()
    S = sources.source_predictions(sources.RecursiveLinear(X.shape[1]), X, Y)
    y0, s0, i0 = cl.prequential(X, Y, S, p, backend="numpy")
    y1, s1, i1 = cl.prequential(X, Y, S, p, backend=backend)
    assert (s0 == s1).mean() > 0.99, "decisions diverge"
    assert np.allclose(y0, y1, atol=1e-6), np.abs(y0 - y1).max()
    assert i0["agents"] == i1["agents"] and i0["created"] == i1["created"]


def test_default_is_source():
    """B1: with no useful agent the collective returns the source."""
    X, Y = stream(T=5)
    yh, st, _ = cl.prequential(X, Y, np.full(5, 7.0), Params(n_min=10))
    assert (st == 2).all() and np.allclose(yh, 7.0)


@pytest.mark.skipif("rust" not in cl.backends(), reason="native extension not built")
def test_parity_split():
    """overflow='split' (stationary use): Rust against the reference."""
    X, Y = stream(T=800, drift_at=10**9)
    S = sources.source_predictions(sources.ConstantMean(), X, Y)
    p = Params(radius=1.0, memory=30, capacity=64, length_scale=0.3, n_min=5, overflow="split")
    y0, s0, i0 = cl.prequential(X, Y, S, p, backend="numpy")
    y1, s1, i1 = cl.prequential(X, Y, S, p, backend="rust")
    assert i0 == i1 and i0["splits"] > 0
    assert np.allclose(y0, y1, atol=1e-6), np.abs(y0 - y1).max()
