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
    Params(radius=0.5, memory=40, capacity=32, length_scale=0.3, n_min=5, tau=2.0, adapt_every=10),  # sensitivity
    Params(radius=0.5, memory=40, capacity=32, length_scale=0.3, n_min=5, tau=2.0, adapt_every=7,
           zone_follows=False, adapt_steps=3),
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


@pytest.mark.skipif("rust" not in cl.backends(), reason="native extension not built")
def test_parity_split_sensitivity():
    """overflow='split' with learned sensitivity: Rust against the reference."""
    X, Y = stream(T=800, drift_at=10**9)
    S = sources.source_predictions(sources.ConstantMean(), X, Y)
    p = Params(radius=1.0, memory=30, capacity=64, length_scale=0.3, n_min=5, overflow="split", adapt_every=10)
    y0, s0, i0 = cl.prequential(X, Y, S, p, backend="numpy")
    y1, s1, i1 = cl.prequential(X, Y, S, p, backend="rust")
    assert i0 == i1 and i0["splits"] > 0
    assert np.allclose(y0, y1, atol=1e-6), np.abs(y0 - y1).max()


def test_sensitivity_finds_relevant_dimension():
    """An agent's length scales grow along a dimension its outputs ignore."""
    from ctxlearn.reference import ReferenceAgents
    r = np.random.default_rng(0); X = r.uniform(-1, 1, (300, 3)); Y = np.sin(3 * X[:, 0])
    A = ReferenceAgents(3, Params(radius=4.0, memory=100, length_scale=1.0, adapt_every=10))
    for x, y in zip(X, Y):
        A.learn_one(x, y, 0.0)
    ls = max((a for a in A.slots if a is not None), key=lambda a: a.n).ls
    assert ls[0] < 1.0 < ls[1] and ls[0] < 1.0 < ls[2], ls


@pytest.mark.skipif("rust" not in cl.backends(), reason="native extension not built")
def test_fit_predict_parity():
    X, Y = stream(T=500, drift_at=10**9); S = np.zeros(len(Y))
    p = Params(radius=0.5, memory=40, capacity=32, length_scale=0.3, n_min=5, adapt_every=10)
    a = cl.fit_predict(X[:400], Y[:400], S[:400], X[400:], S[400:], p, backend="numpy", passes=2)
    b = cl.fit_predict(X[:400], Y[:400], S[:400], X[400:], S[400:], p, backend="rust", passes=2)
    assert a[2] == b[2] and (a[1] == b[1]).all() and np.allclose(a[0], b[0], atol=1e-6)


def test_collective_matches_prequential_and_snapshots():
    """The live Collective, fed in chunks, gives exactly the prequential run; snapshots are consistent."""
    if "rust" not in cl.backends():
        pytest.skip("rust backend not built")
    r = np.random.default_rng(3); X = r.uniform(0, 1, (1500, 3)); Y = np.sin(6 * X[:, 0]) + 0.1 * r.normal(size=1500)
    S = np.zeros(1500); p = cl.Params(radius=0.3, length_scale=0.2, memory=40, adapt_every=10, zone_follows=False)
    y1, s1, _ = cl.prequential(X, Y, S, p, backend="rust")
    c = cl.Collective(3, p); parts = [c.learn(X[a:a + 500], Y[a:a + 500], S[a:a + 500]) for a in (0, 500, 1000)]
    assert np.array_equal(np.concatenate([q[0] for q in parts]), y1) and np.array_equal(np.concatenate([q[1] for q in parts]), s1)
    o = c.snapshot(); k = len(o["id"])
    assert o["lo"].shape == (k, 3) and o["ls"].shape == (k, 3) and len(set(o["id"].tolist())) == k and (o["id"] > 0).all()
    _, st, who = c.predict(X[:200], S[:200])
    assert ((who == 0) == (st == 2)).all() and set(who[who > 0].tolist()) <= set(o["id"][o["useful"]].tolist())
