import numpy as np
import pytest

import ctxlearn as cl

rust = pytest.mark.skipif("rust" not in cl.backends(), reason="needs the Rust extension")


def _collective(seed=0, T=3000):
    r = np.random.default_rng(seed)
    X = r.uniform(0, 1, (T, 3))
    Y = np.sin(6 * X[:, 0]) + X[:, 1] ** 2
    c = cl.Collective(3, cl.Params(memory=100, radius=0.5, length_scale=0.3, noise=0.01, zone_follows=False,
                                   adapt_every=50))
    return c, X, Y


@rust
def test_explain_gradient_is_exact():
    c, X, Y = _collective()
    c.learn(X, Y, np.zeros(len(Y)))
    for x in np.random.default_rng(1).uniform(0.1, 0.9, (5, 3)):
        e = c.explain(x)
        if e["value"] is None:
            continue
        yh = c.predict(x[None], [0.0])[0][0]
        assert abs(e["value"] - yh) < 1e-9
        h = 1e-5
        fd = [(c.predict((x + h * u)[None], [0.0])[0][0] - c.predict((x - h * u)[None], [0.0])[0][0]) / (2 * h)
              for u in np.eye(3)]
        assert np.allclose(e["gradient"], fd, atol=1e-4)
        assert abs(e["weights"].sum() - 1) < 1e-12


@rust
def test_history_lineage_and_rules():
    from ctxlearn import inspect as ins
    c, X, Y = _collective()
    h = ins.History()
    for a in range(0, len(Y), 500):
        c.learn(X[a:a + 500], Y[a:a + 500], np.zeros(500))
        h.record(c)
    s = h.snaps[-1]
    assert s["t"] == len(Y)
    assert (s["born"] <= len(Y)).all() and (s["seen"] >= 0).all()
    M, ids = h.activity()
    assert M.shape == (len(ids), len(h.snaps)) and M.sum() > 0
    lab, prof = ins.families(s)
    assert lab.shape == s["id"].shape and prof.shape[1] == 3
    book = ins.rulebook(s, ["a", "b", "c"], bounds=(np.zeros(3), np.ones(3)))
    assert "y depends on" in book
    tl = ins.timeline(h)
    assert tl["births"].shape[1] == len(h.snaps)
    Xm, ym = c.memory(int(s["id"][0]))
    assert Xm.shape[1] == 3 and len(ym) == len(Xm)


def test_recursive_linear_stays_bounded_with_forgetting():
    r = np.random.default_rng(0)
    X = r.uniform(0, 1, (60000, 6))
    y = np.sin(6 * X[:, 1]) + (X[:, 0] > 0.5) + 0.1 * r.normal(size=len(X))
    s = cl.sources.RecursiveLinear(6, lam=0.999)
    worst = 0.0
    for t in range(len(X)):
        worst = max(worst, abs(s.predict_one(X[t])))
        s.learn_one(X[t], y[t])
    assert worst < 50


@rust
def test_boundary_split_turns_a_hidden_jump_into_a_zone_boundary():
    r = np.random.default_rng(0)
    X = r.uniform(0, 1, (6000, 2))
    Y = np.where(X[:, 0] < 0.5, 0.0, 2.0) + np.sin(3 * X[:, 1]) + 0.05 * r.normal(size=len(X))
    base = dict(memory=200, radius=2.0, length_scale=0.5, noise=0.01, zone_follows=False, adapt_every=50,
                capacity=20)
    off = cl.Collective(2, cl.Params(**base))
    on = cl.Collective(2, cl.Params(**base, boundary_split=0.05))
    for c in (off, on):
        c.learn(X, Y, np.zeros(len(Y)))
    s = on.snapshot()
    assert s["boundary_splits"] >= 1 and off.snapshot()["boundary_splits"] == 0
    cuts = np.r_[s["lo"][:, 0], s["hi"][:, 0]]
    assert np.min(np.abs(cuts - 0.5)) < 0.05          # one zone side sits on the true jump


@rust
def test_dormant_agents_keep_a_regime_and_wake_up_when_it_returns():
    r = np.random.default_rng(1)
    X = r.uniform(0, 1, (12000, 1))
    f = [lambda x: np.sin(6 * x[:, 0]), lambda x: 1.5 - 2 * x[:, 0]]
    Y = np.concatenate([f[0](X[:4000]), f[1](X[4000:8000]), f[0](X[8000:])]) + 0.05 * r.normal(size=len(X))
    c = cl.Collective(1, cl.Params(memory=100, radius=2.0, length_scale=0.3, noise=0.01, dormancy=True,
                                   capacity=10, neighbours_predict=False))
    c.learn(X[:4000], Y[:4000], np.zeros(4000))
    first = set(c.snapshot()["id"].tolist())
    c.learn(X[4000:8000], Y[4000:8000], np.zeros(4000))
    s = c.snapshot()
    assert s["dormant"].any() and set(s["id"][s["dormant"]].tolist()) <= first
    c.learn(X[8000:], Y[8000:], np.zeros(4000))
    s = c.snapshot()
    assert s["wakes"].sum() >= 1
    awake_old = [i for i, dm in zip(s["id"].tolist(), s["dormant"]) if i in first and not dm]
    assert awake_old, "an agent of the first regime should be awake again"


@rust
def test_distilled_tree_cuts_where_the_mechanism_changes():
    pytest.importorskip("sklearn")
    from ctxlearn import inspect as ins
    r = np.random.default_rng(3)
    X = r.uniform(0, 1, (8000, 3))
    Y = np.where(X[:, 0] < 0.5, np.sin(6 * X[:, 1]), 2 * X[:, 2] + 1) + 0.05 * r.normal(size=len(X))
    c = cl.Collective(3, cl.Params(memory=150, radius=0.5, length_scale=0.3, noise=0.01, zone_follows=False,
                                   adapt_every=50, boundary_split=0.05, capacity=40))
    c.learn(X, Y, np.zeros(len(Y)))
    t = ins.distill_tree(c, X[-3000:], max_leaves=2)
    root = t.tree.tree_
    assert root.feature[0] == 0 and abs(root.threshold[0] - 0.5) < 0.05
    assert all(0 <= L["confidence"] <= 1 and 0 <= L["purity"] <= 1 for L in t.leaves)
    assert "y depends on" in t.text()
