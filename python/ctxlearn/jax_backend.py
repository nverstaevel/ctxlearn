"""JAX backend: fixed shapes, one `lax.scan` over the stream, `vmap`-able over streams (seeds) for GPU throughput.

Same semantics as `reference.py`, with overflow='forget' only. Shapes: C = capacity agents, M = memory, d = inputs.
Each agent keeps its memory in M slots (a `valid` mask) and G = inverse of the masked matrix
    A = K(valid, valid) + noise * I   on valid slots,   identity on invalid slots,
so that the posterior mean is mu + k(x)^T G (y - mu) with everything masked. Replacing one slot costs O(M^2):
    clear(j)   G <- G - G[:, j] G[j, :] / G[j, j], then row/column j <- e_j          (Schur downdate)
    insert(j)  u = G r, s = a - r^T u;  G <- G + u u^T / s, G[:, j] = G[j, :] = -u / s, G[j, j] = 1 / s
Only the agents covering or neighbouring x (at most `max_active`) are evaluated and updated at each step, so a
step costs O(max_active * M^2) whatever the capacity. Rounding control: the agent with the most incremental
updates is recomputed exactly (O(M^3)) when it reaches `refresh`.
"""
from __future__ import annotations

from functools import partial

import numpy as np

from .params import Params

try:
    import jax
    import jax.numpy as jnp
    from jax import lax
except ImportError as e:  # pragma: no cover
    raise ImportError("the JAX backend needs `pip install ctxlearn[jax]`") from e

jax.config.update("jax_enable_x64", True)
EPS = 1e-12


def init_state(d: int, p: Params):
    C, M = p.capacity, p.memory
    f = jnp.float64
    return dict(
        alive=jnp.zeros(C, bool), lo=jnp.zeros((C, d), f), hi=jnp.zeros((C, d), f),
        err=jnp.zeros(C, f), errsrc=jnp.zeros(C, f),
        X=jnp.zeros((C, M, d), f), Y=jnp.zeros((C, M), f), valid=jnp.zeros((C, M), bool), age=jnp.zeros((C, M), jnp.int64),
        G=jnp.broadcast_to(jnp.eye(M, dtype=f), (C, M, M)), t=jnp.zeros((), jnp.int64), cnt=jnp.zeros(C, jnp.int64),
        truncated=jnp.zeros((), jnp.int64),
        ls=jnp.full((C, d), p.length_scale, f), since=jnp.zeros(C, jnp.int64),
        created=jnp.zeros((), jnp.int64), destroyed=jnp.zeros((), jnp.int64),
    )


# ---------------------------------------------------------------- local model (one agent) -----------
def _kvec(X, x, ls):
    """ls: one length scale per input dimension (the agent's sensitivity)."""
    return jnp.exp(-0.5 * (((X - x) / ls) ** 2).sum(-1))


def _predict_agent(X, Y, valid, G, x, ls):
    n = jnp.maximum(valid.sum(), 1); mu = jnp.where(valid, Y, 0.0).sum() / n
    alpha = G @ jnp.where(valid, Y - mu, 0.0)
    return mu + (jnp.where(valid, _kvec(X, x, ls), 0.0) @ alpha)


def _exact_G(X, valid, ls, noise):
    M = X.shape[0]
    K = jnp.exp(-0.5 * (((X[:, None] - X[None]) / ls) ** 2).sum(-1))
    m2 = valid[:, None] & valid[None]
    A = jnp.where(m2, K, 0.0) + jnp.eye(M) * jnp.where(valid, noise, 1.0)
    return jnp.linalg.inv(A)


def _replace_slot(X, Y, valid, age, G, j, x, y, t, ls, noise):
    """Put (x, y) in slot j (whatever was there is forgotten); O(M^2)."""
    M = X.shape[0]; e = jnp.eye(M)[j]
    gj = G[:, j]; G = G - jnp.outer(gj, gj) / G[j, j]                 # clear j (N2)
    G = G * (1 - e)[:, None] * (1 - e)[None, :] + jnp.outer(e, e)
    valid = valid.at[j].set(False)
    r = jnp.where(valid, _kvec(X, x, ls), 0.0)                          # new row, zero on j and invalid slots
    u = G @ r; s = 1.0 + noise - r @ u                                  # insert j (N1)
    G = G + jnp.outer(u, u) / s
    G = G.at[:, j].set(-u / s).at[j, :].set(-u / s).at[j, j].set(1.0 / s)
    return X.at[j].set(x), Y.at[j].set(y), valid.at[j].set(True), age.at[j].set(t), G


def _adapt_agent(X, Y, valid, ls, lo, hi, p: Params):
    """Learned sensitivity (see reference._adapt): gradient ascent on the log marginal likelihood of the agent's
    memory w.r.t. log length scales; the box follows; G is recomputed exactly. O(adapt_steps * M^3)."""
    M = X.shape[0]; n = jnp.maximum(valid.sum(), 1)
    yc = jnp.where(valid, Y - jnp.where(valid, Y, 0.0).sum() / n, 0.0)
    D2 = (X[:, None] - X[None]) ** 2; m2 = valid[:, None] & valid[None]
    blo, bhi = np.log(p.length_scale / p.sensitivity_range), np.log(p.length_scale * p.sensitivity_range)

    def step(th, _):
        l = jnp.exp(th); Kf = jnp.exp(-0.5 * (D2 / l ** 2).sum(-1))
        G = jnp.linalg.inv(jnp.where(m2, Kf, 0.0) + jnp.eye(M) * jnp.where(valid, p.noise, 1.0))
        al = G @ yc; W = jnp.where(m2, (jnp.outer(al, al) - G) * Kf, 0.0)
        g = 0.5 * jnp.einsum("ij,ijk->k", W, D2) / l ** 2 / n
        return jnp.clip(th + p.adapt_rate * g / jnp.maximum(1.0, jnp.abs(g).max()), blo, bhi), None

    th, _ = lax.scan(step, jnp.log(ls), None, length=p.adapt_steps)
    new = jnp.exp(th)
    if p.zone_follows:
        mid = 0.5 * (lo + hi); h = 0.5 * (hi - lo) * new / ls; lo, hi = mid - h, mid + h
    return new, lo, hi, _exact_G(X, valid, new, p.noise)


def _slot_for(valid, age):
    """First free slot, else the oldest example (overflow='forget')."""
    free = ~valid
    return jnp.where(free.any(), jnp.argmax(free), jnp.argmin(jnp.where(valid, age, jnp.iinfo(jnp.int64).max)))


# ---------------------------------------------------------------- collective -------------------------
def _inside(st, x, margin):
    return st["alive"] & jnp.all(st["lo"] - margin <= x, -1) & jnp.all(x <= st["hi"] + margin, -1)


def _gather(mask, k):
    """Indices of the first k True entries of mask (slot order), and which of them are real."""
    idx = jnp.argsort(~mask, stable=True)[:k]
    return idx, mask[idx]


def _predict_idx(st, idx, x, p):
    return jax.vmap(_predict_agent, (0, 0, 0, 0, None, 0))(
        st["X"][idx], st["Y"][idx], st["valid"][idx], st["G"][idx], x, st["ls"][idx])


def predict_one(st, x, s, p: Params):
    K = min(p.max_active, p.capacity)
    nb = _inside(st, x, p.neighbourhood); idx, real = _gather(nb, K)
    f = _predict_idx(st, idx, x, p)
    useful = (st["valid"][idx].sum(-1) >= p.n_min) & (st["err"][idx] < st["errsrc"][idx]) & real
    cov = _inside(st, x, 0.0)[idx] & useful
    w = 1.0 / jnp.maximum(st["err"][idx], EPS)

    def combine(mask):
        ww = jnp.where(mask, w, 0.0); return (ww @ f) / jnp.maximum(ww.sum(), EPS), mask.any()

    v0, a0 = combine(cov)
    v1, a1 = combine(useful & p.neighbours_predict)
    yhat = jnp.where(a0, v0, jnp.where(a1, v1, s))
    status = jnp.where(a0, 0, jnp.where(a1, 1, 2))
    return yhat, status


def _insert(st, k, do, x, y, p):
    """Insert (x, y) in the memory of agent k if do (O(M^2))."""
    j = _slot_for(st["valid"][k], st["age"][k])
    X2, Y2, v2, a2, G2 = _replace_slot(st["X"][k], st["Y"][k], st["valid"][k], st["age"][k], st["G"][k], j, x, y,
                                       st["t"], st["ls"][k], p.noise)
    w = lambda new, old: jnp.where(do, new, old)
    return dict(st, X=st["X"].at[k].set(w(X2, st["X"][k])), Y=st["Y"].at[k].set(w(Y2, st["Y"][k])),
                valid=st["valid"].at[k].set(w(v2, st["valid"][k])), age=st["age"].at[k].set(w(a2, st["age"][k])),
                G=st["G"].at[k].set(w(G2, st["G"][k])), cnt=st["cnt"].at[k].add(do.astype(jnp.int64)))


def learn_one(st, x, y, s, p: Params):
    C, M = p.capacity, p.memory; K = min(p.max_active, C); eta = p.ema; tau2 = p.tau ** 2
    es = (y - s) ** 2
    nbm = _inside(st, x, p.neighbourhood); idx, real = _gather(nbm, K)
    trunc = (nbm.sum() > K).astype(jnp.int64)
    f = _predict_idx(st, idx, x, p)
    e2 = jnp.full(C, jnp.inf).at[idx].set(jnp.where(real, (y - f) ** 2, jnp.inf))
    inK = jnp.zeros(C, bool).at[idx].set(real)
    n = st["valid"].sum(-1)
    cov = _inside(st, x, 0.0) & inK; any_cov = cov.any()

    # covered: wrong agents retract, the others learn
    wrong = cov & (n >= p.n_min) & (e2 > tau2 * st["err"])
    learn_cov = cov & ~wrong

    # not covered: best neighbour extends, or an agent is created
    nb = nbm & inK
    jn = jnp.argmin(jnp.where(nb, e2, jnp.inf))
    extend = (~any_cov) & nb.any() & (e2[jn] <= tau2 * st["err"][jn])
    create = (~any_cov) & ~extend
    crit = st["err"] / jnp.maximum(st["errsrc"], EPS)
    free = ~st["alive"]
    kc = jnp.where(free.any(), jnp.argmax(free), jnp.argmax(jnp.where(st["alive"], crit, -jnp.inf)))
    onehot = lambda k: jnp.arange(C) == k
    learn = jnp.where(any_cov, learn_cov, extend & onehot(jn))

    # retraction (vectorised over agents)
    c = jnp.maximum(st["hi"] - st["lo"], 1e-9); dlo = (x - st["lo"]) / c; dhi = (st["hi"] - x) / c
    jd = jnp.argmin(jnp.minimum(dlo, dhi), -1); oh = jax.nn.one_hot(jd, x.shape[0], dtype=bool)
    low = jnp.take_along_axis(dlo, jd[:, None], 1)[:, 0] <= jnp.take_along_axis(dhi, jd[:, None], 1)[:, 0]
    lo = jnp.where(wrong[:, None] & oh & low[:, None], x + 1e-6 * c, st["lo"])
    hi = jnp.where(wrong[:, None] & oh & ~low[:, None], x - 1e-6 * c, st["hi"])
    collapsed = wrong & (jnp.take_along_axis(hi, jd[:, None], 1)[:, 0] <= jnp.take_along_axis(lo, jd[:, None], 1)[:, 0])

    # extension of the chosen neighbour (5 % margin)
    m = 0.05 * (hi - lo); ext = (extend & onehot(jn))[:, None]
    lo = jnp.where(ext, jnp.minimum(lo, x - m), lo); hi = jnp.where(ext, jnp.maximum(hi, x + m), hi)

    upd = learn | (wrong if p.errors_on_failure else jnp.zeros_like(wrong))
    err = jnp.where(upd, (1 - eta) * st["err"] + eta * e2, st["err"])
    errsrc = jnp.where(upd, (1 - eta) * st["errsrc"] + eta * es, st["errsrc"])
    st = dict(st, lo=lo, hi=hi, err=err, errsrc=errsrc)

    # memory insertion: the gathered agents that learn, in one batched update (gather, vmap, scatter) ...
    do = learn[idx] & real; t = st["t"]

    def ins(X, Y, v, a, G, dk, ls):
        j = _slot_for(v, a)
        X2, Y2, v2, a2, G2 = _replace_slot(X, Y, v, a, G, j, x, y, t, ls, p.noise)
        w = lambda new, old: jnp.where(dk, new, old)
        return w(X2, X), w(Y2, Y), w(v2, v), w(a2, a), w(G2, G)

    Xs, Ys, vs, as_, Gs = jax.vmap(ins)(st["X"][idx], st["Y"][idx], st["valid"][idx], st["age"][idx], st["G"][idx], do,
                                        st["ls"][idx])
    st = dict(st, X=st["X"].at[idx].set(Xs), Y=st["Y"].at[idx].set(Ys), valid=st["valid"].at[idx].set(vs),
              age=st["age"].at[idx].set(as_), G=st["G"].at[idx].set(Gs), cnt=st["cnt"].at[idx].add(do.astype(jnp.int64)),
              since=st["since"].at[idx].add(do.astype(jnp.int64)))
    if p.adapt_every:
        # learned sensitivity of the agents that just learned and are due (one at a time; usually none)
        due = do & (st["since"][idx] >= p.adapt_every) & (st["valid"][idx].sum(-1) >= 2 * p.n_min)

        def one(i, st):
            k = idx[i]

            def go(st):
                ls, lo, hi, G = _adapt_agent(st["X"][k], st["Y"][k], st["valid"][k], st["ls"][k], st["lo"][k], st["hi"][k], p)
                return dict(st, ls=st["ls"].at[k].set(ls), lo=st["lo"].at[k].set(lo), hi=st["hi"].at[k].set(hi),
                            G=st["G"].at[k].set(G), cnt=st["cnt"].at[k].set(0), since=st["since"].at[k].set(0))
            return lax.cond(due[i], go, lambda st: st, st)

        st = lax.fori_loop(0, K, one, st)
    # ... and the new agent (its slot is reset first)
    replaced = create & st["alive"][kc]
    rs = lambda a, v: a.at[kc].set(jnp.where(create, v, a[kc]))
    st = dict(st, lo=rs(st["lo"], x - p.radius / 2), hi=rs(st["hi"], x + p.radius / 2), err=rs(st["err"], es),
              errsrc=rs(st["errsrc"], es), valid=rs(st["valid"], jnp.zeros(M, bool)), G=rs(st["G"], jnp.eye(M)),
              cnt=rs(st["cnt"], jnp.zeros((), jnp.int64)), ls=rs(st["ls"], jnp.full(x.shape[0], p.length_scale)),
              since=rs(st["since"], jnp.zeros((), jnp.int64)))
    st = _insert(st, kc, create, x, y, p)

    alive = (st["alive"] & ~collapsed) | (create & onehot(kc))
    n = st["valid"].sum(-1)
    dead = alive & (n >= 3 * p.n_min) & (st["err"] / jnp.maximum(st["errsrc"], EPS) > p.destroy)
    alive = alive & ~dead
    valid = st["valid"] & alive[:, None]
    G = st["G"]                    # dead agents keep a stale G: they are masked everywhere and reset at creation
    cnt = jnp.where(alive, st["cnt"], 0)
    # rounding control: the agent with the most incremental updates is recomputed exactly once it reaches `refresh`
    rr = jnp.argmax(cnt); due = cnt[rr] >= p.refresh
    Grr = lax.cond(due, lambda: _exact_G(st["X"][rr], valid[rr], st["ls"][rr], p.noise), lambda: G[rr])
    G = G.at[rr].set(Grr); cnt = cnt.at[rr].set(jnp.where(due, 0, cnt[rr]))
    return dict(st, alive=alive, valid=valid, G=G, cnt=cnt, t=st["t"] + 1,
                created=st["created"] + create.astype(jnp.int64),
                destroyed=st["destroyed"] + (collapsed.sum() + dead.sum() + replaced).astype(jnp.int64),
                truncated=st["truncated"] + trunc)


@partial(jax.jit, static_argnums=(3,))
def prequential(X, Y, S, p: Params):
    """Predict then learn every example. X (T, d), Y (T,), S (T,) source predictions. Returns (yhat, status, state)."""
    if p.overflow != "forget":
        raise NotImplementedError("the JAX backend implements overflow='forget' only")
    st0 = init_state(X.shape[1], p)

    def step(st, xys):
        x, y, s = xys
        yhat, status = predict_one(st, x, s, p)
        return learn_one(st, x, y, s, p), (yhat, status)

    st, (yhat, status) = lax.scan(step, st0, (X, Y, S))
    return yhat, status, st


def prequential_many(X, Y, S, p: Params):
    """Several independent streams at once (leading axis), e.g. seeds: one compiled program, vmapped."""
    return jax.vmap(lambda a, b, c: prequential(a, b, c, p))(X, Y, S)


def to_numpy(st) -> dict:
    return {k: np.asarray(v) for k, v in st.items()}
