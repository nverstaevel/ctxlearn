"""NumPy reference implementation: slow, plain, and the oracle the fast backends are tested against.

Semantics (identical in every backend; see docs/algorithm.md):

learn(x, y, s)   with s the source prediction at x, made before learning
    es = (y - s)^2
    if some live agent covers x:
        for each covering agent a (slot order; agents are independent here):
            e2 = (y - f_a(x))^2                      # error measured *before* learning
            if n_a >= n_min and e2 > tau^2 err_a:    # inexactitude -> retract the box off x
                (errors_on_failure: err_a <- EMA(err_a, e2), errsrc_a <- EMA(errsrc_a, es) first)
                retract(a, x)
            else:
                err_a <- EMA(err_a, e2); errsrc_a <- EMA(errsrc_a, es); add (x, y); handle overflow
    else:                                            # incompetence
        among neighbours (box grown by `neighbourhood`), take the one with smallest e2 (lowest slot on ties);
        if it exists and e2 <= tau^2 err: extend its box to x (5 % margin), update errors, add (x, y), overflow
        else create an agent: box x +- radius/2, err = errsrc = es, memory [(x, y)];
             it takes the first free slot, or replaces the most critical agent when the collective is full
    destroy every agent with n >= 3 n_min and err / errsrc > destroy        # uselessness

predict(x, s)
    covering useful agents (n >= n_min, err < errsrc), weighted by 1 / err; else useful neighbours; else s.
"""
from __future__ import annotations

import numpy as np

from .params import Params

EPS = 1e-12


class _Agent:
    __slots__ = ("lo", "hi", "X", "y", "err", "errsrc")

    def __init__(self, lo, hi, err, errsrc):
        self.lo, self.hi, self.err, self.errsrc = lo, hi, err, errsrc
        self.X: list[np.ndarray] = []
        self.y: list[float] = []

    @property
    def n(self) -> int:
        return len(self.y)


class ReferenceAgents:
    """Kernel context agents, NumPy reference. One example at a time."""

    def __init__(self, n_features: int, params: Params | None = None, **kw):
        self.p = params or Params(**kw)
        self.d = n_features
        self.slots: list[_Agent | None] = [None] * self.p.capacity
        self.created = self.destroyed = self.splits = 0

    # ---- local model -------------------------------------------------------------------------------
    def _f(self, a: _Agent, x: np.ndarray) -> float:
        X = np.asarray(a.X); y = np.asarray(a.y); mu = y.mean(); l2 = 2 * self.p.length_scale ** 2
        K = np.exp(-((X[:, None] - X[None]) ** 2).sum(-1) / l2) + self.p.noise * np.eye(len(X))
        alpha = np.linalg.solve(K, y - mu)
        return float(mu + np.exp(-((X - x) ** 2).sum(-1) / l2) @ alpha)

    def _crit(self, a: _Agent) -> float:
        return a.err / max(a.errsrc, EPS)

    def _useful(self, a: _Agent) -> bool:
        return a.n >= self.p.n_min and a.err < a.errsrc

    def _covering(self, x, margin=0.0):
        return [i for i, a in enumerate(self.slots) if a is not None and np.all(a.lo - margin <= x) and np.all(x <= a.hi + margin)]

    # ---- prediction ----------------------------------------------------------------------------------
    def predict_one(self, x, s: float):
        """Return (prediction, status) with status 0 = covering agents, 1 = neighbours, 2 = source."""
        x = np.asarray(x, float)
        for status, margin in ((0, 0.0), (1, self.p.neighbourhood))[:2 if self.p.neighbours_predict else 1]:
            S = [self.slots[i] for i in self._covering(x, margin) if self._useful(self.slots[i])]
            if S:
                w = np.array([1.0 / max(a.err, EPS) for a in S]); w /= w.sum()
                return float(sum(wi * self._f(a, x) for wi, a in zip(w, S))), status
        return float(s), 2

    # ---- learning ------------------------------------------------------------------------------------
    def learn_one(self, x, y: float, s: float):
        p = self.p; x = np.asarray(x, float); es = (y - s) ** 2; eta = p.ema
        cov = self._covering(x)
        if cov:
            for i in cov:
                a = self.slots[i]; e2 = (y - self._f(a, x)) ** 2
                if a.n >= p.n_min and e2 > p.tau ** 2 * a.err:
                    if p.errors_on_failure:                     # the failure counts in its error (no selection bias)
                        a.err = (1 - eta) * a.err + eta * e2; a.errsrc = (1 - eta) * a.errsrc + eta * es
                    self._retract(i, x)
                else:
                    a.err = (1 - eta) * a.err + eta * e2; a.errsrc = (1 - eta) * a.errsrc + eta * es
                    self._add(i, x, y)
        else:
            nb = self._covering(x, p.neighbourhood)
            q = [(y - self._f(self.slots[i], x)) ** 2 for i in nb]
            j = nb[int(np.argmin(q))] if nb else None
            if j is not None and min(q) <= p.tau ** 2 * self.slots[j].err:
                a = self.slots[j]; m = 0.05 * (a.hi - a.lo)
                a.lo = np.minimum(a.lo, x - m); a.hi = np.maximum(a.hi, x + m)
                a.err = (1 - eta) * a.err + eta * min(q); a.errsrc = (1 - eta) * a.errsrc + eta * es
                self._add(j, x, y)
            else:
                self._create(x, y, es)
        for i, a in enumerate(self.slots):
            if a is not None and a.n >= 3 * p.n_min and self._crit(a) > p.destroy:
                self.slots[i] = None; self.destroyed += 1

    def _add(self, i, x, y):
        a = self.slots[i]; a.X.append(x.copy()); a.y.append(float(y))
        if a.n > self.p.memory:
            if self.p.overflow == "split" and self._split(i):
                return
            a.X.pop(0); a.y.pop(0)

    def _split(self, i) -> bool:
        free = [k for k, b in enumerate(self.slots) if b is None]
        if not free:
            return False
        a = self.slots[i]; X = np.asarray(a.X); y = np.asarray(a.y)
        j = int(np.argmax(X.max(0) - X.min(0))); cut = float(np.median(X[:, j])); g = X[:, j] <= cut
        if g.all() or (~g).all():
            return False
        b = _Agent(a.lo.copy(), a.hi.copy(), a.err, a.errsrc); a.hi = a.hi.copy(); a.hi[j] = cut; b.lo[j] = cut
        a.X, a.y = list(X[g]), list(y[g]); b.X, b.y = list(X[~g]), list(y[~g])
        self.slots[free[0]] = b; self.splits += 1
        return True

    def _create(self, x, y, es):
        p = self.p; free = [k for k, b in enumerate(self.slots) if b is None]
        if free:
            k = free[0]
        else:
            c = [self._crit(b) for b in self.slots]; k = int(np.argmax(c)); self.destroyed += 1
        a = _Agent(x - p.radius / 2, x + p.radius / 2, es, es); a.X.append(x.copy()); a.y.append(float(y))
        self.slots[k] = a; self.created += 1

    def _retract(self, i, x):
        a = self.slots[i]; c = np.maximum(a.hi - a.lo, 1e-9); dlo, dhi = (x - a.lo) / c, (a.hi - x) / c
        j = int(np.minimum(dlo, dhi).argmin())
        if dlo[j] <= dhi[j]:
            a.lo = a.lo.copy(); a.lo[j] = x[j] + 1e-6 * c[j]
        else:
            a.hi = a.hi.copy(); a.hi[j] = x[j] - 1e-6 * c[j]
        if a.hi[j] <= a.lo[j]:
            self.slots[i] = None; self.destroyed += 1

    # ---- introspection -------------------------------------------------------------------------------
    @property
    def n_agents(self) -> int:
        return sum(a is not None for a in self.slots)
