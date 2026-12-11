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
POWER_ITERATIONS = 50


class _Agent:
    """lo, hi: box zone. c, P: kernel zone {z : (z - c)^T P (z - c) <= 1} (P symmetric positive definite)."""
    __slots__ = ("lo", "hi", "c", "P", "X", "y", "err", "errsrc", "ls", "since")

    def __init__(self, lo, hi, err, errsrc, c=None, P=None, ls=None):
        self.lo, self.hi, self.err, self.errsrc = lo, hi, err, errsrc
        self.c, self.P = c, P
        self.ls = ls            # length scale per input dimension: the agent's learned sensitivity
        self.since = 0          # examples added since the last adaptation of `ls`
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
        X = np.asarray(a.X) / a.ls; y = np.asarray(a.y); mu = y.mean(); z = x / a.ls
        K = np.exp(-0.5 * ((X[:, None] - X[None]) ** 2).sum(-1)) + self.p.noise * np.eye(len(X))
        alpha = np.linalg.solve(K, y - mu)
        return float(mu + np.exp(-0.5 * ((X - z) ** 2).sum(-1)) @ alpha)

    def _adapt(self, a):
        """Sensitivity learning: gradient ascent on the log marginal likelihood of the agent's memory with respect
        to log length scales, one per dimension: d/dθ_j = ½ tr((α αᵀ - K⁻¹) K ∘ Δ_j² / ℓ_j²). A dimension along
        which the agent's outputs do not vary gets a long length scale (the agent is insensitive to it).
        With `zone_follows`, the zone is rescaled by the same factor along each dimension."""
        p = self.p; X = np.asarray(a.X); y = np.asarray(a.y) - np.mean(a.y); M = len(y)
        D2 = (X[:, None] - X[None]) ** 2                                 # M x M x d
        th = np.log(a.ls); lo, hi = np.log(p.length_scale / p.sensitivity_range), np.log(p.length_scale * p.sensitivity_range)
        old = a.ls.copy()
        for _ in range(p.adapt_steps):
            ls = np.exp(th); Kf = np.exp(-0.5 * (D2 / ls ** 2).sum(-1)); G = np.linalg.inv(Kf + p.noise * np.eye(M))
            al = G @ y; W = np.outer(al, al) - G
            g = 0.5 * np.einsum("ij,ij,ijk->k", W, Kf, D2) / ls ** 2 / M
            th = np.clip(th + p.adapt_rate * g / max(1.0, float(np.abs(g).max())), lo, hi)
        a.ls = np.exp(th)
        if p.zone_follows:
            r = a.ls / old
            if p.zone == "box":
                m = 0.5 * (a.lo + a.hi); h = 0.5 * (a.hi - a.lo) * r; a.lo, a.hi = m - h, m + h
            else:
                a.P = a.P / np.outer(r, r)

    def _crit(self, a: _Agent) -> float:
        return a.err / max(a.errsrc, EPS)

    def _useful(self, a: _Agent) -> bool:
        return a.n >= self.p.n_min and a.err < a.errsrc

    # ---- zones ---------------------------------------------------------------------------------------
    def _q(self, a, x) -> float:
        v = x - a.c
        return float(v @ a.P @ v)

    def _inside(self, a, x, margin=0.0) -> bool:
        if self.p.zone == "box":
            return bool(np.all(a.lo - margin <= x) and np.all(x <= a.hi + margin))
        q = self._q(a, x)
        if q <= 1.0:
            return True
        # distance to the ellipsoid boundary along the ray from its centre, in input units
        return margin > 0 and float(np.linalg.norm(x - a.c)) * (1.0 - 1.0 / np.sqrt(q)) <= margin

    def _weight(self, a, x) -> float:
        """Activation of the zone at x: 1 for a box, exp(-q/2) for a kernel zone (smooth blending)."""
        return 1.0 if self.p.zone == "box" else float(np.exp(-0.5 * self._q(a, x)))

    def _covering(self, x, margin=0.0):
        return [i for i, a in enumerate(self.slots) if a is not None and self._inside(a, x, margin)]

    @staticmethod
    def _reshape(a, u, t1, t2):
        """Kernel zone: make the segment of the line c + t u inside the zone exactly [t1, t2]. Rank-one update of
        P along u: P + beta u u^T to shrink, P - gamma P u u^T P / (1 + gamma u^T P u) to grow (both keep P
        positive definite). Directions conjugate to u are kept."""
        h = 0.5 * (t2 - t1); a.c = a.c + 0.5 * (t1 + t2) * u
        au = float(u @ a.P @ u); target = 1.0 / (h * h)
        if target >= au:
            a.P = a.P + (target - au) * np.outer(u, u)
        else:
            g = (au / target - 1.0) / au; Pu = a.P @ u
            a.P = a.P - g * np.outer(Pu, Pu) / (1.0 + g * au)

    # ---- prediction ----------------------------------------------------------------------------------
    def predict_one(self, x, s: float):
        """Return (prediction, status) with status 0 = covering agents, 1 = neighbours, 2 = source."""
        x = np.asarray(x, float)
        for status, margin in ((0, 0.0), (1, self.p.neighbourhood))[:2 if self.p.neighbours_predict else 1]:
            S = [self.slots[i] for i in self._covering(x, margin) if self._useful(self.slots[i])]
            if S:
                w = np.array([self._weight(a, x) / max(a.err, EPS) for a in S]); w /= w.sum()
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
                a = self.slots[j]
                if p.zone == "box":
                    m = 0.05 * (a.hi - a.lo); a.lo = np.minimum(a.lo, x - m); a.hi = np.maximum(a.hi, x + m)
                else:                                   # grow towards x, 5 % of the zone's extent beyond it
                    v = x - a.c; t = float(np.linalg.norm(v)); u = v / t; r0 = 1.0 / np.sqrt(float(u @ a.P @ u))
                    self._reshape(a, u, -r0, t + 0.1 * r0)
                a.err = (1 - eta) * a.err + eta * min(q); a.errsrc = (1 - eta) * a.errsrc + eta * es
                self._add(j, x, y)
            else:
                self._create(x, y, es)
        for i, a in enumerate(self.slots):
            if a is not None and a.n >= 3 * p.n_min and self._crit(a) > p.destroy:
                self.slots[i] = None; self.destroyed += 1

    def _add(self, i, x, y):
        a = self.slots[i]; a.X.append(x.copy()); a.y.append(float(y)); a.since += 1
        if a.n > self.p.memory and not (self.p.overflow == "split" and self._split(i)):
            a.X.pop(0); a.y.pop(0)
        a = self.slots[i]                               # after a split: the half that stayed in slot i
        if self.p.adapt_every and a.since >= self.p.adapt_every and a.n >= 2 * self.p.n_min:
            a.since = 0; self._adapt(a)

    def _split(self, i) -> bool:
        free = [k for k, b in enumerate(self.slots) if b is None]
        if not free:
            return False
        a = self.slots[i]; X = np.asarray(a.X); y = np.asarray(a.y)
        if self.p.zone == "kernel":
            return self._split_kernel(i, free[0], X, y)
        j = int(np.argmax(X.max(0) - X.min(0))); cut = float(np.median(X[:, j])); g = X[:, j] <= cut
        if g.all() or (~g).all():
            return False
        b = _Agent(a.lo.copy(), a.hi.copy(), a.err, a.errsrc, ls=a.ls.copy()); a.hi = a.hi.copy(); a.hi[j] = cut; b.lo[j] = cut
        a.X, a.y = list(X[g]), list(y[g]); b.X, b.y = list(X[~g]), list(y[~g])
        self.slots[free[0]] = b; self.splits += 1
        return True

    def _split_kernel(self, i, k, X, y) -> bool:
        """Cut at the median along the principal axis of the memory (power iteration, deterministic)."""
        a = self.slots[i]; Z = X - X.mean(0); C = Z.T @ Z
        u = np.zeros(self.d); u[int(np.argmax(np.diag(C)))] = 1.0
        for _ in range(POWER_ITERATIONS):
            w = C @ u; nw = float(np.linalg.norm(w))
            if nw <= EPS:
                break
            u = w / nw
        if u[int(np.argmax(np.abs(u)))] < 0:
            u = -u
        t = (X - a.c) @ u; cut = float(np.median(t)); r0 = 1.0 / np.sqrt(float(u @ a.P @ u)); g = t <= cut
        if g.all() or (~g).all() or not (-r0 < cut < r0):
            return False
        b = _Agent(None, None, a.err, a.errsrc, a.c.copy(), a.P.copy(), a.ls.copy())
        self._reshape(a, u, -r0, cut); self._reshape(b, u, cut, r0)
        a.X, a.y = list(X[g]), list(y[g]); b.X, b.y = list(X[~g]), list(y[~g])
        self.slots[k] = b; self.splits += 1
        return True

    def _create(self, x, y, es):
        p = self.p; free = [k for k, b in enumerate(self.slots) if b is None]
        if free:
            k = free[0]
        else:
            c = [self._crit(b) for b in self.slots]; k = int(np.argmax(c)); self.destroyed += 1
        if p.zone == "box":
            a = _Agent(x - p.radius / 2, x + p.radius / 2, es, es)
        else:                                           # ball of radius radius/2
            a = _Agent(None, None, es, es, x.copy(), np.eye(self.d) * (2.0 / p.radius) ** 2)
        a.ls = np.full(self.d, float(p.length_scale))
        a.X.append(x.copy()); a.y.append(float(y))
        self.slots[k] = a; self.created += 1

    def _retract(self, i, x):
        if self.p.zone == "kernel":
            a = self.slots[i]; v = x - a.c; t = float(np.linalg.norm(v))
            if t <= EPS:
                u = np.zeros(self.d); u[0] = 1.0; t = 0.0
            else:
                u = v / t
            r0 = 1.0 / np.sqrt(float(u @ a.P @ u))
            if t + r0 <= 1e-9:
                self.slots[i] = None; self.destroyed += 1
                return
            # keep the part of the segment [-r0, r0] on the far side of x: [-r0, t), x ends just outside
            self._reshape(a, u, -r0, t - 1e-6 * (t + r0))
            return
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
