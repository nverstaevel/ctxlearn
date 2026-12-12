"""Source models: global models that the agents complement.

A source only needs `predict_one(x) -> float` and `learn_one(x, y)`. The agents never change the source, so its
prequential predictions can be computed once for a whole stream (`source_predictions`) and handed to any backend.
A frozen external model (a physical model, a network trained elsewhere) is a source whose `learn_one` does nothing:
wrap any callable with `Frozen`.
"""
from __future__ import annotations

import numpy as np


class ConstantMean:
    """Running mean of the targets (the weakest sensible source)."""

    def __init__(self):
        self.n, self.m = 0, 0.0

    def predict_one(self, x) -> float:
        return self.m

    def learn_one(self, x, y):
        self.n += 1; self.m += (y - self.m) / self.n


class RecursiveLinear:
    """Recursive least squares with forgetting factor `lam` (1.0 = no forgetting)."""

    def __init__(self, n_features: int, lam: float = 0.999, prior: float = 100.0):
        self.w = np.zeros(n_features + 1); self.P = np.eye(n_features + 1) * prior; self.lam = lam

    def predict_one(self, x) -> float:
        return float(np.r_[x, 1.0] @ self.w)

    def learn_one(self, x, y):
        a = np.r_[x, 1.0]; Pa = self.P @ a; k = Pa / (self.lam + a @ Pa)
        self.w += k * (y - a @ self.w); self.P = (self.P - np.outer(k, Pa)) / self.lam
        self.P = 0.5 * (self.P + self.P.T)   # without this, round-off makes P indefinite and the forgetting
                                             # (lam < 1) amplifies it: the source diverges after ~1e4 steps


class WindowKernel:
    """Kernel ridge regression (Nyström, `centres` centres) refitted every `every` examples on the last `window`."""

    def __init__(self, window: int = 2000, every: int = 500, length_scale: float = 1.0, ridge: float = 1e-5,
                 centres: int = 500, seed: int = 0):
        self.W, self.every, self.ls, self.ridge, self.m = window, every, length_scale, ridge, centres
        self.X: list = []; self.y: list = []; self.t = 0; self.C = None; self.rng = np.random.default_rng(seed)

    def _k(self, A, B):
        return np.exp(-((A[:, None] - B[None]) ** 2).sum(-1) / (2 * self.ls ** 2))

    def predict_one(self, x) -> float:
        if self.C is None:
            return float(np.mean(self.y)) if self.y else 0.0
        return float(self._k(np.asarray(x)[None], self.C)[0] @ self.alpha + self.mu)

    def learn_one(self, x, y):
        self.X.append(np.asarray(x, float)); self.y.append(float(y)); self.t += 1
        if len(self.X) > self.W:
            self.X.pop(0); self.y.pop(0)
        if self.t % self.every == 0:
            Z = np.asarray(self.X); t = np.asarray(self.y); self.mu = t.mean()
            C = Z[self.rng.choice(len(Z), min(self.m, len(Z)), replace=False)]; Kc = self._k(Z, C)
            A = Kc.T @ Kc + self.ridge * len(Z) * self._k(C, C) + 1e-8 * np.eye(len(C))
            self.alpha = np.linalg.solve(A, Kc.T @ (t - self.mu)); self.C = C


class Frozen:
    """Any callable x -> y used as a fixed source."""

    def __init__(self, f):
        self.f = f

    def predict_one(self, x) -> float:
        return float(self.f(x))

    def learn_one(self, x, y):
        pass


def source_predictions(source, X, Y) -> np.ndarray:
    """Prequential predictions of a source on a stream: S[t] is predicted before (X[t], Y[t]) is learnt."""
    S = np.empty(len(X))
    for t in range(len(X)):
        S[t] = source.predict_one(X[t]); source.learn_one(X[t], Y[t])
    return S
