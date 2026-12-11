"""Shared helpers for the examples (fastest available backend, rolling error, figure style)."""
import numpy as np

import ctxlearn as cl


def backend() -> str:
    b = cl.backends()
    return "rust" if "rust" in b else ("jax" if "jax" in b else "numpy")


def rolling_rmse(err2, w=300):
    c = np.cumsum(np.r_[0.0, err2]); out = np.full(len(err2), np.nan)
    out[w - 1:] = np.sqrt((c[w:] - c[:-w]) / w)
    return out


COLORS = {"agents": "#1b6ca8", "agents + window kernel": "#7a3e9d", "window kernel": "#d1495b", "linear": "#8a8a8a"}
