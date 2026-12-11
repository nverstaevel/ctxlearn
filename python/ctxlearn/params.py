"""Hyper-parameters shared by every backend (NumPy reference, Rust, JAX)."""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Params:
    """Hyper-parameters of a collective of kernel context agents.

    Geometry
        radius        side of the box of a newly created agent (input units).
        neighbourhood margin around boxes used to find neighbours when no agent covers a point.
    Non-cooperative situations
        tau           an agent is *wrong* on (x, y) when (y - f(x))^2 > tau^2 * err (after `n_min` examples).
        n_min         examples an agent needs before it can be wrong, useful, or destroyed.
        destroy       an agent with criticality err / err_source above this (after 3 * n_min) is destroyed.
        ema           rate of the exponential moving averages of the squared errors.
        errors_on_failure  an agent that is wrong on an example (and retracts) still counts that error in its
                      moving averages. False reproduces the original rule, where only accepted examples count:
                      the criticality is then biased by selection and an agent can stay "useful" while failing.
        neighbours_predict  when no useful agent covers x, useful neighbours (box grown by `neighbourhood`) answer
                      before the source. Their usefulness was measured inside their box, not where they extrapolate:
                      set False when the source is good (complementing a strong model).
        capacity      maximum number of agents; a new agent replaces the most critical one when full.
    Local model (posterior mean of a Gaussian process on the agent's memory)
        memory        maximum number of examples an agent keeps.
        length_scale  length scale of the Gaussian kernel.
        noise         noise variance added to the kernel diagonal.
        overflow      'forget': a full agent drops its oldest example (dynamic environments);
                      'split' : a full agent splits at the median of its widest dimension (NumPy, Rust only).
        refresh       exact recomputation of the inverse every `refresh` incremental updates (rounding control).
    JAX only
        max_active    at most this many agents (covering or neighbouring x) are evaluated per step; beyond it the
                      extra ones are ignored for that step and counted in `truncated`. Other backends: no limit.
    """
    radius: float = 1.0
    neighbourhood: float = 0.25
    tau: float = 3.0
    n_min: int = 10
    destroy: float = 100.0
    ema: float = 0.05
    capacity: int = 256
    memory: int = 300
    length_scale: float = 1.0
    noise: float = 0.01
    overflow: str = "forget"
    refresh: int = 1000
    max_active: int = 16
    errors_on_failure: bool = True
    neighbours_predict: bool = True

    def __post_init__(self):
        if self.overflow not in ("forget", "split"):
            raise ValueError("overflow must be 'forget' or 'split'")
        if self.memory < 2 or self.capacity < 1 or self.n_min < 1:
            raise ValueError("memory >= 2, capacity >= 1 and n_min >= 1 are required")
        if self.length_scale <= 0 or self.noise <= 0 or self.radius <= 0 or self.tau <= 0:
            raise ValueError("radius, tau, length_scale and noise must be positive")

    def asdict(self) -> dict:
        return asdict(self)
