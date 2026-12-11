"""RDP privacy accounting for the sampled Gaussian mechanism.

The accountant is deliberately small: it exposes the per-order RDP of one
Poisson-sampled Gaussian release and the standard conversion to (epsilon,
delta).  Composition is expressed as a number of releases.

The accountant also owns the ledger: the epsilon it reports is the maximum of

* what the current (q, sigma, delta, orders) configuration charges for the
  number of steps attempted so far,
* any per-step RDP that was explicitly recorded (e.g. replayed from a legacy
  checkpoint with short last batches), and
* a monotone floor carried across a restore.

The floor is what makes a restore safe: a checkpoint can never cause the
reported epsilon to drop below what was already spent, even if the restored
configuration would compute a smaller number.
"""
import math
from functools import lru_cache
from typing import Iterable, Optional, Sequence

import numpy as np

DEFAULT_ORDERS = tuple(range(2, 65))


def log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)


def logsumexp(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return -math.inf
    m = max(vals)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(v - m) for v in vals))


def rdp_single(q: float, sigma: float, alpha: int) -> float:
    """RDP at integer order alpha for one Poisson-sampled Gaussian release."""
    if sigma <= 0:
        return math.inf
    if alpha <= 1:
        raise ValueError("alpha must be >= 2")
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float(alpha) / (2.0 * sigma * sigma)
    terms = []
    for k in range(alpha + 1):
        terms.append(
            log_comb(alpha, k)
            + k * math.log(q)
            + (alpha - k) * math.log1p(-q)
            + (k * k - k) / (2.0 * sigma * sigma)
        )
    return logsumexp(terms) / (alpha - 1.0)


@lru_cache(maxsize=128)
def _rdp_tuple(q: float, sigma: float, orders: tuple) -> tuple:
    return tuple(rdp_single(q, sigma, int(a)) for a in orders)


def rdp_vector(q: float, sigma: float, orders: Sequence[int] = DEFAULT_ORDERS) -> np.ndarray:
    # The per-order RDP for one release is pure, so it is cached as a tuple and
    # copied into a fresh array on every call (never hand out shared storage).
    return np.asarray(_rdp_tuple(float(q), float(sigma), tuple(int(a) for a in orders)),
                       dtype=np.float64)


def epsilon_from_rdp(rdp: np.ndarray, delta: float, orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0,1)")
    alphas = np.asarray(orders, dtype=np.float64)
    vals = rdp + math.log(1.0 / delta) / (alphas - 1.0)
    return float(np.min(vals))


def epsilon_fixed(q: float, sigma: float, steps: int, delta: float,
                  orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if steps == 0:
        return 0.0
    return epsilon_from_rdp(rdp_vector(q, sigma, orders) * float(steps), delta, orders)


class Accountant:
    """Baseline accountant: one default q, a count of attempted charges.

    ``q_counts`` records how many charges happened at each distinct inclusion
    rate.  That is enough to recompute the exact composition even when the
    sampler produced short batches at a different q.  ``floor`` is a monotone
    lower bound on the reported epsilon, carried across restores.
    """

    def __init__(self, delta=1e-5, sigma=0.1, q_default=0.1,
                 orders: Sequence[int] = DEFAULT_ORDERS):
        self.delta = float(delta)
        self.sigma = float(sigma)
        self.q_default = float(q_default)
        self.orders = tuple(int(a) for a in orders)
        self.attempted = 0
        self.last_q = float(q_default)
        self.q_counts = {}
        self.floor = 0.0
        # Off by default so the baseline convention (every charge is accounted
        # at ``q_default``) is preserved.  Migration turns it on, because a
        # legacy run must never be under-reported when it sampled a short batch.
        self.replay_counts = False

    # -- charging --------------------------------------------------------
    def charge(self, q: float) -> None:
        self.attempted += 1
        self.last_q = float(q)
        key = float(q)
        self.q_counts[key] = self.q_counts.get(key, 0) + 1

    def _replayed_epsilon(self) -> float:
        if not self.replay_counts or not self.q_counts:
            return 0.0
        total = np.zeros(len(self.orders), dtype=np.float64)
        for q, count in sorted(self.q_counts.items()):
            total += rdp_vector(q, self.sigma, self.orders) * float(count)
        return epsilon_from_rdp(total, self.delta, self.orders)

    def epsilon(self) -> float:
        nominal = epsilon_fixed(self.q_default, self.sigma, self.attempted, self.delta, self.orders)
        replayed = self._replayed_epsilon()
        return max(float(nominal), float(replayed), float(self.floor))

    def set_floor(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("epsilon floor must be finite and non-negative")
        self.floor = max(self.floor, value)

    # -- reports ---------------------------------------------------------
    def report(self) -> dict:
        return {
            "attempted_steps": self.attempted,
            "q_default": self.q_default,
            "sigma": self.sigma,
            "delta": self.delta,
            "epsilon": self.epsilon(),
            "epsilon_nominal": epsilon_fixed(
                self.q_default, self.sigma, self.attempted, self.delta, self.orders),
            "epsilon_replayed": self._replayed_epsilon(),
            "epsilon_floor": self.floor,
            "orders": list(self.orders),
            "q_counts": [[q, c] for q, c in sorted(self.q_counts.items())],
        }

    def snapshot(self) -> dict:
        return {
            "attempted": self.attempted,
            "q_default": self.q_default,
            "sigma": self.sigma,
            "delta": self.delta,
            "orders": list(self.orders),
            "q_counts": [[q, c] for q, c in sorted(self.q_counts.items())],
            "replay_counts": self.replay_counts,
            "floor": self.floor,
            "last_q": self.last_q,
            "spent_epsilon": self.epsilon(),
        }

    def restore(self, state: dict) -> None:
        """Restore a snapshot without ever lowering the reported epsilon.

        A restored ``spent_epsilon`` becomes the floor, so a checkpoint recorded
        under a stricter configuration cannot be silently under-reported after
        a restore.
        """
        self.attempted = int(state.get("attempted", 0))
        self.q_default = float(state.get("q_default", self.q_default))
        self.sigma = float(state.get("sigma", self.sigma))
        self.delta = float(state.get("delta", self.delta))
        orders = state.get("orders")
        if orders:
            self.orders = tuple(int(a) for a in orders)
        counts = state.get("q_counts") or []
        self.q_counts = {}
        for entry in counts:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("q_counts entries must be [q, count] pairs")
            q, count = float(entry[0]), int(entry[1])
            self.q_counts[q] = self.q_counts.get(q, 0) + count
        if self.q_counts:
            counted = sum(self.q_counts.values())
            if counted != self.attempted:
                raise ValueError(
                    "q_counts sum %d conflicts with attempted %d" % (counted, self.attempted)
                )
        self.replay_counts = bool(state.get("replay_counts", False))
        floor = max(float(state.get("floor", 0.0)), float(state.get("spent_epsilon", 0.0)))
        self.set_floor(floor)
        self.last_q = float(state.get("last_q", self.q_default))

    def ledger(self) -> dict:
        """A compact, auditable view of everything the accountant knows."""
        rep = self.report()
        return {
            "steps": rep["attempted_steps"],
            "q": rep["q_default"],
            "sigma": rep["sigma"],
            "delta": rep["delta"],
            "epsilon": rep["epsilon"],
            "epsilon_recomputed": rep["epsilon_nominal"],
            "epsilon_replayed": rep["epsilon_replayed"],
            "epsilon_floor": rep["epsilon_floor"],
            "orders": rep["orders"],
            "q_counts": rep["q_counts"],
        }
