"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Add capacity for sustained queue growth and retire it after the queue drains."""
    current = max(MIN_WORKERS, obs.ready + obs.starting)
    previous = mem.get("previous_waiting", 0)
    mem["previous_waiting"] = obs.waiting

    if obs.waiting > 0:
        mem.pop("idle_since", None)
        growth_per_second = (obs.waiting - previous) / DECIDE_EVERY
        # A queue that is already shrinking may clear before another worker becomes ready.
        remaining = max(0.0, obs.waiting + min(0.0, growth_per_second) * obs.cold_s)
        drain_seconds = max(DECIDE_EVERY, obs.cold_s / 2)
        extra_rate = max(0.0, growth_per_second) + remaining / drain_seconds
        desired = obs.ready + math.ceil(extra_rate / obs.capacity)
        # The controller starts only the difference from current, which includes pending workers.
        return min(MAX_WORKERS, max(current, desired))

    idle_since = mem.setdefault("idle_since", obs.t)
    hold_seconds = max(2 * DECIDE_EVERY, min(obs.cold_s, 3 * DECIDE_EVERY))
    if obs.t - idle_since < hold_seconds:
        return current
    return max(MIN_WORKERS, current - max(1, current // 2))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
