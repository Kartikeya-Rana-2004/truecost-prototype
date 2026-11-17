"""Forecast-aware admission on a fixed GPU pool: a discrete-event simulation on replayed campaign runs.

Each job is one recorded attempt (model, measured GPU wall-seconds on ROAR, actual and pre-run forecast tokens) with a
priority tag. Jobs arrive as a Poisson process at a target load; a pool of identical GPUs serves one attempt per GPU at
a time, without preemption (single-stream, as the campaign ran). Policies differ only in which waiting job a free GPU
takes next:

  fifo        arrival order (what a plain gateway does)
  priority    critical first, arrival order within a class (priority tags, no forecast)
  forecast    critical first, then the job with the smallest forecast GPU time (tags + TrueCost forecast)
  forecast_aged  as `forecast`, but a batch job that has waited longer than `age_limit` seconds goes next (after
                 critical jobs), oldest first; prevents long jobs from starving
  oracle      as `forecast` but with the true GPU time (upper bound; not achievable)

All four are work-conserving, so long-run utilisation is the same at a given load. The forecast changes who waits, and
therefore the highest load at which critical requests still meet a waiting-time target.
"""
import heapq
from collections import deque
import json
import math
import os

import numpy as np

POLICIES = ("fifo", "priority", "forecast", "forecast_aged", "oracle")


def load_pool(path):
    """Jobs: list of {model, family, seconds, actual, forecast, forecast_seconds}."""
    with open(path) as f:
        return json.load(f)


def _key(policy, job, seq):
    crit = 0 if job["critical"] else 1
    if policy == "fifo":
        return (seq,)
    if policy == "priority":
        return (crit, seq)
    if policy in ("forecast", "forecast_aged"):
        return (crit, job["forecast_seconds"], seq)
    if policy == "oracle":
        return (crit, job["seconds"], seq)
    raise ValueError(f"Unknown policy {policy}")


def simulate(pool, policy, gpus=4, load=0.85, critical_share=0.2, n_jobs=4000, seed=440, age_limit=60.0):
    """Per-job waits for one policy. The same seed gives identical arrivals and jobs across policies."""
    if not 0 < load < 1:
        raise ValueError("load must be between 0 and 1")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pool), n_jobs)
    crit = rng.random(n_jobs) < critical_share
    service = np.array([pool[i]["seconds"] for i in idx])
    rate = load * gpus / service.mean()  # arrivals per second for the target utilisation
    arrivals = np.cumsum(rng.exponential(1 / rate, n_jobs))
    jobs = [dict(pool[i], critical=bool(c), arrival=float(a)) for i, c, a in zip(idx, crit, arrivals)]
    free_at = [0.0] * gpus  # min-heap: time each GPU becomes free
    waiting, waits, busy, nxt = [], np.zeros(n_jobs), 0.0, 0
    batch_fifo, done, n_wait = deque(), np.zeros(n_jobs, bool), 0  # arrival-ordered batch queue for aging (lazy deletion)
    while nxt < n_jobs or n_wait:
        t = heapq.heappop(free_at)
        if not n_wait and jobs[nxt]["arrival"] > t:  # idle GPU: jump to the next arrival
            t = jobs[nxt]["arrival"]
        while nxt < n_jobs and jobs[nxt]["arrival"] <= t:
            heapq.heappush(waiting, (_key(policy, jobs[nxt], nxt), nxt)); n_wait += 1
            if not jobs[nxt]["critical"]:
                batch_fifo.append(nxt)
            nxt += 1
        while done[waiting[0][1]]:  # drop entries already served through the aging queue
            heapq.heappop(waiting)
        j = None
        if policy == "forecast_aged" and not jobs[waiting[0][1]]["critical"]:
            while batch_fifo and done[batch_fifo[0]]:
                batch_fifo.popleft()
            if batch_fifo and t - jobs[batch_fifo[0]]["arrival"] > age_limit:
                j = batch_fifo.popleft()
        if j is None:
            j = heapq.heappop(waiting)[1]
        done[j] = True; n_wait -= 1
        waits[j] = t - jobs[j]["arrival"]
        busy += jobs[j]["seconds"]
        heapq.heappush(free_at, t + jobs[j]["seconds"])
    return dict(waits=waits, critical=crit, utilisation=busy / (gpus * max(free_at)))


def summarise(res, warmup=0.1):
    """Wait statistics in seconds, dropping the first `warmup` share of jobs (empty-system start)."""
    k = int(len(res["waits"]) * warmup)
    w, c = res["waits"][k:], res["critical"][k:]
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else math.nan
    return dict(critical_p95=q(w[c], 95), critical_mean=float(w[c].mean()), batch_p95=q(w[~c], 95), batch_p99=q(w[~c], 99),
                batch_mean=float(w[~c].mean()), all_mean=float(w.mean()), utilisation=float(res["utilisation"]))


def compare(pool, gpus=4, load=0.85, critical_share=0.2, n_jobs=4000, seeds=(440, 441, 442, 443, 444)):
    """Mean summary over seeds for every policy."""
    out = {}
    for p in POLICIES:
        rows = [summarise(simulate(pool, p, gpus, load, critical_share, n_jobs, s)) for s in seeds]
        out[p] = {k: round(float(np.mean([r[k] for r in rows])), 3 if k == "utilisation" else 1) for k in rows[0]}
    return out


def max_load(pool, policy, target, metric="critical_p95", gpus=4, critical_share=0.2, n_jobs=4000, seeds=(440, 441, 442),
             grid=tuple(round(x, 2) for x in np.arange(0.50, 0.981, 0.02))):
    """Highest load on the grid at which `metric` (mean over seeds, seconds) stays at most `target`."""
    best = None
    for load in grid:
        val = np.mean([summarise(simulate(pool, policy, gpus, float(load), critical_share, n_jobs, s))[metric] for s in seeds])
        if val > target:
            break
        best = float(load)
    return best


def default_pool_path(artifacts):
    return os.path.join(artifacts, "schedule_pool.json")
