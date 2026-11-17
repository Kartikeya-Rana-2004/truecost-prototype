"""Repaired (fixed) vs V1 controller on the 450 calibration tasks, re-run on ROAR P100 GPUs (paper: Table VIII and the
repaired-controller section).

    python compare.py        (run from this folder; needs only the Python standard library)

Reads the collector output files in this folder (one JSON line per attempt) and the audited campaign export for the
hardware-drift check. A request-cap run has termination "request_limit".
"""
import collections
import csv
import glob
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
EXPORT = os.path.join(HERE, "..", "evidence", "TrueCost_12000_Continuation_220", "exports", "20261020T021459Z", "audited_visible_runs.csv")


def load(controller, model):
    rows = {}
    for f in glob.glob(os.path.join(HERE, f"manifest_cal*_{controller}_qwen2-5-coder-{model}*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("ok"):
                rows[r["task_id"]] = r
    return rows


def cap(r):
    return r["termination"] == "request_limit"


def table(model):
    F, V = load("fixed", model), load("v1", model)
    both = sorted(set(F) & set(V))
    print(f"\n== {model}: finished fixed {len(F)}, V1 {len(V)}, paired {len(both)}")
    fam = collections.defaultdict(list)
    for t in both:
        fam[V[t]["family"]].append(t)
    print(f"{'family':15s} {'n':>4s} {'mean V1':>8s} {'mean fixed':>10s} {'caps V1':>8s} {'caps fixed':>10s}")
    for f, ts in sorted(fam.items()):
        print(f"{f:15s} {len(ts):4d} {sum(V[t]['total_tokens'] for t in ts) / len(ts):8.0f} "
              f"{sum(F[t]['total_tokens'] for t in ts) / len(ts):10.0f} {sum(cap(V[t]) for t in ts):8d} {sum(cap(F[t]) for t in ts):10d}")
    tv, tf = sum(V[t]["total_tokens"] for t in both), sum(F[t]["total_tokens"] for t in both)
    print(f"total tokens V1 {tv:,} fixed {tf:,} ({(tf - tv) / tv:+.1%}); caps V1 {sum(cap(V[t]) for t in both)} fixed {sum(cap(F[t]) for t in both)}")
    d = [F[t]["total_tokens"] - V[t]["total_tokens"] for t in both]
    rng = random.Random(0)
    boot = sorted(sum(rng.choice(d) for _ in d) for _ in range(2000))
    print(f"summed difference {sum(d):,}, task-bootstrap 95% CI [{boot[50]:,}, {boot[1949]:,}]")
    chk = [t for t in both if V[t]["quality_check_passed"] is not None and F[t]["quality_check_passed"] is not None]
    q = collections.defaultdict(lambda: [0, 0, 0])
    for t in chk:
        a = q[V[t]["family"]]; a[0] += 1; a[1] += bool(V[t]["quality_check_passed"]); a[2] += bool(F[t]["quality_check_passed"])
    print(f"answer checks passed on {len(chk)} checked tasks: V1 {sum(a[1] for a in q.values())}, fixed {sum(a[2] for a in q.values())}",
          {f: dict(n=a[0], v1=a[1], fixed=a[2]) for f, a in sorted(q.items())})
    return V


def drift(V7):
    camp = {}
    for r in csv.DictReader(open(EXPORT)):
        if r["model"].endswith("7b") and str(r["seed"]) == "440":
            camp[r["task_id"]] = int(float(r["total_tokens"]))
    both = [t for t in V7 if t in camp]
    same = sum(V7[t]["total_tokens"] == camp[t] for t in both)
    print(f"\n== hardware drift, 7B V1 on P100 vs campaign: {same}/{len(both)} identical totals; "
          f"sum {sum(V7[t]['total_tokens'] for t in both):,} vs {sum(camp[t] for t in both):,}")


if __name__ == "__main__":
    V7 = table("7b")
    table("14b")
    drift(V7)
