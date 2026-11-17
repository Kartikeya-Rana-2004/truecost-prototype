"""Build the demo task library from the held-out calibration partition.

Each entry has the task, the campaign's measured totals per model, and the recorded model responses for seed 440
(so the app can replay a run without a GPU). Usage:
  python -m truecost.build_library --runs audited_visible_runs.csv --tasks tasks.json --raw <raw evidence root> --out artifacts/library.json
"""
import argparse
import glob
import json
import os

import pandas as pd

from .tasks import normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--tasks", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="artifacts/library.json")
    a = ap.parse_args()
    V = pd.read_csv(a.runs); V = V[V.partition == "calibration"]
    tasks = {t["task_id"]: t for t in json.load(open(a.tasks))}
    dirs = {os.path.basename(os.path.dirname(p)): os.path.dirname(p)
            for p in glob.glob(os.path.join(a.raw, "**", "runs", "*", "report.json"), recursive=True)}
    lib = []
    for tid, g in V.groupby("task_id"):
        t = normalize(tasks[tid]); keep = {k: t[k] for k in ("task_id", "family", "source_id", "instruction", "context", "tests",
                                                                "public_tests", "reference", "size_band", "admissions")}
        keep["campaign"] = {}; keep["replay"] = {}
        for r in g.itertuples():
            keep["campaign"].setdefault(r.model, dict(total_tokens=int(r.total_tokens), requests=int(r.requests), termination=r.termination))
            if r.seed == 440 and r.run_id in dirs:
                d = dirs[r.run_id]; resp = []
                for k in range(1, int(r.requests) + 1):
                    raw = json.load(open(os.path.join(d, f"request-{k:02d}", "raw.json")))
                    resp.append(dict(message=dict(role="assistant", content=raw["message"]["content"]),
                                     prompt_eval_count=raw["prompt_eval_count"], eval_count=raw["eval_count"]))
                keep["replay"][r.model] = resp
        lib.append(keep)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(lib, open(a.out, "w"))
    print(f"library: {len(lib)} held-out tasks -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
