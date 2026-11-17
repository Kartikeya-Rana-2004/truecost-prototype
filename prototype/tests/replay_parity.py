"""Replay recorded campaign responses through the ported controller and compare with the originals.

For each run: every outgoing request must equal the recorded request.json, and termination,
request count and total tokens must equal report.json.
Usage: python -m tests.replay_parity <raw_root> <tasks.json> [limit]
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from truecost.controller import run_attempt  # noqa: E402
from truecost.tasks import normalize  # noqa: E402
from truecost.transport import ReplayTransport  # noqa: E402


def main(raw_root, tasks_path, limit=None):
    tasks = {t["task_id"]: normalize(t) for t in json.load(open(tasks_path))}
    reports = sorted(glob.glob(os.path.join(raw_root, "**", "runs", "*", "report.json"), recursive=True))
    if limit: reports = reports[:int(limit)]
    stats = collections.Counter(); fails = []
    for rp in reports:
        d = os.path.dirname(rp); rec = json.load(open(rp)); task = tasks[rec["task_id"]]
        tr = ReplayTransport(d)
        try:
            out = list(run_attempt(task, rec["model"], tr, controller="v1", seed=rec["seed"]))[-1]
            ok = (tr.mismatch is None and out["termination"] == rec["termination"] and out["requests"] == rec["requests"]
                  and out["total_tokens"] == rec["total_tokens"])
            q_ok = out.get("quality_check_passed") == rec.get("quality_check_passed")
        except Exception as e:  # noqa: BLE001
            ok, q_ok, out = False, False, {"error": repr(e)}
        stats["runs"] += 1; stats["match"] += ok; stats["quality_match"] += q_ok
        stats[("family_mismatch", rec["family"])] += (not ok)
        if not ok and len(fails) < 10:
            fails.append(dict(run=os.path.basename(d), task=rec["task_id"], family=rec["family"], first_request_mismatch=tr.mismatch,
                              got={k: out.get(k) for k in ("termination", "requests", "total_tokens", "error")},
                              want={k: rec.get(k) for k in ("termination", "requests", "total_tokens")}))
    print(json.dumps({str(k): v for k, v in stats.items() if not (isinstance(k, tuple) and v == 0)}, indent=1))
    for f in fails: print(f)
    return stats


if __name__ == "__main__":
    main(*sys.argv[1:])
