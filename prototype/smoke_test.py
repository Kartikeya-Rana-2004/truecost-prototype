"""End-to-end check without Ollama: forecast, replay and stop-at-budget on a recorded campaign task.

    python smoke_test.py           (from the prototype folder)

Uses a temporary copy of artifacts/, so it never writes to your run database. Exit code 0 = all checks passed.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PRIVATE = ("runs.sqlite", "loop_ledger", "local_correction")


def events(resp):
    out = []
    for line in resp.get_data(as_text=True).splitlines():
        line = line.strip()
        if line.startswith("data:"):
            line = line[5:].strip()
        if line.startswith("{"):
            out.append(json.loads(line))
    return out


def main():
    from truecost.app import create_app
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {got}" + ("" if ok else f" (expected {want})"))
        if not ok:
            fails.append(name)

    # mkdtemp + ignore_errors: on Windows the run database can still be open when cleanup runs
    tmp = tempfile.mkdtemp(prefix="truecost-smoke-")
    try:
        art = os.path.join(tmp, "artifacts")
        shutil.copytree(os.path.join(HERE, "artifacts"), art, ignore=lambda d, names: [n for n in names if n.startswith(PRIVATE)])
        cl = create_app(art, "http://127.0.0.1:9").test_client()  # port 9: no Ollama needed
        p = cl.post("/api/predict", json=dict(task_id="dolly:8155", model="qwen2.5-coder:7b")).get_json()
        print(f"Model {p.get('model_version')}")
        check("forecast dolly:8155 7B (point)", p["point"], 189)
        check("forecast dolly:8155 7B (budget)", p["budget"], 439)
        run = dict(task_id="dolly:8155", model="qwen2.5-coder:7b", mode="replay")
        rep = [e for e in events(cl.post("/api/run", json=run)) if e.get("type") == "report"][0]
        check("replay total tokens", rep["total_tokens"], 22512)
        check("replay termination", rep["termination"], "request_limit")
        rep = [e for e in events(cl.post("/api/run", json=run, headers={"X-TrueCost-Stop-At-Budget": "1"}))
               if e.get("type") == "report"][0]
        check("stop-at-budget total tokens", rep["total_tokens"], 1142)
        check("stop-at-budget termination", rep["termination"], "stopped_at_budget")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nALL PASSED" if not fails else f"\nFAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
