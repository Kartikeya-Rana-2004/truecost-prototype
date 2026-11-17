"""Batch collection on ROAR: run campaign tasks through this prototype's controller and write one JSON line per attempt.

  python -m truecost.collect manifest --runs RUNS.csv --tasks tasks.json --partitions calibration --out roar/manifest_calibration.jsonl [--limit N]
  python -m truecost.collect run --manifest roar/manifest_calibration.jsonl --model qwen2.5-coder:7b --controller fixed \
      --ollama http://127.0.0.1:11445 --out runs_fixed.jsonl [--shard 0 --of 4] [--seed 440]

The `run` step is resumable: attempts already present in --out (same task, model, controller and seed) are skipped,
so a job that times out can simply be submitted again. Every line records the controller's system-prompt hash, so the
data is tied to the exact controller that produced it.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time

from .controller import CONTROLLERS, SubprocessCodeRunner, run_attempt
from .tasks import normalize
from .transport import OllamaTransport

KEEP = ("task_id", "family", "source_id", "instruction", "context", "tests", "public_tests", "reference", "admissions", "size_band")


def controller_sha(controller):
    return hashlib.sha256(CONTROLLERS[controller].encode()).hexdigest()[:16]


def build_manifest(runs_csv, tasks_json, partitions, out, limit=None):
    import csv
    meta = {}
    with open(runs_csv) as f:
        for r in csv.DictReader(f):
            meta.setdefault(r["task_id"], (r["partition"], r["group_id"]))
    n = 0
    with open(out, "w") as f:
        for t in json.load(open(tasks_json)):
            part, gid = meta.get(t["task_id"], (None, None))
            if part not in partitions:
                continue
            t = normalize(t)
            f.write(json.dumps(dict(task={k: t.get(k) for k in KEEP}, partition=part, group_id=gid)) + "\n")
            n += 1
            if limit and n >= limit:
                break
    return n


def done_keys(out):
    keys = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by a killed job is ignored and that attempt reruns
            if r.get("ok"):
                keys.add((r["task_id"], r["model"], r["controller"], r["seed"]))
    return keys


def run(manifest, model, controller, ollama, out, seed=440, shard=0, of=1, transport=None, code_runner=None, log=print, timeout=480):
    items = [json.loads(l) for l in open(manifest) if l.strip()]
    items = [x for i, x in enumerate(items) if i % of == shard]
    done = done_keys(out)
    transport = transport or OllamaTransport(ollama, timeout=timeout)
    code_runner = code_runner or SubprocessCodeRunner()
    sha = controller_sha(controller); failures_in_row = 0; written = 0
    for i, item in enumerate(items):
        t = normalize(item["task"])
        key = (t["task_id"], model, controller, seed)
        if key in done:
            continue
        base = dict(task_id=t["task_id"], model=model, controller=controller, controller_sha=sha, seed=seed, family=t["family"],
                    source_id=t["source_id"], partition=item["partition"], group_id=item["group_id"],
                    started=datetime.datetime.now(datetime.timezone.utc).isoformat())
        try:
            rep = list(run_attempt(t, model, transport, controller=controller, seed=seed, code_runner=code_runner))[-1]
            led = [dict(input_tokens=r["input_tokens"], output_tokens=r["output_tokens"]) for r in rep["ledger"]]
            line = dict(base, ok=True, termination=rep["termination"], requests=rep["requests"], input_tokens=rep["input_tokens"],
                        output_tokens=rep["output_tokens"], total_tokens=rep["total_tokens"], initial_input_tokens=rep["initial_input_tokens"],
                        source_bearing_input_tokens=rep["source_bearing_input_tokens"], wall_seconds=round(rep["wall_seconds"], 3),
                        telemetry_complete=rep["telemetry_complete"], answer=rep["answer"], ledger=led,
                        **{k: v for k, v in rep.items() if k.startswith("quality") or k.startswith("lenient") or k == "format_compliant"})
            failures_in_row = 0
        except Exception as e:  # noqa: BLE001 - record the failure and keep going; it reruns on resubmit
            line = dict(base, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            failures_in_row += 1
        with open(out, "a") as f:
            f.write(json.dumps(line) + "\n")
        written += 1
        log(f"[{i + 1}/{len(items)}] {t['task_id']} {model} {controller}: "
            + (f"{line['total_tokens']} tokens, {line['requests']} requests, {line['termination']}" if line["ok"] else line["error"]))
        if failures_in_row >= 5:
            raise SystemExit("Five failures in a row: stopping. Check that Ollama is up and the model is pulled.")
    return written


def summary(manifest, outs, models=("qwen2.5-coder:7b", "qwen2.5-coder:14b"), controller="fixed", seed=440):
    """Expected vs observed attempts, failures, terminations and token totals, for pasting back at a checkpoint."""
    import collections
    import statistics
    want = {(json.loads(l)["task"]["task_id"], m) for l in open(manifest) if l.strip() for m in models}
    ok, bad = {}, collections.Counter()
    for p in outs:
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad["unreadable line"] += 1; continue
            if r.get("controller") != controller or r.get("seed") != seed:
                continue
            if r.get("ok"):
                ok[(r["task_id"], r["model"])] = r
            else:
                bad[r.get("error", "?")[:60]] += 1
    lines = [f"manifest {os.path.basename(manifest)}: expected {len(want)} attempts, complete {len(want & set(ok))}, missing {len(want - set(ok))}, "
             f"unexpected {len(set(ok) - want)}"]
    for m in models:
        rs = [r for (t, mm), r in ok.items() if mm == m]
        if rs:
            term = collections.Counter(r["termination"] for r in rs)
            lines.append(f"  {m}: {len(rs)} runs, median {statistics.median(r['total_tokens'] for r in rs):.0f} tokens, "
                         f"mean {statistics.mean(r['total_tokens'] for r in rs):.0f}, terminations {dict(term)}, "
                         f"controller {sorted({r['controller_sha'] for r in rs})}")
    if bad:
        lines.append("  failures: " + "; ".join(f"{k} x{v}" for k, v in bad.most_common(5)))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest"); m.add_argument("--runs", required=True); m.add_argument("--tasks", required=True)
    m.add_argument("--partitions", default="calibration"); m.add_argument("--out", required=True); m.add_argument("--limit", type=int)
    r = sub.add_parser("run"); r.add_argument("--manifest", required=True); r.add_argument("--model", required=True)
    r.add_argument("--controller", default="fixed", choices=sorted(CONTROLLERS)); r.add_argument("--ollama", default="http://127.0.0.1:11434")
    r.add_argument("--out", required=True); r.add_argument("--seed", type=int, default=440)
    r.add_argument("--shard", type=int, default=0); r.add_argument("--of", type=int, default=1)
    r.add_argument("--timeout", type=int, default=480, help="seconds per model request")
    sm = sub.add_parser("summary"); sm.add_argument("--manifest", required=True); sm.add_argument("outs", nargs="+")
    sm.add_argument("--controller", default="fixed"); sm.add_argument("--seed", type=int, default=440)
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        print(summary(a.manifest, a.outs, controller=a.controller, seed=a.seed)); return 0
    if a.cmd == "manifest":
        n = build_manifest(a.runs, a.tasks, set(a.partitions.split(",")), a.out, a.limit)
        print(f"{n} tasks written to {a.out}")
    else:
        t0 = time.time()
        n = run(a.manifest, a.model, a.controller, a.ollama, a.out, a.seed, a.shard, a.of, log=lambda s: print(s, flush=True),
                timeout=a.timeout)
        print(f"done: {n} attempts written in {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
