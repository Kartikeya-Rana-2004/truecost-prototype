"""Batch collector: writes one line per attempt, resumes without repeating work, records failures, splits shards."""
import json

from truecost.collect import controller_sha, done_keys, run


class Scripted:
    def __init__(self): self.calls = 0
    def __call__(self, payload, index):
        self.calls += 1
        return {"message": {"role": "assistant", "content": json.dumps({"action": "finish", "answer": "4"})}, "prompt_eval_count": 100, "eval_count": 5}


def manifest(tmp_path, n=4):
    p = tmp_path / "m.jsonl"
    with open(p, "w") as f:
        for i in range(n):
            f.write(json.dumps(dict(task=dict(task_id=f"gsm8k:{i}", family="math", instruction=f"What is {i}+{i}?", reference=str(2 * i)),
                                    partition="calibration", group_id=f"g{i}")) + "\n")
    return str(p)


def test_collect_writes_resumes_and_shards(tmp_path):
    m, out = manifest(tmp_path), str(tmp_path / "out.jsonl")
    tr = Scripted()
    assert run(m, "qwen2.5-coder:7b", "fixed", None, out, transport=tr, log=lambda s: None) == 4
    lines = [json.loads(l) for l in open(out)]
    assert all(l["ok"] and l["total_tokens"] == 105 and l["ledger"] == [{"input_tokens": 100, "output_tokens": 5}] for l in lines)
    assert lines[0]["controller_sha"] == controller_sha("fixed") != controller_sha("v1") and lines[0]["group_id"] == "g0"
    assert run(m, "qwen2.5-coder:7b", "fixed", None, out, transport=tr, log=lambda s: None) == 0 and tr.calls == 4  # resume: nothing repeated
    assert len(done_keys(out)) == 4
    with open(out, "a") as f: f.write('{"task_id": "cut-off')  # a line cut by a killed job is ignored
    assert len(done_keys(out)) == 4
    out2 = str(tmp_path / "s.jsonl")
    assert run(m, "qwen2.5-coder:7b", "fixed", None, out2, shard=1, of=2, transport=Scripted(), log=lambda s: None) == 2
    assert {json.loads(l)["task_id"] for l in open(out2)} == {"gsm8k:1", "gsm8k:3"}


def test_collect_records_failures_and_stops_after_five(tmp_path):
    def broken(payload, index): raise ConnectionError("ollama down")
    out = str(tmp_path / "f.jsonl")
    try:
        run(manifest(tmp_path, n=8), "qwen2.5-coder:7b", "fixed", None, out, transport=broken, log=lambda s: None)
        raise AssertionError("expected a stop")
    except SystemExit as e:
        assert "Five failures" in str(e)
    lines = [json.loads(l) for l in open(out)]
    assert len(lines) == 5 and not any(l["ok"] for l in lines) and "ollama down" in lines[0]["error"]
    assert done_keys(out) == set()  # failed attempts rerun on resubmit
