"""Core tests: run with  python -m pytest -q tests  (from the prototype folder)."""
import json
import os

import pytest

from truecost.controller import SubprocessCodeRunner, initial_messages, run_attempt
from truecost.features import PRE, pre_row, prefix_row, size_band
from truecost.tasks import normalize, tools_for
from truecost.tools import bounded_observation, calculate

ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")


class Scripted:
    """Transport that returns scripted JSON actions with fixed token counters."""
    def __init__(self, actions): self.actions = actions; self.payloads = []
    def __call__(self, payload, index):
        self.payloads.append(json.loads(json.dumps(payload)))  # snapshot: the controller reuses its message list
        a = self.actions[min(index - 1, len(self.actions) - 1)]
        return {"message": {"role": "assistant", "content": json.dumps(a)}, "prompt_eval_count": 100 * index, "eval_count": 10}


def test_calculator_bounds():
    assert calculate("24 - (1/6 * 24 + 1/6 * 24 + 6)") == "10.0"
    for bad in ["__import__('os')", "2**10", "x+1", "1/0"]:
        with pytest.raises(ValueError): calculate(bad)
    with pytest.raises(ValueError): bounded_observation("x" * 257, 256)


def test_tools_and_normalize():
    t = normalize(dict(family="math", instruction="2+2?", public_tests="False"))
    assert tools_for(t) == ["calculate", "finish"] and t["public_tests"] is False and t["source_id"] == "gsm8k"
    c = normalize(dict(family="coding", instruction="write f"))  # tests are optional now
    assert tools_for(c) == ["write_solution", "finish"] and c["tests"] == ""
    with pytest.raises(ValueError): normalize(dict(family="poetry", instruction="x"))


def test_v1_schema_bug_and_fixed_controller():
    t = normalize(dict(family="math", instruction="What is 6*7?", reference="42"))
    looping = [{"action": "calculate", "expression_string": "6*7", "answer": "42"}]
    v1 = list(run_attempt(t, "qwen2.5-coder:7b", Scripted(looping), controller="v1"))[-1]
    assert v1["termination"] == "request_limit" and v1["requests"] == 6
    fixed = list(run_attempt(t, "qwen2.5-coder:7b", Scripted(looping + [{"action": "finish", "answer": "42"}]), controller="fixed"))
    events = [e for e in fixed if e["type"] == "request"]
    assert "42" in events[0]["observation"] and fixed[-1]["termination"] == "completed" and fixed[-1]["quality_check_passed"] is True


def test_totals_and_context_rule():
    t = normalize(dict(family="grounded_qa", instruction="Who?", context="Ada wrote it."))
    tr = Scripted([{"action": "finish", "answer": "x"}, {"action": "read_context"}, {"action": "finish", "answer": "Ada"}])
    r = list(run_attempt(t, "qwen2.5-coder:14b", tr))[-1]
    assert r["requests"] == 3 and r["total_tokens"] == (100 + 200 + 300) + 30 and r["termination"] == "completed"
    assert tr.payloads[0]["messages"] == initial_messages(t, "v1") and tr.payloads[0]["options"]["num_ctx"] == 16384


def test_code_runner(tmp_path):
    tests = "from solution import add\nassert add(2, 3) == 5\n"
    assert SubprocessCodeRunner().run("def add(a, b):\n    return a + b\n", tests)["passed"]
    assert not SubprocessCodeRunner().run("def add(a, b):\n    return a - b\n", tests)["passed"]
    assert SubprocessCodeRunner(timeout=1).run("import time\ndef add(a,b):\n    time.sleep(5)\n", "from solution import add\nadd(1,2)\n")["timed_out"]


def test_features():
    t = normalize(dict(family="extraction", instruction="List names?", context="Ann | Bob\nCid"))
    row = pre_row(t, "qwen2.5-coder:7b", 150, "<=512")
    assert set(PRE) <= set(row) and row["table_separators"] == 1 and row["context_lines"] == 2
    assert size_band(512) == "<=512" and size_band(9000) == "rejected"
    p = prefix_row([{"input_tokens": 100, "output_tokens": 20}, {"input_tokens": 160, "output_tokens": 1024}])
    assert p == dict(k=2, C=1304, inp=160, out=1024, maxout=1024, growth=60, longout_share=0.5)


@pytest.mark.skipif(not os.path.exists(os.path.join(ART, "models.joblib")), reason="artifacts not built")
def test_predictor_budget_rule():
    from truecost.predictor import Predictor
    P = Predictor(ART)
    t = normalize(dict(family="tabular", instruction="Is the claim entailed?", context="a | b\n1 | 2"))
    counts = dict(method="estimate", initial=150, source_bearing=180, size_band="<=512", probe_tokens=0)
    out = P.predict(t, "qwen2.5-coder:7b", counts)
    assert out["factor"] == round(max(P.cal["global_factor"], P.cal["family_factor"]["tabular"]), 3)
    assert out["budget"] >= out["point"] > 0 and not out["scope"]["validated"]  # estimated counts are never "validated"
    u = P.update(t, "qwen2.5-coder:7b", counts, [{"input_tokens": 150, "output_tokens": 60}], out["budget"])
    assert u["projected_upper"] >= u["projected_total"] >= u["used"] and 0 <= u["cap_risk"] <= 1
