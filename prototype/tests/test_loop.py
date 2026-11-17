"""Optional fields, family detection, run capture, promotion gate and version rollback."""
import json
import os
import sqlite3

import pytest

from truecost.controller import run_attempt
from truecost.loop import GATES, Loop, eligibility, group_of
from truecost.tasks import normalize, tools_for

ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
HAVE_ART = os.path.exists(os.path.join(ART, "models.joblib"))


class Scripted:
    def __init__(self, actions): self.actions = actions
    def __call__(self, payload, index):
        a = self.actions[min(index - 1, len(self.actions) - 1)]
        return {"message": {"role": "assistant", "content": json.dumps(a)}, "prompt_eval_count": 100 * index, "eval_count": 10}


def test_coding_without_tests_finishes_after_writing():
    t = normalize(dict(family="coding", instruction="Write add(a, b)."))
    acts = [{"action": "finish", "answer": "x"}, {"action": "write_solution", "code": "def add(a,b): return a+b"}, {"action": "finish", "answer": "done"}]
    r = list(run_attempt(t, "qwen2.5-coder:7b", Scripted(acts)))[-1]
    assert r["termination"] == "completed" and r["requests"] == 3
    assert r["quality_metric"] == "none" and r["quality_check_passed"] is None


def test_coding_with_tests_still_requires_tests():
    t = normalize(dict(family="coding", instruction="Write add.", tests="from solution import add\nassert add(1,2)==3\n"))
    assert tools_for(t) == ["write_solution", "run_tests", "finish"]
    acts = [{"action": "write_solution", "code": "def add(a,b): return a+b"}, {"action": "finish", "answer": "done"}]
    r = list(run_attempt(t, "qwen2.5-coder:7b", Scripted(acts)))[-1]
    assert r["termination"] == "request_limit"  # finish is refused until run_tests


def test_no_reference_and_no_context_are_fine():
    t = normalize(dict(family="grounded_qa", instruction="Who wrote Hamlet?"))
    assert t["context"] == "" and t["reference"] == "" and "read_context" not in tools_for(t)
    r = list(run_attempt(t, "qwen2.5-coder:7b", Scripted([{"action": "finish", "answer": "Shakespeare"}])))[-1]
    assert r["termination"] == "completed" and r["quality_metric"] == "none"


def test_eligibility_rules():
    rep = dict(telemetry_complete=True, termination="completed")
    task = dict(task_id="custom", family="math")
    assert eligibility(task, "qwen2.5-coder:7b", "v1", "live", rep, set())[0]
    assert not eligibility(task, "qwen2.5-coder:7b", "v1", "replay", rep, set())[0]
    assert not eligibility(task, "qwen2.5-coder:7b", "fixed", "live", rep, set())[0]
    assert not eligibility(task, "llama3", "v1", "live", rep, set())[0]
    assert not eligibility(dict(task_id="gsm8k:1", family="math"), "qwen2.5-coder:7b", "v1", "live", rep, {"gsm8k:1"})[0]
    low = dict(task_id="custom", family="ideation", family_source="auto", family_confidence=0.55)
    assert not eligibility(low, "qwen2.5-coder:7b", "v1", "live", rep, set())[0]
    assert eligibility(dict(low, family_confidence=0.9), "qwen2.5-coder:7b", "v1", "live", rep, set())[0]
    assert group_of(dict(instruction="a")) == group_of(dict(instruction="a", context="")) != group_of(dict(instruction="b"))
    assert group_of(dict(instruction=None)).startswith("local:")


def card(mae, run_cov=0.97, group_cov=0.95, auc=0.97):
    return dict(pre_heldout_calibration=dict(point=dict(mae=mae), budget_max_trainfactor=dict(run_cov=run_cov, group_cov=group_cov)),
                precap_heldout_calibration=dict(auc=auc))


def test_gate_fails_closed():
    inc = card(370)
    assert Loop.gate(card(370), inc) == [] and Loop.gate(card(365), inc) == []
    assert Loop.gate(card(370.1), inc) and Loop.gate(card(376.5), inc)  # any regression is rejected (the 1.6% case)
    assert Loop.gate(card(360, run_cov=0.89), inc) and Loop.gate(card(360, group_cov=0.85), inc)
    assert Loop.gate(card(360, auc=0.969), inc)  # cap-risk AUC may not drop at all
    local_ok, local_bad = dict(n=6, candidate_mae=90.0, incumbent_mae=100.0), dict(n=6, candidate_mae=100.0, incumbent_mae=100.0)
    assert Loop.gate(card(365), inc, local_ok) == [] and Loop.gate(card(365), inc, local_bad)
    assert Loop.gate(card(365), inc, dict(n=6)) == ["missing local holdout metric"]
    assert Loop.gate({}, inc) and "missing" in Loop.gate({}, inc)[0]
    assert GATES["run_cov_min"] == 0.90


def test_local_holdout_split(tmp_path):
    lp = Loop(str(tmp_path), str(tmp_path / "runs.sqlite"), {}, [])
    rep = dict(telemetry_complete=True, termination="completed", total_tokens=120, requests=1, answer="x",
               ledger=[dict(input_tokens=100, output_tokens=20, action="finish")])
    pred = dict(point=100, budget=150, features={"family": "math"}, counts={})
    for i in range(GATES["local_min_runs"] - 1):
        lp.capture(f"r{i}", normalize(dict(family="math", instruction=f"Task {i}?")), "qwen2.5-coder:7b", "v1", "live", pred, rep)
    train, hold = lp.split_rows(); assert hold == [] and len(train) == GATES["local_min_runs"] - 1  # below the minimum: no local check
    for i in range(GATES["local_min_runs"] - 1, 40):
        lp.capture(f"r{i}", normalize(dict(family="math", instruction=f"Task {i}?")), "qwen2.5-coder:7b", "v1", "live", pred, rep)
    train, hold = lp.split_rows()
    assert hold and train and len(train) + len(hold) == 40
    assert not {r["group_id"] for r in train} & {r["group_id"] for r in hold}  # no task in both
    assert lp.split_rows()[1] == hold  # deterministic


def test_capture_and_rollback(tmp_path):
    art = tmp_path / "art"; art.mkdir()
    (art / "model_card.json").write_text(json.dumps(card(370)))
    lp = Loop(str(art), str(tmp_path / "runs.sqlite"), {}, ["gsm8k:1"])
    task = normalize(dict(family="math", instruction="2+2?")); task.update(family_source="auto", family_confidence=0.9)
    pred = dict(point=100, budget=150, model_version="base", features={"family": "math"}, counts={"method": "estimate"})
    rep = dict(telemetry_complete=True, termination="completed", total_tokens=120, requests=1, answer="4",
               ledger=[dict(input_tokens=100, output_tokens=20, action="finish")], quality_metric="numeric_exact")
    assert lp.capture("r1", task, "qwen2.5-coder:7b", "v1", "live", pred, rep) == (True, "")
    assert lp.capture("r2", task, "qwen2.5-coder:7b", "v1", "replay", pred, rep)[0] is False
    st = lp.status(); assert st["captured"] == 2 and st["eligible"] == 1 and st["new_eligible"] == 1
    rows = lp.training_rows(); assert len(rows) == 1 and rows[0]["total_tokens"] == 120 and rows[0]["ledger"][0]["input_tokens"] == 100
    saved = lp.rows("run_id='r1'")[0]; assert json.loads(saved["task_json"])["instruction"] == "2+2?" and saved["family_source"] == "auto"
    with pytest.raises(ValueError): lp.start_retrain()  # fewer than MIN_NEW_RUNS
    with pytest.raises(ValueError): lp.set_active("v-missing")
    v = art / "versions" / "v1"; v.mkdir(parents=True); (v / "models.joblib").write_text("x")
    with pytest.raises(ValueError): lp.set_active("v1")  # never promoted
    lp._append_ledger(dict(version="v1", decision="promoted"))
    lp.set_active("v1"); assert lp.active_version() == "v1"
    lp.set_active("base"); assert lp.active_version() == "base"


@pytest.mark.skipif(not HAVE_ART, reason="artifacts not built")
def test_family_guess_and_cap_risk():
    from truecost.predictor import Predictor
    P = Predictor(ART)
    g = P.guess_family("A train travels 180 km in 2.5 hours. What is its average speed in km per hour?")
    assert g["family"] == "math" and 0 < g["confidence"] <= 1
    t = normalize(dict(family="math", instruction="What is 17 * 23?")); t.update(family_source="auto", family_confidence=0.9)
    out = P.predict(t, "qwen2.5-coder:7b", dict(method="estimate", initial=150, source_bearing=150, size_band="<=512", probe_tokens=0))
    assert 0 <= out["cap_risk"] <= 1 and out["family_source"] == "auto" and any("automatically" in n for n in out["scope"]["notes"])


@pytest.mark.skipif(not HAVE_ART, reason="artifacts not built")
def test_library_replays_match_campaign_totals():
    """The controller edits must not change any campaign run: replay all library tasks and compare totals."""
    lib = json.load(open(os.path.join(ART, "library.json")))
    checked = 0
    for entry in lib:
        t = normalize(entry)
        for model, resp in entry["replay"].items():
            rep = list(run_attempt(t, model, lambda p, i, r=resp: r[i - 1]))[-1]
            camp = entry["campaign"][model]
            assert (rep["total_tokens"], rep["requests"], rep["termination"]) == (camp["total_tokens"], camp["requests"], camp["termination"]), entry["task_id"]
            checked += 1
    assert checked >= 450


def test_shrunk_correction():
    g, fam = Loop.shrunk_correction([("math", 1.0)] * 5, k=5)
    assert g == pytest.approx(0.5) and fam["math"][0] == 5 and fam["math"][2] == pytest.approx((5 * 1.0 + 5 * 0.5) / 10)
    assert Loop.shrunk_correction([]) == (0.0, {})


def _art_copy(tmp_path):
    import shutil
    d = tmp_path / "art"; d.mkdir()
    for f in ("models.joblib", "calibration.json", "model_card.json", "family_clf.joblib", "family_clf.json"):
        if os.path.exists(os.path.join(ART, f)):
            shutil.copy(os.path.join(ART, f), d / f)
    return str(d)


def _fill(lp, P, ratio, n=8, seed=0):
    import random
    from truecost.features import pre_row
    rnd = random.Random(seed)
    for i in range(n):
        t = normalize(dict(family="math", instruction=f"A crate holds {i + 3} apples and {i + 7} pears. How many fruits are in {i + 2} crates?"))
        f = pre_row(t, "qwen2.5-coder:7b", 120 + i, "<=512")
        base = float(P.point_many([f])[0]); actual = int(base * (ratio if ratio else rnd.uniform(0.5, 1.5)))
        rep = dict(telemetry_complete=True, termination="completed", total_tokens=actual, requests=2, answer="x",
                   ledger=[dict(input_tokens=actual // 2, output_tokens=actual - actual // 2, action="finish")])
        lp.capture(f"r{seed}-{i}", t, "qwen2.5-coder:7b", "v1", "live", dict(point=round(base), budget=0, features=f, counts={}), rep)


@pytest.mark.skipif(not HAVE_ART, reason="artifacts not built")
def test_local_correction_learns_bias_and_keeps_budget_floor(tmp_path):
    from truecost.predictor import Predictor
    art = _art_copy(tmp_path); lp = Loop(art, os.path.join(art, "runs.sqlite"), {}, [])
    with pytest.raises(ValueError): lp.fit_correction()  # no runs: fails closed
    _fill(lp, Predictor(art), ratio=0.4)  # this machine uses 40% of the campaign forecast on these tasks
    c = lp.fit_correction()
    assert c["active"] and c["loo_mae_corrected"] < c["loo_mae_base"] and c["families"]["math"]["factor"] < 1
    t = normalize(dict(family="math", instruction="A box holds 4 pens. How many pens are in 9 boxes?"))
    counts = dict(method="estimate", initial=125, source_bearing=125, size_band="<=512", probe_tokens=0)
    out = Predictor(art).predict(t, "qwen2.5-coder:7b", counts)
    assert out["local_correction"] and out["point"] < out["campaign_point"]
    assert out["budget"] == out["campaign_budget"]  # a lower forecast never lowers the validated budget
    lp.set_correction(False); assert Predictor(art).predict(t, "qwen2.5-coder:7b", counts)["local_correction"] is None


@pytest.mark.skipif(not HAVE_ART, reason="artifacts not built")
def test_local_correction_stays_off_without_gain(tmp_path):
    from truecost.predictor import Predictor
    art = _art_copy(tmp_path); lp = Loop(art, os.path.join(art, "runs.sqlite"), {}, [])
    _fill(lp, Predictor(art), ratio=None, n=8, seed=3)  # unbiased noise around the forecast
    c = lp.fit_correction()
    assert not c["active"] and c["reasons"]
    with pytest.raises(ValueError): lp.set_correction(True)
    assert Predictor(art).correction is None


@pytest.mark.skipif(not HAVE_ART, reason="artifacts not built")
def test_correction_ignored_for_other_campaign_version(tmp_path):
    from truecost.predictor import Predictor
    art = _art_copy(tmp_path)
    json.dump(dict(active=True, base_version="v-other", families={}, global_log=1.0, runs=9, version="c1"), open(os.path.join(art, "local_correction.json"), "w"))
    assert Predictor(art).correction is None
