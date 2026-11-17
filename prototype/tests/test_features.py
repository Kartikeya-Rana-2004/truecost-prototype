"""Team metering, GPU-pool scheduling and the operations endpoints (capacity, routing, planner, usage)."""
import json
import os
import shutil
import sqlite3

import pytest

from truecost import schedule as sched
from truecost.metering import Metering, MeteringError, month_start

ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
HAVE_ART = os.path.exists(os.path.join(ART, "models.joblib")) and os.path.exists(os.path.join(ART, "schedule_pool.json"))
OLD_SCHEMA = ("CREATE TABLE runs (id TEXT PRIMARY KEY, created REAL, mode TEXT, controller TEXT, model TEXT, task_id TEXT, family TEXT,"
              " predicted INTEGER, budget INTEGER, actual INTEGER, requests INTEGER, termination TEXT, within_budget INTEGER,"
              " validated INTEGER, count_method TEXT, prediction_json TEXT, report_json TEXT)")
TEAMS = {"teams": {"research": {"monthly_token_quota": 1000}, "platform": {}},
         "keys": {"k-research": {"team": "research", "app": "nb", "priority": "batch"},
                  "k-platform": {"team": "platform", "app": "ci", "priority": "critical"}}}


def _meter(tmp_path, teams=TEAMS):
    db = str(tmp_path / "runs.sqlite")
    with sqlite3.connect(db) as c:
        c.execute(OLD_SCHEMA)
        c.execute("INSERT INTO runs (id, created, model, mode, actual, predicted, budget, within_budget, report_json) VALUES "
                  "('old', ?, 'm', 'live', 50, 40, 90, 1, '{\"wall_seconds\": 2.5}')", (month_start() + 5,))
    if teams is not None:
        (tmp_path / "teams.json").write_text(json.dumps(teams))
    return Metering(str(tmp_path), db), db


def _add(db, rid, team, actual, created):
    with sqlite3.connect(db) as c:
        c.execute("INSERT INTO runs (id, created, model, mode, actual, predicted, budget, within_budget, team, app, priority) "
                  "VALUES (?, ?, 'm', 'live', ?, 1, 1, 1, ?, 'nb', 'batch')", (rid, created, actual, team))


def test_migration_adds_columns_and_keeps_old_rows(tmp_path):
    m, db = _meter(tmp_path)
    Metering(str(tmp_path), db)  # second migration is a no-op
    with sqlite3.connect(db) as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(runs)")}
    assert {"team", "app", "priority"} <= cols
    u = m.usage()
    old = [t for t in u["teams"] if t["team"] == "unassigned"][0]
    assert old["runs"] == 1 and old["tokens"] == 50 and old["seconds"] == 2.5


def test_identify(tmp_path):
    m, _ = _meter(tmp_path)
    assert m.identify(None)["team"] == "unassigned"
    assert m.identify("k-platform") == dict(team="platform", app="ci", priority="critical", key="k-platform")
    with pytest.raises(MeteringError) as e:
        m.identify("nope")
    assert e.value.status == 401


def test_no_config_means_no_keys(tmp_path):
    m, _ = _meter(tmp_path, teams=None)
    assert m.identify("")["team"] == "unassigned" and m.usage()["keys"] == []
    with pytest.raises(MeteringError):
        m.identify("k-research")


def test_quota_uses_budget_and_calendar_month(tmp_path):
    m, db = _meter(tmp_path)
    who = m.identify("k-research")
    _add(db, "a", "research", 600, month_start() + 10)
    _add(db, "b", "research", 900, month_start() - 10)  # last month: not counted
    v = m.admit(who, 400)  # 600 + 400 = 1,000, at the quota
    assert v["used"] == 600 and v["remaining"] == 400
    with pytest.raises(MeteringError) as e:
        m.admit(who, 401)
    assert e.value.status == 429 and "quota" in str(e.value)
    assert m.admit(m.identify("k-platform"), 10 ** 9)["quota"] is None  # no quota set
    t = {x["team"]: x for x in m.usage()["teams"]}
    assert t["research"]["tokens"] == 600 and t["research"]["remaining"] == 400 and t["platform"]["runs"] == 0


POOL = [dict(model="a", family="f", seconds=s, actual=100, forecast=100, forecast_seconds=s * f)
        for s, f in [(1, 1.1), (2, 0.9), (4, 1.2), (8, 0.8), (16, 1.0), (30, 1.3)]]


def test_simulation_is_deterministic_and_work_conserving():
    r1 = sched.simulate(POOL, "forecast", gpus=2, load=0.8, n_jobs=600, seed=7)
    r2 = sched.simulate(POOL, "forecast", gpus=2, load=0.8, n_jobs=600, seed=7)
    assert (r1["waits"] == r2["waits"]).all() and (r1["waits"] >= 0).all()
    util = [sched.simulate(POOL, p, gpus=2, load=0.8, n_jobs=600, seed=7)["utilisation"] for p in sched.POLICIES]
    assert max(util) - min(util) < 0.05  # same arrivals and work; order only changes who waits


def test_priority_protects_critical_jobs():
    f = sched.summarise(sched.simulate(POOL, "fifo", gpus=2, load=0.9, n_jobs=3000, seed=1))
    p = sched.summarise(sched.simulate(POOL, "priority", gpus=2, load=0.9, n_jobs=3000, seed=1))
    assert p["critical_mean"] < f["critical_mean"] and p["batch_mean"] > f["batch_mean"]


def test_shortest_first_lowers_mean_wait_and_bad_load_fails():
    pr = sched.summarise(sched.simulate(POOL, "priority", gpus=2, load=0.9, n_jobs=3000, seed=2))
    o = sched.summarise(sched.simulate(POOL, "oracle", gpus=2, load=0.9, n_jobs=3000, seed=2))
    assert o["batch_mean"] < pr["batch_mean"]
    with pytest.raises(ValueError):
        sched.simulate(POOL, "fifo", load=1.0)
    with pytest.raises(ValueError):
        sched.simulate(POOL, "lifo")


def test_aging_serves_every_job_once():
    r = sched.simulate(POOL, "forecast_aged", gpus=1, load=0.9, n_jobs=800, seed=3, age_limit=5.0)
    assert len(r["waits"]) == 800 and (r["waits"] >= 0).all()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    if not HAVE_ART:
        pytest.skip("artifacts not built")
    from truecost.app import create_app
    d = tmp_path_factory.mktemp("art") / "artifacts"
    shutil.copytree(ART, d, ignore=shutil.ignore_patterns("runs.sqlite", "versions", "loop_ledger.jsonl"))
    (d / "teams.json").write_text(json.dumps({"teams": {"tiny": {"monthly_token_quota": 10}, "big": {"monthly_token_quota": 10 ** 7}},
                                              "keys": {"k-tiny": {"team": "tiny", "app": "a"}, "k-big": {"team": "big", "app": "b"}}}))
    return create_app(str(d), "http://127.0.0.1:9").test_client()


BODY = dict(model="qwen2.5-coder:7b", controller="v1", mode="replay", probe=False, task_id="dolly:1821")


def test_endpoints_serve_saved_studies(client):
    s = client.get("/api/schedule").get_json()
    assert set(s["max_load"]["batch_p95<=60s"]) == set(sched.POLICIES)
    r = client.get("/api/routing").get_json()
    assert {"always_14b", "always_7b", "router", "cost_router", "oracle"} <= set(r["heldout"])
    p = client.get("/api/planner").get_json()["models"]
    assert set(p) == {"qwen2.5-coder:7b", "qwen2.5-coder:14b"} and all(v["tokens_per_second"] > 0 for v in p.values())


def test_live_schedule_validates_input(client):
    assert client.post("/api/schedule", json=dict(gpus=0, load=0.8)).status_code == 400
    assert client.post("/api/schedule", json=dict(gpus=4, load=0.99)).status_code == 400
    r = client.post("/api/schedule", json=dict(gpus=2, load=0.7, critical_share=0.3))
    assert r.status_code == 200 and set(r.get_json()["results"]) == set(sched.POLICIES)


def test_keys_quota_and_metered_run(client):
    assert client.post("/api/predict", json=BODY, headers={"X-TrueCost-Key": "bad"}).status_code == 401
    p = client.post("/api/predict", json=BODY, headers={"X-TrueCost-Key": "k-tiny"}).get_json()
    assert p["meter"]["admitted"] is False and "quota" in p["meter"]["reason"]  # a forecast is still returned
    r = client.post("/api/run", json=BODY, headers={"X-TrueCost-Key": "k-tiny"})
    assert r.status_code == 429
    r = client.post("/api/run", json=BODY, headers={"X-TrueCost-Key": "k-big"})
    events = [json.loads(x[6:]) for x in r.get_data(as_text=True).split("\n\n") if x.startswith("data: ")]
    assert events[0]["meter"]["team"] == "big" and events[-1]["type"] == "report"
    u = client.get("/api/usage").get_json()
    big = [t for t in u["teams"] if t["team"] == "big"][0]
    assert big["runs"] == 1 and big["tokens"] == events[-1]["total_tokens"]
    assert any(r["team"] == "big" and r["app"] == "b" for r in u["rows"])


def test_live_run_with_missing_model_is_refused_before_start(client):
    body = dict(model="qwen2.5-coder:14b", controller="v1", mode="live", probe=False, task=dict(instruction="Name three colors.", family="ideation"))
    r = client.post("/api/run", json=body)  # the fixture points Ollama at a closed port
    assert r.status_code == 400 and "Ollama" in r.get_json()["error"]


class _Scripted:
    def __init__(self, actions): self.actions = actions; self.seen = []
    def __call__(self, payload, index):
        self.seen.append(payload["messages"][-1]["content"])
        a = self.actions[min(index - 1, len(self.actions) - 1)]
        return {"message": {"role": "assistant", "content": json.dumps(a)}, "prompt_eval_count": 100 * index, "eval_count": 10}


def test_coding_without_tests_shows_code_and_does_not_ask_for_tests():
    from truecost.controller import run_attempt
    from truecost.tasks import normalize
    t = normalize(dict(family="coding", instruction="Write add(a, b)."))
    s = _Scripted([{"action": "write_solution", "code": "def add(a, b):\n    return a + b\n"}, {"action": "finish", "answer": "Done."}])
    r = list(run_attempt(t, "qwen2.5-coder:14b", s))[-1]
    assert r["termination"] == "completed" and r["requests"] == 2
    assert "No tests were supplied" in s.seen[1] and "Run tests" not in s.seen[1]
    assert r["solution"].startswith("def add") and r["last_output"] == ""


def test_coding_with_tests_keeps_campaign_observation():
    from truecost.controller import run_attempt
    from truecost.tasks import normalize
    t = normalize(dict(family="coding", instruction="Write add(a, b).", tests="assert True"))
    s = _Scripted([{"action": "write_solution", "code": "x = 1"}, {"action": "finish", "answer": "x"}])
    list(run_attempt(t, "qwen2.5-coder:14b", s))
    assert s.seen[1].endswith("Solution written. Run tests.")


def test_capped_run_keeps_last_output_but_no_answer():
    from truecost.controller import run_attempt
    from truecost.tasks import normalize
    t = normalize(dict(family="math", instruction="What is 6*7?", reference="42"))
    s = _Scripted([{"action": "calculate", "expression": "6*7"}, {"action": "think", "answer": "It is 42"}])
    r = list(run_attempt(t, "qwen2.5-coder:7b", s))[-1]
    assert r["termination"] == "request_limit" and r["answer"] == "" and r["quality_check_passed"] is False
    assert r["last_output"] == "It is 42"
    s2 = _Scripted([{"action": "calculate", "expression": "6*7"}])
    r2 = list(run_attempt(t, "qwen2.5-coder:7b", s2))[-1]
    assert r2["last_output"] == "Calculator result: 6*7 = 42"


STOP = {"X-TrueCost-Stop-At-Budget": "1"}
DOLLY_8155 = dict(model="qwen2.5-coder:7b", controller="v1", mode="replay", probe=False, task_id="dolly:8155")


def _events(r):
    return [json.loads(x[6:]) for x in r.get_data(as_text=True).split("\n\n") if x.startswith("data: ")]


def test_stop_guard_off_leaves_the_run_unchanged():
    from truecost.controller import run_attempt
    from truecost.tasks import normalize
    t = normalize(dict(family="math", instruction="What is 6*7?", reference="42"))
    acts = [{"action": "calculate", "expression": "6*7"}, {"action": "think", "answer": "It is 42"}]
    plain = list(run_attempt(t, "qwen2.5-coder:7b", _Scripted(acts)))
    never = list(run_attempt(t, "qwen2.5-coder:7b", _Scripted(acts), stop=lambda: False))
    drop = lambda evs: [{k: v for k, v in e.items() if k != "wall_seconds"} for e in evs]
    assert drop(plain) == drop(never) and plain[-1]["termination"] == "request_limit" and plain[-1]["requests"] == 6


def test_stop_guard_stops_a_scripted_live_run_before_the_next_request():
    from truecost.controller import run_attempt
    from truecost.tasks import normalize
    t = normalize(dict(family="math", instruction="What is 6*7?", reference="42"))
    s = _Scripted([{"action": "calculate", "expression": "6*7"}, {"action": "think", "answer": "It is 42"}])
    calls = []
    evs = list(run_attempt(t, "qwen2.5-coder:7b", s, stop=lambda: calls.append(1) or len(calls) >= 2))  # trips after request 2
    r = evs[-1]
    assert r["termination"] == "stopped_at_budget" and r["requests"] == 2 and len(s.seen) == 2
    assert [e["index"] for e in evs[:-1]] == [1, 2] and r["total_tokens"] == (100 + 10) + (200 + 10)
    assert r["answer"] == "" and r["last_output"] == "It is 42" and r["solution"] is None


def test_replay_without_header_runs_to_the_campaign_total(client, monkeypatch):
    monkeypatch.setattr("truecost.app.time.sleep", lambda s: None)
    rep = _events(client.post("/api/run", json=DOLLY_8155))[-1]
    assert rep["termination"] == "request_limit" and rep["total_tokens"] == 22512 and rep["requests"] == 6
    assert not {"stop_at_budget", "stopped_at_request", "stop_estimate", "full_run_tokens"} & set(rep)


def test_replay_with_header_stops_after_request_1(client, monkeypatch):
    monkeypatch.setattr("truecost.app.time.sleep", lambda s: None)
    before = {t["team"]: t["tokens"] for t in client.get("/api/usage").get_json()["teams"]}.get("big", 0)
    evs = _events(client.post("/api/run", json=DOLLY_8155, headers=dict(STOP, **{"X-TrueCost-Key": "k-big"})))
    p, reqs, rep = evs[0], [e for e in evs if e["type"] == "request"], evs[-1]
    assert len(reqs) == 1 and reqs[0]["update"]["projected_upper"] > p["budget"]
    assert rep["termination"] == "stopped_at_budget" and rep["requests"] == 1 and rep["total_tokens"] == 118 + 1024  # request 1 as recorded
    assert rep["stop_at_budget"] is True and rep["stopped_at_request"] == 1 and rep["full_run_tokens"] == 22512
    assert rep["stop_estimate"] == reqs[0]["update"]["projected_upper"] and "last_output" in rep and "solution" in rep
    assert rep["training_eligible"] is False
    after = {t["team"]: t["tokens"] for t in client.get("/api/usage").get_json()["teams"]}["big"]
    assert after - before == rep["total_tokens"]  # metering counts the tokens actually spent


def test_stopped_runs_are_not_training_data():
    from truecost.loop import eligibility
    task = dict(task_id="custom", family="math", family_source="given")
    rep = dict(telemetry_complete=True, termination="request_limit")
    assert eligibility(task, "qwen2.5-coder:7b", "v1", "live", rep, set()) == (True, "")
    ok, why = eligibility(task, "qwen2.5-coder:7b", "v1", "live", dict(rep, termination="stopped_at_budget"), set())
    assert ok is False and "truncated" in why
