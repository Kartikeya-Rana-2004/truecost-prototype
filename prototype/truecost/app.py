"""TrueCost local demo server.

  python -m truecost.app --artifacts artifacts --ollama http://127.0.0.1:11434 --port 8766

Binds to 127.0.0.1 only. Runs are logged to artifacts/runs.sqlite (task text is stored; keep the file private).
"""
import argparse
import json
import os
import sqlite3
import threading
import time
import uuid

from flask import Flask, Response, jsonify, request, send_from_directory

from .controller import SubprocessCodeRunner, run_attempt
from . import schedule as sched
from .loop import Loop
from .metering import HEADER, Metering, MeteringError
from .predictor import Predictor
from .tasks import FAMILIES, normalize
from .tokencount import TokenCounter
from .transport import OllamaTransport

HERE = os.path.dirname(os.path.abspath(__file__))
# Model digests recorded in the campaign ledgers (Ollama Q4_K_M builds used on ROAR).
# Optional guard, sent as a header so request bodies stay frozen: "1" stops a run once an updated estimate
# (projected upper total after a request) is above the run's budget, before the next model request is sent.
STOP_HEADER = "X-TrueCost-Stop-At-Budget"
CAMPAIGN_DIGESTS = {"qwen2.5-coder:7b": "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
                    "qwen2.5-coder:14b": "9ec8897f747e246e970bc5cfdda85d22f1123dc2e3d34978a010a75968716849"}


class ListTransport:
    """Replays recorded campaign responses for a library task."""
    def __init__(self, responses): self.r = responses
    def __call__(self, payload, index):
        if index > len(self.r): raise RuntimeError("Recorded run has no further responses")
        time.sleep(0.6)  # pacing so the audience can follow the replay
        return self.r[index - 1]


ROOT = os.path.dirname(HERE)  # the prototype folder; campaign data sits next to it
DATA = dict(runs=os.path.join(ROOT, "..", "evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv"),
            tasks=os.path.join(ROOT, "..", "evidence3/TrueCost_LargeScale_12000_Reviewed_v2/frozen/tasks.json"),
            requests=os.path.join(ROOT, "..", "analysis_prefix_v3/requests.csv"))
# An installed package ships the campaign data inside truecost/seed/data (see packaging/build_package.py).
_SEED_DATA = os.path.join(HERE, "seed", "data")
if not os.path.exists(DATA["runs"]) and os.path.isdir(_SEED_DATA):
    DATA = dict(runs=os.path.join(_SEED_DATA, "audited_visible_runs.csv"), tasks=os.path.join(_SEED_DATA, "tasks.json"),
                requests=os.path.join(_SEED_DATA, "requests.csv"))


def create_app(artifacts, ollama_url, data_paths=None):
    app = Flask(__name__, static_folder=os.path.join(HERE, "static"))
    state = dict(pred=Predictor(artifacts)); pred_lock = threading.Lock()
    def P(): return state["pred"]
    def reload_predictor():
        p = Predictor(artifacts)
        with pred_lock: state["pred"] = p
    lib = {t["task_id"]: t for t in json.load(open(os.path.join(artifacts, "library.json")))}
    ollama = OllamaTransport(ollama_url)
    counter = TokenCounter(os.path.join(artifacts, "tokenizer.json"), ollama)
    db_path = os.path.join(artifacts, "runs.sqlite"); lock = threading.Lock()
    with sqlite3.connect(db_path) as c:
        c.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, created REAL, mode TEXT, controller TEXT, model TEXT, task_id TEXT, family TEXT,"
                  " predicted INTEGER, budget INTEGER, actual INTEGER, requests INTEGER, termination TEXT, within_budget INTEGER,"
                  " validated INTEGER, count_method TEXT, prediction_json TEXT, report_json TEXT)")
    meter = Metering(artifacts, db_path)
    loop = Loop(artifacts, db_path, data_paths or DATA, lib.keys())
    def art_json(name):
        path = os.path.join(artifacts, name)
        if not os.path.exists(path): return None
        with open(path) as f: return json.load(f)
    pool = art_json("schedule_pool.json")
    loop.backfill_legacy()

    def resolve(body):
        if body.get("task_id") and body["task_id"] in lib:
            return normalize(lib[body["task_id"]]), lib[body["task_id"]]
        t = body.get("task") or {}
        if not (t.get("instruction") or "").strip(): raise ValueError("Type a task for the agent first.")
        family, source, conf = t.get("family"), "given", None
        if not family or family == "auto":
            g = P().guess_family(t["instruction"], t.get("context") or "")
            if g is None: raise ValueError("Choose a task family (no family classifier is installed).")
            family, source, conf = g["family"], "auto", g["confidence"]
        t = normalize(dict(family=family, instruction=t["instruction"], context=t.get("context") or "", tests=t.get("tests") or "",
                           public_tests=bool(t.get("public_tests")), reference=t.get("reference") or "", task_id="custom"))
        t.update(family_source=source, family_confidence=conf)
        return t, None

    @app.get("/")
    def index(): return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/status")
    def status():
        try: models, up = ollama.models(), True
        except Exception: models, up = {}, False  # noqa: BLE001
        card = P().card; fam_meta = None
        fp = os.path.join(artifacts, "family_clf.json")
        if os.path.exists(fp): fam_meta = json.load(open(fp))
        weights = {m: (models[m] == d) if m in models else None for m, d in CAMPAIGN_DIGESTS.items()}
        return jsonify(ollama_up=up, ollama_models=sorted(models), weights_match=weights, tokenizer=counter.tok is not None, families=FAMILIES,
                       card=dict(sklearn=card["sklearn"], heldout=card["pre_heldout_calibration"]["point"],
                                 budget=card["pre_heldout_calibration"]["budget_max_trainfactor"], shipped=card["shipped_budget"],
                                 rows=card["rows"], precap=card.get("precap_heldout_calibration"), version=P().version, family_classifier=fam_meta))

    @app.get("/api/library")
    def library():
        fam = request.args.get("family"); out = []
        for t in lib.values():
            if fam and t["family"] != fam: continue
            out.append(dict(task_id=t["task_id"], family=t["family"], source_id=t["source_id"], preview=t["instruction"][:140],
                            campaign=t["campaign"], replay_models=sorted(t["replay"])))
        out.sort(key=lambda x: (x["family"], x["task_id"]))
        return jsonify(out)

    @app.get("/api/task/<path:task_id>")
    def task(task_id):
        t = lib.get(task_id)
        if not t: return jsonify(error="unknown task"), 404
        return jsonify({k: t[k] for k in ("task_id", "family", "source_id", "instruction", "context", "tests", "public_tests", "reference", "campaign")})

    @app.post("/api/predict")
    def predict():
        b = request.get_json(force=True)
        try:
            t, _ = resolve(b)
            who = meter.identify(request.headers.get(HEADER))
            counts = counter.count(t, b["model"], allow_probe=bool(b.get("probe")))
            p = P().predict(t, b["model"], counts, b.get("controller", "v1"))
            try: p["meter"] = dict(meter.admit(who, p["budget"]), admitted=True)
            except MeteringError as me: p["meter"] = dict(team=who["team"], app=who["app"], admitted=False, reason=str(me))
            return jsonify(p)
        except MeteringError as e:
            return jsonify(error=str(e)), e.status
        except Exception as e:  # noqa: BLE001
            return jsonify(error=str(e)), 400

    @app.post("/api/run")
    def run():
        b = request.get_json(force=True)
        try:
            who = meter.identify(request.headers.get(HEADER))
            guard = request.headers.get(STOP_HEADER) == "1"
            t, entry = resolve(b); model = b["model"]; controller = b.get("controller", "v1"); mode = b.get("mode", "live")
            if mode == "replay":
                if not entry or model not in entry["replay"] or controller != "v1":
                    raise ValueError("Replay needs a library task, a model with a recorded run, and the V1 controller")
                transport = ListTransport(entry["replay"][model])
                full_run = sum(int(r["prompt_eval_count"]) + int(r["eval_count"]) for r in entry["replay"][model])
            else:
                try: installed = ollama.models()
                except Exception: raise ValueError("Ollama is not reachable on this machine. Start it, or use Replay ROAR on a held-out task.")  # noqa: BLE001
                if model not in installed:
                    raise ValueError(f"{model} is not installed in Ollama on this machine. Use Replay ROAR on a held-out task, or run: ollama pull {model}")
                transport = ollama; full_run = None
            counts = counter.count(t, model, allow_probe=bool(b.get("probe")))
            pr = P(); p = pr.predict(t, model, counts, controller)
            p["meter"] = dict(meter.admit(who, p["budget"]), admitted=True)
        except MeteringError as e:
            return jsonify(error=str(e)), e.status
        except Exception as e:  # noqa: BLE001
            return jsonify(error=str(e)), 400
        rid = uuid.uuid4().hex[:12]

        def stream():
            yield "data: " + json.dumps(dict(type="prediction", run_id=rid, **p)) + "\n\n"
            report = None; halt = {}
            try:
                for ev in run_attempt(t, model, transport, controller=controller, seed=int(b.get("seed", 440)), code_runner=SubprocessCodeRunner(),
                                      stop=(lambda: bool(halt)) if guard else None):
                    if ev["type"] == "request":
                        upd = None if ev["terminated"] else pr.update(t, model, counts, ev["ledger"], p["budget"])
                        if guard and upd and upd["projected_upper"] > p["budget"]:
                            halt.update(stopped_at_request=ev["index"], stop_estimate=upd["projected_upper"])
                        ev = {k: v for k, v in ev.items() if k != "ledger"}
                        yield "data: " + json.dumps(dict(ev, update=upd)) + "\n\n"
                    else:
                        report = ev
                camp = entry["campaign"].get(model) if entry else None
                report.update(within_budget=report["total_tokens"] <= p["budget"], predicted=p["point"], budget=p["budget"], campaign=camp, mode=mode)
                if guard:
                    report.update(stop_at_budget=True, stopped_at_request=halt.get("stopped_at_request"), stop_estimate=halt.get("stop_estimate"),
                                  full_run_tokens=full_run if halt else None)
                try:
                    ok, why = loop.capture(rid, t, model, controller, mode, p, report)
                    report.update(captured=True, training_eligible=ok, training_reason=why)
                except Exception as ce:  # noqa: BLE001 - capture must never break the run
                    report.update(captured=False, training_reason=f"Not saved for training: {ce}")
                yield "data: " + json.dumps(report) + "\n\n"
            except Exception as e:  # noqa: BLE001
                yield "data: " + json.dumps(dict(type="error", error=f"{type(e).__name__}: {e}")) + "\n\n"
            finally:
                with lock, sqlite3.connect(db_path) as c:
                    c.execute("INSERT INTO runs (id,created,mode,controller,model,task_id,family,predicted,budget,actual,requests,termination,"
                              "within_budget,validated,count_method,prediction_json,report_json,team,app,priority) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                              (rid, time.time(), mode, controller, model, t["task_id"], t["family"], p["point"], p["budget"],
                               report and report["total_tokens"], report and report["requests"], report and report["termination"],
                               report and int(report["within_budget"]), int(p["scope"]["validated"]), counts["method"],
                               json.dumps(p), json.dumps(report), who["team"], who["app"], who["priority"]))
        return Response(stream(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/family")
    def family():
        b = request.get_json(force=True)
        g = P().guess_family((b.get("instruction") or "")[:12000], (b.get("context") or "")[:50000]) if (b.get("instruction") or "").strip() else None
        return jsonify(g or {})

    @app.get("/api/loop")
    def loop_status():
        st = loop.status(); led = loop.ledger()
        runs = loop.rows(limit=60)
        view = [dict(run_id=r["run_id"], created=r["created"], mode=r["mode"], controller=r["controller"], model=r["model"], family=r["family"],
                     family_source=r["family_source"], task_id=r["task_id"], preview=(json.loads(r["task_json"] or "{}").get("instruction") or "")[:120],
                     total_tokens=r["total_tokens"], termination=r["termination"], eligible=bool(r["eligible"]), reason=r["reason"], used_in=r["used_in"],
                     predicted=json.loads(r["prediction_json"] or "{}").get("point")) for r in runs]
        return jsonify(status=st, ledger=led[::-1], runs=view, correction=loop.correction(), active_card=dict(version=P().version, mae=P().card["pre_heldout_calibration"]["point"]["mae"],
                       precap=P().card.get("precap_heldout_calibration"), rows=P().card["rows"]))

    @app.post("/api/loop/retrain")
    def loop_retrain():
        try: return jsonify(loop.start_retrain(on_promote=reload_predictor))
        except ValueError as e: return jsonify(error=str(e)), 409

    @app.post("/api/loop/correct")
    def loop_correct():
        try:
            c = loop.fit_correction(); reload_predictor(); return jsonify(c)
        except ValueError as e: return jsonify(error=str(e)), 409

    @app.post("/api/loop/correction")
    def loop_correction_toggle():
        try:
            c = loop.set_correction(bool((request.get_json(force=True) or {}).get("enabled"))); reload_predictor(); return jsonify(c)
        except ValueError as e: return jsonify(error=str(e)), 400

    @app.post("/api/loop/activate")
    def loop_activate():
        try:
            loop.set_active((request.get_json(force=True) or {}).get("version", "")); reload_predictor()
            return jsonify(version=P().version)
        except ValueError as e: return jsonify(error=str(e)), 400

    @app.get("/api/loop/export")
    def loop_export():
        rows = loop.rows()
        body = "".join(json.dumps({k: (json.loads(v) if k.endswith("_json") and v else v) for k, v in r.items()}) + "\n" for r in rows)
        return Response(body, mimetype="application/x-ndjson", headers={"Content-Disposition": "attachment; filename=truecost_captured_runs.jsonl"})

    @app.get("/api/usage")
    def usage():
        return jsonify(meter.usage())

    @app.get("/api/schedule")
    def schedule_results():
        r = art_json("schedule_results.json")
        return (jsonify(r), 200) if r else (jsonify(error="No schedule_results.json; run analysis_sched_v1/run_sched.py"), 404)

    @app.post("/api/schedule")
    def schedule_live():
        """Small live simulation (3 seeds, 2,000 jobs) for the sliders; the saved study uses 5 seeds and 4,000 jobs."""
        if not pool: return jsonify(error="No schedule_pool.json"), 404
        b = request.get_json(force=True) or {}
        try:
            gpus = int(b.get("gpus", 4)); load = float(b.get("load", 0.85)); share = float(b.get("critical_share", 0.2))
            if not (1 <= gpus <= 32 and 0.3 <= load <= 0.98 and 0.0 <= share <= 0.9): raise ValueError
        except (TypeError, ValueError):
            return jsonify(error="gpus 1-32, load 0.30-0.98, critical_share 0-0.9"), 400
        return jsonify(gpus=gpus, load=load, critical_share=share, n_jobs=2000, seeds=[440, 441, 442],
                       results=sched.compare(pool, gpus, load, share, n_jobs=2000, seeds=(440, 441, 442)))

    @app.get("/api/routing")
    def routing_results():
        r = art_json("routing_results.json")
        return (jsonify(r), 200) if r else (jsonify(error="No routing_results.json; run analysis_route_v1/run_route.py"), 404)

    @app.get("/api/planner")
    def planner():
        """Measured per-model throughput on ROAR (single stream, one attempt per GPU) from the replay pool."""
        if not pool: return jsonify(error="No schedule_pool.json"), 404
        out = {}
        for m in sorted({j["model"] for j in pool}):
            js = [j for j in pool if j["model"] == m]; sec = sum(j["seconds"] for j in js); tok = sum(j["actual"] for j in js)
            out[m] = dict(runs=len(js), mean_seconds=round(sec / len(js), 2), mean_tokens=round(tok / len(js)), tokens_per_second=round(tok / sec, 1))
        return jsonify(models=out, source="schedule_pool.json (900 calibration-partition attempts, seed 440, measured wall seconds on ROAR)")

    @app.get("/api/history")
    def history():
        with sqlite3.connect(db_path) as c:
            c.row_factory = sqlite3.Row
            rows = [dict(r) for r in c.execute("SELECT id,created,mode,controller,model,task_id,family,predicted,budget,actual,requests,"
                                                "termination,within_budget,validated,count_method FROM runs ORDER BY created DESC LIMIT 50")]
        return jsonify(rows)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts"); ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    create_app(a.artifacts, a.ollama).run(host="127.0.0.1", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
