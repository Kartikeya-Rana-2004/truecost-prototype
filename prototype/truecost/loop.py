"""Training loop: capture every run with its full properties, then retrain, gate and promote.

Data contract for captured runs (table `captured` in artifacts/runs.sqlite)
  grain        one row per agent attempt (run id)
  stored       task text (instruction, context, tests, reference), family and how it was chosen, model, controller,
               mode, token-count method and counts, the exact feature row used at prediction time, the forecast,
               the per-request ledger, total tokens, termination, quality and answer
  label        total_tokens (input + output over all requests), known when the run ends
  eligible     live runs of the V1 controller on a campaign model, with complete telemetry, on tasks outside the
               450-task calibration set (those stay held out for the promotion gate), whose family was given or
               detected with at least 70% confidence. Replay runs repeat campaign
               data and are never added again. Fixed-controller runs are stored but not used for the V1 model.
               Runs ended by the stop-at-budget guard are truncated and never eligible.
  grouping     group_id = hash of the task text, so repeats of one task stay in one cross-validation fold

Promotion gate (fails closed): the candidate is scored on the same campaign calibration partition as the active model.
It is promoted only if every gate passes; otherwise it is kept on disk as rejected and the active model is unchanged.
Every attempt is appended to artifacts/loop_ledger.jsonl. Rollback switches artifacts/current.json to any earlier
promoted version without retraining.
"""
import hashlib
import json
import os
import sqlite3
import threading
import time

CAMPAIGN_MODELS = ("qwen2.5-coder:7b", "qwen2.5-coder:14b")
# Local correction: the campaign model stays frozen; a per-family log-ratio learned from local runs adjusts it.
CORR_MIN_RUNS, CORR_MIN_GROUPS, CORR_SHRINK = 5, 3, 5.0
MIN_NEW_RUNS = 3
AUTO_FAMILY_MIN = 0.7  # auto-detected families below this confidence are not trusted as training labels
# Strict gate: the candidate may not be worse than the active model on the campaign held-out partition (no tolerance),
# and once enough local runs exist it must beat the active model on local runs it never trained on.
GATES = dict(mae_max_ratio=1.0, run_cov_min=0.90, group_cov_min=0.90, precap_auc_drop_max=0.0, local_min_runs=20, local_holdout_every=5)
COLUMNS = ("run_id", "created", "mode", "controller", "model", "task_id", "family", "family_source", "group_id", "task_json", "counts_json",
           "features_json", "prediction_json", "ledger_json", "total_tokens", "requests", "termination", "quality_json", "answer",
           "wall_seconds", "model_version", "eligible", "reason", "used_in")
SCHEMA = ("CREATE TABLE IF NOT EXISTS captured (run_id TEXT PRIMARY KEY, created REAL, mode TEXT, controller TEXT, model TEXT,"
          " task_id TEXT, family TEXT, family_source TEXT, group_id TEXT, task_json TEXT, counts_json TEXT, features_json TEXT,"
          " prediction_json TEXT, ledger_json TEXT, total_tokens INTEGER, requests INTEGER, termination TEXT, quality_json TEXT,"
          " answer TEXT, wall_seconds REAL, model_version TEXT, eligible INTEGER, reason TEXT, used_in TEXT)")


def group_of(task):
    return "local:" + hashlib.sha256(((task.get("instruction") or "") + "\x00" + (task.get("context") or "")).encode()).hexdigest()[:24]


def eligibility(task, model, controller, mode, report, calibration_ids):
    if mode != "live":
        return False, "Replay repeats a campaign run that is already in the data"
    if controller != "v1":
        return False, "Fixed controller runs are not used to train the V1 model"
    if model not in CAMPAIGN_MODELS:
        return False, "Model is outside the campaign"
    if task.get("family_source") == "auto" and (task.get("family_confidence") or 0) < AUTO_FAMILY_MIN:
        return False, "Family was guessed with low confidence, so its label may be wrong"
    if task.get("task_id") in calibration_ids:
        return False, "Calibration task: kept held out for the promotion gate"
    if report and report.get("termination") == "stopped_at_budget":
        return False, "Stopped at the budget: the run is truncated, so its total is not a label"
    if not report or not report.get("telemetry_complete") or report.get("termination") not in ("completed", "request_limit"):
        return False, "Run did not finish with complete token counts"
    return True, ""


class Loop:
    def __init__(self, artifacts, db_path, data_paths, calibration_ids):
        self.artifacts, self.db_path, self.data = artifacts, db_path, data_paths
        self.calibration_ids = set(calibration_ids)
        self.lock = threading.Lock(); self.job = None
        os.makedirs(os.path.join(artifacts, "versions"), exist_ok=True)
        with sqlite3.connect(db_path) as c:
            c.execute(SCHEMA)

    # ---------- capture
    def capture(self, run_id, task, model, controller, mode, prediction, report):
        ok, reason = eligibility(task, model, controller, mode, report, self.calibration_ids)
        led = [dict(input_tokens=r["input_tokens"], output_tokens=r["output_tokens"], action=r.get("action")) for r in (report or {}).get("ledger", [])]
        quality = {k: v for k, v in (report or {}).items() if k.startswith("quality") or k.startswith("lenient")}
        task_keep = {k: task.get(k) for k in ("task_id", "family", "source_id", "instruction", "context", "tests", "public_tests", "reference",
                                              "family_source", "family_confidence")}
        pred = {k: v for k, v in prediction.items() if k not in ("features", "counts", "scope", "type", "run_id")}
        rep = report or {}
        row = (run_id, time.time(), mode, controller, model, task.get("task_id"), task["family"], task.get("family_source", "given"), group_of(task),
               json.dumps(task_keep), json.dumps(prediction.get("counts")), json.dumps(prediction.get("features")), json.dumps(pred),
               json.dumps(led), rep.get("total_tokens"), rep.get("requests"), rep.get("termination"), json.dumps(quality), rep.get("answer"),
               rep.get("wall_seconds"), prediction.get("model_version"), int(ok), reason, None)
        with self.lock, sqlite3.connect(self.db_path) as c:
            c.execute(f"INSERT OR REPLACE INTO captured ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})", row)
        return ok, reason

    def backfill_legacy(self):
        """Copy runs logged before the loop existed (table `runs`) into `captured`. Their feature row and ledger are
        complete; task text was not stored then, so those rows group by run id. Returns the number of rows added."""
        with sqlite3.connect(self.db_path) as c:
            have = {r[0] for r in c.execute("SELECT run_id FROM captured")}
            old = c.execute("SELECT id, created, mode, controller, model, task_id, family, prediction_json, report_json FROM runs").fetchall()
        added = 0
        for rid, created, mode, controller, model, task_id, family, pj, rj in old:
            if rid in have or not pj or not rj or rj == "null":
                continue
            p, r = json.loads(pj), json.loads(rj)
            if not isinstance(r, dict) or "total_tokens" not in r:
                continue
            task = dict(task_id=task_id, family=family, instruction=None, family_source="given")
            self.capture(rid, task, model, controller, mode, p, r)
            with self.lock, sqlite3.connect(self.db_path) as c:
                c.execute("UPDATE captured SET created=?, group_id=? WHERE run_id=?", (created, "legacy:" + rid, rid))
            added += 1
        return added

    def rows(self, where="1=1", args=(), limit=None):
        q = f"SELECT * FROM captured WHERE {where} ORDER BY created DESC" + (f" LIMIT {int(limit)}" if limit else "")
        with sqlite3.connect(self.db_path) as c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute(q, args)]

    @staticmethod
    def is_local_holdout(group_id):
        """Deterministic 1-in-5 split by task group, so a task never sits in both training and the local check."""
        return int(hashlib.sha256(group_id.encode()).hexdigest(), 16) % GATES["local_holdout_every"] == 0

    def split_rows(self):
        """(training rows, local holdout rows). The holdout only exists once there are enough local runs."""
        rows = self.training_rows()
        if len(rows) < GATES["local_min_runs"]:
            return rows, []
        hold = [r for r in rows if self.is_local_holdout(r["group_id"])]
        if not hold or len(hold) == len(rows):
            return rows, []
        return [r for r in rows if not self.is_local_holdout(r["group_id"])], hold

    def local_check(self, candidate_version, incumbent_version, hold):
        from .predictor import Predictor
        if not hold:
            return None
        y = [r["total_tokens"] for r in hold]; X = [r["features"] for r in hold]
        mae = lambda v: float(sum(abs(p - t) for p, t in zip(Predictor(self.artifacts, v).point_many(X), y)) / len(y))
        return dict(n=len(hold), candidate_mae=round(mae(candidate_version), 1), incumbent_mae=round(mae(incumbent_version), 1))

    def training_rows(self):
        out = []
        for r in self.rows("eligible=1 AND total_tokens IS NOT NULL"):
            led = json.loads(r["ledger_json"] or "[]"); f = json.loads(r["features_json"] or "null")
            if f and led:
                out.append(dict(run_id="local-" + r["run_id"], task_id=r["task_id"] or "custom", group_id=r["group_id"], termination=r["termination"],
                                total_tokens=int(r["total_tokens"]), features=f, ledger=led))
        return out

    # ---------- versions and ledger
    def ledger(self):
        p = os.path.join(self.artifacts, "loop_ledger.jsonl")
        return [json.loads(line) for line in open(p) if line.strip()] if os.path.exists(p) else []

    def _append_ledger(self, entry):
        with open(os.path.join(self.artifacts, "loop_ledger.jsonl"), "a") as f:
            f.write(json.dumps(entry) + "\n")

    def active_version(self):
        p = os.path.join(self.artifacts, "current.json")
        return json.load(open(p)).get("version", "base") if os.path.exists(p) else "base"

    def card(self, version):
        d = self.artifacts if version == "base" else os.path.join(self.artifacts, "versions", version)
        return json.load(open(os.path.join(d, "model_card.json")))

    def set_active(self, version):
        if version != "base":
            if not os.path.exists(os.path.join(self.artifacts, "versions", version, "models.joblib")):
                raise ValueError("Unknown model version")
            if not any(e.get("version") == version and e.get("decision") == "promoted" for e in self.ledger()):
                raise ValueError("Only versions that passed the promotion gate can be activated")
        tmp = os.path.join(self.artifacts, "current.json.tmp")
        with open(tmp, "w") as f:
            json.dump(dict(version=version, activated=time.time()), f)
        os.replace(tmp, os.path.join(self.artifacts, "current.json"))

    @staticmethod
    def gate(candidate, incumbent, local=None):
        """Return the failed gates (empty list = promote). A missing metric fails closed.
        `local` is None below GATES['local_min_runs'] local runs; otherwise the candidate must beat the incumbent on it."""
        try:
            cm, im = candidate["pre_heldout_calibration"]["point"]["mae"], incumbent["pre_heldout_calibration"]["point"]["mae"]
            cb = candidate["pre_heldout_calibration"]["budget_max_trainfactor"]
            cauc = candidate["precap_heldout_calibration"]["auc"]
            iauc = incumbent.get("precap_heldout_calibration", {}).get("auc", 0.0)
        except (KeyError, TypeError) as e:
            return [f"missing metric {e}"]
        fails = []
        if cm > im * GATES["mae_max_ratio"]:
            fails.append(f"Campaign held-out MAE {cm} is worse than the active model's {im}")
        if cb["run_cov"] < GATES["run_cov_min"]:
            fails.append(f"Run coverage {cb['run_cov']} is below {GATES['run_cov_min']}")
        if cb["group_cov"] < GATES["group_cov_min"]:
            fails.append(f"Task-group coverage {cb['group_cov']} is below {GATES['group_cov_min']}")
        if cauc < iauc - GATES["precap_auc_drop_max"]:
            fails.append(f"Cap-risk AUC {cauc} is below the active model's {iauc}")
        if local is not None:
            if local.get("candidate_mae") is None or local.get("incumbent_mae") is None:
                fails.append("missing local holdout metric")
            elif local["candidate_mae"] >= local["incumbent_mae"]:
                fails.append(f"On {local['n']} held-out local runs, MAE {local['candidate_mae']} does not beat the active model's {local['incumbent_mae']}")
        return fails

    # ---------- local correction (fast, synchronous)
    @staticmethod
    def shrunk_correction(rows, k=CORR_SHRINK):
        """rows: [(family, log_residual)]. Global mean shrunk toward 0, each family shrunk toward the global mean.
        Returns (global, {family: (n, raw mean, shrunk value)}). Small samples barely move the forecast."""
        if not rows:
            return 0.0, {}
        n = len(rows); g = sum(r for _, r in rows) / (n + k)
        fam = {}
        for f in sorted({f for f, _ in rows}):
            rs = [r for ff, r in rows if ff == f]; m = sum(rs) / len(rs)
            fam[f] = (len(rs), m, (len(rs) * m + k * g) / (len(rs) + k))
        return g, fam

    def correction_path(self):
        return os.path.join(self.artifacts, "local_correction.json")

    def correction(self):
        p = self.correction_path()
        return json.load(open(p)) if os.path.exists(p) else None

    def fit_correction(self):
        """Fit the correction on every eligible local run, judge it by leave-one-task-out, and switch it on only if it
        beats the uncorrected forecast there. Fails closed: too few runs or no gain leaves it off."""
        import math
        from .predictor import Predictor
        base_v = self.active_version(); P = Predictor(self.artifacts, base_v)
        rows = self.training_rows()
        if not rows:
            raise ValueError("No eligible local runs yet.")
        base = P.point_many([r["features"] for r in rows])
        data = [dict(family=r["features"]["family"], group=r["group_id"], y=float(r["total_tokens"]), b=float(max(bp, 1.0)),
                     res=math.log(max(r["total_tokens"], 1)) - math.log(max(bp, 1.0))) for r, bp in zip(rows, base)]
        groups = sorted({d["group"] for d in data})
        reasons = []
        if len(data) < CORR_MIN_RUNS:
            reasons.append(f"Needs at least {CORR_MIN_RUNS} eligible local runs; there are {len(data)}.")
        if len(groups) < CORR_MIN_GROUPS:
            reasons.append(f"Needs at least {CORR_MIN_GROUPS} different tasks; there are {len(groups)}.")
        err_base = err_corr = 0.0
        for g in groups:  # leave one task out
            train = [(d["family"], d["res"]) for d in data if d["group"] != g]
            glob, fam = self.shrunk_correction(train)
            for d in (x for x in data if x["group"] == g):
                c = fam[d["family"]][2] if d["family"] in fam else glob
                pc = d["b"] * math.exp(c)
                err_base += abs(d["b"] - d["y"]); err_corr += abs(pc - d["y"])
        n = len(data)
        loo_base, loo_corr = round(err_base / n, 1), round(err_corr / n, 1)
        if not reasons and loo_corr >= loo_base:
            reasons.append(f"Left-one-task-out MAE {loo_corr} does not beat the uncorrected {loo_base}.")
        glob, fam = self.shrunk_correction([(d["family"], d["res"]) for d in data])
        out = dict(version=time.strftime("c%Y%m%d-%H%M%S"), created=time.time(), base_version=base_v, runs=n, tasks=len(groups),
                   global_log=round(glob, 4), families={f: dict(runs=v[0], raw_log=round(v[1], 4), log=round(v[2], 4), factor=round(math.exp(v[2]), 3))
                                                         for f, v in fam.items()},
                   global_factor=round(math.exp(glob), 3), loo_mae_base=loo_base, loo_mae_corrected=loo_corr, active=not reasons, reasons=reasons)
        tmp = self.correction_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, self.correction_path())
        self._append_ledger(dict(kind="correction", version=out["version"], created=out["created"], parent=base_v, local_runs=n,
                                 loo_mae_base=loo_base, loo_mae_corrected=loo_corr, decision="promoted" if out["active"] else "rejected", reasons=reasons))
        return out

    def set_correction(self, enabled):
        c = self.correction()
        if not c:
            raise ValueError("No local correction has been fitted yet.")
        if enabled and c.get("reasons"):
            raise ValueError("This correction did not pass its check, so it cannot be switched on.")
        c["active"] = bool(enabled)
        with open(self.correction_path(), "w") as f:
            json.dump(c, f, indent=1)
        return c

    # ---------- retrain (background thread)
    def status(self):
        rows = self.rows()
        elig = [r for r in rows if r["eligible"] and r["total_tokens"] is not None]
        new = [r for r in elig if not r["used_in"]]
        return dict(captured=len(rows), eligible=len(elig), new_eligible=len(new), min_new=MIN_NEW_RUNS, active_version=self.active_version(),
                    job=self.job, gates=GATES)

    def start_retrain(self, on_promote=None, force=False):
        with self.lock:
            if self.job and self.job["state"] == "running":
                raise ValueError("A retrain is already running")
            new = len(self.rows("eligible=1 AND used_in IS NULL AND total_tokens IS NOT NULL"))
            if new < MIN_NEW_RUNS and not force:
                raise ValueError(f"Retraining needs at least {MIN_NEW_RUNS} new eligible runs; there are {new}.")
            self.job = dict(state="running", started=time.time(), step="Collecting runs")
        threading.Thread(target=self._retrain, args=(on_promote,), daemon=True).start()
        return self.job

    def _retrain(self, on_promote):
        from .train import fit_all
        vid = time.strftime("v%Y%m%d-%H%M%S")
        out = os.path.join(self.artifacts, "versions", vid)
        try:
            cap, hold = self.split_rows()
            self.job.update(step=f"Training on campaign runs plus {len(cap)} local runs" + (f", holding out {len(hold)}" if hold else ""),
                            local_runs=len(cap), version=vid)
            card = fit_all(self.data["runs"], self.data["tasks"], self.data["requests"], out, captured=cap, version=vid)
            inc_v = self.active_version(); inc = self.card(inc_v)
            self.job.update(step="Checking the promotion gate")
            local = self.local_check(vid, inc_v, hold)
            fails = self.gate(card, inc, local)
            b = card["pre_heldout_calibration"]["budget_max_trainfactor"]
            entry = dict(version=vid, created=time.time(), parent=inc_v, local_runs=len(cap), training_rows=card["rows"]["training"],
                         heldout_mae=card["pre_heldout_calibration"]["point"]["mae"], incumbent_mae=inc["pre_heldout_calibration"]["point"]["mae"],
                         run_cov=b["run_cov"], group_cov=b["group_cov"], precap_auc=card["precap_heldout_calibration"]["auc"],
                         local_check=local or dict(skipped=f"fewer than {GATES['local_min_runs']} local runs"),
                         decision="rejected" if fails else "promoted", reasons=fails, train_seconds=card.get("train_seconds"))
            self._append_ledger(entry)
            if not fails:
                self.set_active(vid)
                with self.lock, sqlite3.connect(self.db_path) as c:
                    c.executemany("UPDATE captured SET used_in=? WHERE run_id=? AND used_in IS NULL",
                                  [(vid, x["run_id"][len("local-"):]) for x in cap])
                    c.executemany("UPDATE captured SET used_in='holdout' WHERE run_id=? AND used_in IS NULL",
                                  [(x["run_id"][len("local-"):],) for x in hold])
                if on_promote:
                    on_promote()
            self.job.update(state="done", step="Promoted" if not fails else "Rejected by the promotion gate", result=entry, finished=time.time())
        except Exception as e:  # noqa: BLE001 - the ledger records any failure; the active model is untouched
            self._append_ledger(dict(version=vid, created=time.time(), decision="failed", reasons=[f"{type(e).__name__}: {e}"]))
            self.job.update(state="failed", step=f"{type(e).__name__}: {e}", finished=time.time())
