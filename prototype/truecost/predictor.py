"""Load frozen artifacts and produce pre-execution budgets and staged updates.

Artifacts live in `artifacts/` (the base model) or in `artifacts/versions/<id>/` once the training loop has promoted a
retrained model; `artifacts/current.json` names the active version. Feature lists come from the artifact itself, so an
older version keeps working after the feature code grows.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from .features import pre_row, prefix_row
from .tasks import FAMILIES


def active_dir(artifacts):
    p = os.path.join(artifacts, "current.json")
    if os.path.exists(p):
        v = json.load(open(p)).get("version")
        if v and v != "base":
            d = os.path.join(artifacts, "versions", v)
            if os.path.exists(os.path.join(d, "models.joblib")):
                return d, v
    return artifacts, "base"


class Predictor:
    def __init__(self, artifacts="artifacts", version=None):
        self.root = artifacts
        if version is None:
            self.dir, self.version = active_dir(artifacts)
        else:  # score a specific version (used by the promotion gate)
            self.dir, self.version = (artifacts if version == "base" else os.path.join(artifacts, "versions", version)), version
        m = joblib.load(os.path.join(self.dir, "models.joblib"))
        self.pre, self.staged, self.cap, self.precap = m["pre"], m["staged"], m["cap"], m.get("precap")
        self.cal = json.load(open(os.path.join(self.dir, "calibration.json")))
        self.card = json.load(open(os.path.join(self.dir, "model_card.json")))
        self.stage_factor = {int(k): v for k, v in self.cal["stage_factor"].items()}
        self.features_pre, self.features_staged = self.cal["features_pre"], self.cal["features_staged"]
        fc = os.path.join(artifacts, "family_clf.joblib")
        self.family_clf = joblib.load(fc) if os.path.exists(fc) else None
        lc = os.path.join(artifacts, "local_correction.json")
        c = json.load(open(lc)) if os.path.exists(lc) else None
        # applies only to the campaign model version it was fitted on
        self.correction = c if c and c.get("active") and c.get("base_version") == self.version else None
        fm = os.path.join(artifacts, "family_clf.json")
        self.family_meta = json.load(open(fm)) if os.path.exists(fm) else {}

    def _frame(self, rows, cols):
        df = pd.DataFrame(rows)[cols]
        for c, levels in [("family", self.cal["families"]), ("source_id", self.cal["sources"]), ("model", self.cal["models"])]:
            df[c] = pd.Categorical(df[c], categories=levels)
        return df

    def point_many(self, feature_rows):
        """Point forecasts for stored feature rows (the exact rows used at prediction time)."""
        return np.expm1(self.pre.predict(self._frame(feature_rows, self.features_pre)))

    def guess_family(self, instruction, context=""):
        """Most likely family for a typed task, with its probability. None when no classifier is installed."""
        if self.family_clf is None:
            return None
        from .train import adjust_family_probs, family_text
        task = dict(instruction=instruction, context=context)
        probs = self.family_clf.predict_proba([family_text(task)])[0]
        if self.family_meta.get("use_structure") and self.family_meta.get("structure"):
            probs = adjust_family_probs([probs], list(self.family_clf.classes_), self.family_meta["structure"], [task])[0]
        order = np.argsort(probs)[::-1]
        classes = list(self.family_clf.classes_)
        return dict(family=classes[order[0]], confidence=round(float(probs[order[0]]), 3),
                    alternatives=[dict(family=classes[i], confidence=round(float(probs[i]), 3)) for i in order[1:3]])

    def scope(self, task, model, counts, controller):
        notes, ok = [], True
        if model not in self.cal["models"]:
            ok = False; notes.append(f"Model {model} was not in the campaign; only qwen2.5-coder 7b/14b are validated.")
        if counts["size_band"] == "rejected":
            ok = False; notes.append("Prompt plus context exceeds the 8,192-token admission limit.")
        s = self.cal["scope"].get(task["family"], {})
        lo, hi = s.get("initial_tokens", [0, 10 ** 9])
        if not lo <= counts["initial"] <= hi:
            notes.append(f"Initial prompt ({counts['initial']} tokens) is outside the training range for {task['family']} ({lo}-{hi}).")
        if counts["size_band"] not in s.get("size_bands", [counts["size_band"]]):
            notes.append(f"Size band {counts['size_band']} never occurred for {task['family']} in training.")
        if task["source_id"] not in s.get("sources", [task["source_id"]]):
            notes.append(f"Source {task['source_id']} never occurred for {task['family']} in training.")
        if counts["method"] == "estimate":
            notes.append("Token counts are estimated from text length (no tokenizer file or probe).")
        if task["family"] == "coding" and not task.get("tests"):
            notes.append("Coding task without tests: the agent cannot run tests, which campaign coding runs always did.")
        if task.get("family_source") == "auto":
            notes.append(f"Family was detected automatically ({task['family']}, {task.get('family_confidence', 0):.0%} confidence).")
        if controller != "v1":
            notes.append("Fixed controller: budget is calibrated on V1 runs and is NOT validated for this controller.")
        validated = ok and controller == "v1" and len(notes) == 0
        return dict(in_scope=ok, validated=validated, notes=notes)

    def predict(self, task, model, counts, controller="v1"):
        row = pre_row(task, model, counts["initial"], counts["size_band"] if counts["size_band"] != "rejected" else "4097-8192")
        X = self._frame([row], self.features_pre)
        point = float(np.expm1(self.pre.predict(X)[0]))
        fam_f = self.cal["family_factor"].get(task["family"], self.cal["global_factor"])
        factor = max(self.cal["global_factor"], fam_f)
        cap_risk = round(float(self.precap.predict_proba(X)[0, 1]), 3) if self.precap is not None else None
        campaign_point, campaign_budget = round(point), int(np.ceil(point * factor))
        budget, local = campaign_budget, None
        if self.correction is not None:
            fam = self.correction["families"].get(task["family"])
            log_c = fam["log"] if fam else self.correction["global_log"]
            point = point * float(np.exp(log_c))
            budget = max(campaign_budget, int(np.ceil(point * factor)))  # may raise the validated budget, never lower it
            local = dict(version=self.correction["version"], factor=round(float(np.exp(log_c)), 3), runs=self.correction["runs"],
                         family_runs=fam["runs"] if fam else 0)
        return dict(point=round(point), budget=budget, factor=round(factor, 3), campaign_point=campaign_point, campaign_budget=campaign_budget,
                    local_correction=local,
                    global_factor=round(self.cal["global_factor"], 3), family_factor=round(fam_f, 3), cap_risk=cap_risk,
                    family=task["family"], family_source=task.get("family_source", "given"), family_confidence=task.get("family_confidence"),
                    model_version=self.version, features=row, scope=self.scope(task, model, counts, controller), counts=counts)

    def update(self, task, model, counts, ledger, budget):
        """After request k (run still going): remaining-token forecast, stage budget and cap risk."""
        k = len(ledger)
        if k > 5:
            return None
        row = pre_row(task, model, counts["initial"], counts["size_band"] if counts["size_band"] != "rejected" else "4097-8192")
        row.update(prefix_row(ledger))
        X = self._frame([row], self.features_staged)
        rem = float(np.expm1(self.staged.predict(X)[0]))
        f = self.stage_factor.get(k, max(self.stage_factor.values()))
        rem_budget = float(np.expm1(np.log1p(rem) + np.log(f)))
        used = row["C"]; p_cap = float(self.cap.predict_proba(X)[0, 1])
        return dict(k=k, used=used, remaining=round(rem), projected_total=round(used + rem), remaining_budget=int(np.ceil(rem_budget)),
                    projected_upper=int(np.ceil(used + rem_budget)), cap_risk=round(p_cap, 3),
                    alert=bool(used + rem_budget > budget), stage_factor=round(f, 3))
