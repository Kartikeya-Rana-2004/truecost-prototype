"""Train and freeze the prototype's predictor artifacts from the audited campaign export.

  python -m truecost.train --runs audited_visible_runs.csv --tasks tasks.json --requests requests.csv --out artifacts

Design (fixed before running):
  * Point model: HistGradientBoosting (absolute-error loss, POINT_HP) on log1p(total tokens), pre-execution features
    (features.PRE), fit on the training partition.
  * Budget: split-conformal on the held-out calibration partition (450 task groups). Score = max over a group's runs
    of log(actual) - log(predicted); factor = exp(q), q = ceil((n+1)*0.9)-th smallest score. The shipped budget uses
    max(global factor, family factor), so no family gets a smaller factor than the global one.
  * Staged model: same learner on log1p(remaining tokens) with prefix features, fit on training requests; per-stage
    factors from the calibration partition. Cap-risk classifier on the same features.
  * Honest estimates: five-fold grouped cross-conformal on training (coverage of both budget rules), and a
    held-out check on the calibration partition using factors computed from training out-of-fold residuals.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import time
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .features import BANDS, CATEGORICAL, PRE, STAGED, prefix_row, text_descriptors
from .tasks import FAMILIES, SOURCES, normalize

HP = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=440, categorical_features="from_dtype")
# Point model: absolute-error loss on log1p(tokens) predicts the conditional median, which minimises MAE. Chosen by grouped
# 5-fold CV on training only (ui_design_v4/forecast_chat/cv3.py, cv4.py): MAE 397.0 -> 348.8, same budget coverage.
POINT_HP = dict(HP, loss="absolute_error")
MODELS = ["qwen2.5-coder:14b", "qwen2.5-coder:7b"]
ALPHA = 0.10


def cats(df):
    df = df.copy()
    for c, levels in [("family", FAMILIES), ("source_id", SOURCES), ("model", MODELS)]:
        df[c] = pd.Categorical(df[c], categories=levels)
    return df


def conf_q(scores):
    s = np.sort(np.asarray(scores)); n = len(s)
    return float(s[min(int(np.ceil((n + 1) * (1 - ALPHA))), n) - 1])


def factors(df, pred_col):
    """Global and per-family conformal factors from group-max log residuals."""
    r = np.log(df.total_tokens) - np.log(np.maximum(df[pred_col], 1))
    g = pd.DataFrame(dict(group_id=df.group_id, family=df.family.astype(str), s=r)).groupby("group_id").agg(s=("s", "max"), family=("family", "first"))
    glob_f = float(np.exp(conf_q(g.s)))
    fam = {f: float(np.exp(conf_q(x.s))) for f, x in g.groupby("family")}
    return glob_f, fam


def budget(df, pred_col, glob_f, fam, rule):
    f = df.family.astype(str).map(lambda x: max(glob_f, fam.get(x, glob_f)) if rule == "max" else glob_f)
    return df[pred_col] * f.astype(float)


def coverage(df, u):
    c = df.total_tokens <= u
    return dict(runs=int(len(df)), run_cov=round(float(c.mean()), 4), group_cov=round(float(c.groupby(df.group_id).all().mean()), 4),
                mean_budget=round(float(u.mean()), 1),
                worst_family=min(((f, round(float(x.mean()), 3)) for f, x in c.groupby(df.family.astype(str))), key=lambda z: z[1]),
                by_family={f: round(float(x.mean()), 3) for f, x in c.groupby(df.family.astype(str))},
                cap_cov=round(float(c[df.termination == "request_limit"].mean()), 3))


def point(df, col):
    e = df[col] - df.total_tokens
    return dict(mae=round(float(e.abs().mean()), 1), rmse=round(float(np.sqrt((e ** 2).mean())), 1), bias=round(float(e.mean()), 1),
                by_model={m: round(float(x.abs().mean()), 1) for m, x in e.groupby(df.model.astype(str))})


def captured_frames(captured):
    """Rows for locally captured runs. Uses the feature row stored at prediction time (train/serve parity)."""
    rows, srows = [], []
    for c in captured:
        f = c["features"]
        rows.append(dict(run_id=c["run_id"], task_id=c["task_id"], group_id=c["group_id"], partition="training", family=f["family"],
                         source_id=f["source_id"], model=f["model"], termination=c["termination"], total_tokens=c["total_tokens"],
                         **{k: f[k] for k in PRE if k not in ("family", "source_id", "model")}))
        led = c["ledger"]; n = len(led)
        for k in range(1, min(n, 5) + 1):
            if n > k:
                srows.append(dict(run_id=c["run_id"], **prefix_row(led[:k])))
    return rows, srows


def build_frames(runs_csv, tasks_json, requests_csv, captured=None):
    V = pd.read_csv(runs_csv)
    tasks = {t["task_id"]: normalize(t) for t in json.load(open(tasks_json))}
    rows = []
    for r in V.itertuples():
        t = tasks[r.task_id]; d = text_descriptors(t)
        rows.append(dict(run_id=r.run_id, task_id=r.task_id, group_id=r.group_id, partition=r.partition, family=r.family, source_id=r.source_id,
                         model=r.model, termination=r.termination, total_tokens=r.total_tokens, size_band_ord=BANDS.index(r.size_band),
                         initial_input_tokens=r.initial_input_tokens, **d))
    crow, csrow = captured_frames(captured or [])
    D = cats(pd.DataFrame(rows + crow))
    R = pd.read_csv(requests_csv); R = R[R.run_id.isin(D.run_id)].sort_values(["run_id", "k"])
    srows = []
    for rid, g in R.groupby("run_id"):
        led = [dict(input_tokens=int(a), output_tokens=int(b)) for a, b in zip(g.inp, g.out)]
        n = len(led)
        for k in range(1, min(n, 5) + 1):
            if n > k:  # forecast only while the run is still going
                srows.append(dict(run_id=rid, **prefix_row(led[:k])))
    S = pd.DataFrame(srows + csrow).merge(D, on="run_id")
    S["remaining"] = S.total_tokens - S.C
    return D, cats(S)


def fit_family_classifier(runs_csv, tasks_json, out):
    """Task-family classifier for custom tasks typed without a family. Fit on training tasks, scored on calibration tasks."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    part = dict(pd.read_csv(runs_csv, usecols=["task_id", "partition"]).drop_duplicates().values)
    tasks = [normalize(t) for t in json.load(open(tasks_json))]
    split = lambda name: [t for t in tasks if part.get(t["task_id"]) == name]
    X = lambda ts: [family_text(t) for t in ts]
    clf = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
                        LogisticRegression(max_iter=2000, C=8))
    tr, ca = split("training"), split("calibration")
    clf.fit(X(tr), [t["family"] for t in tr])
    structure = family_structure(tr, list(clf.classes_))
    truth = np.array([t["family"] for t in ca])
    raw = float(np.mean(np.array(clf.predict(X(ca))) == truth))
    adj_p = adjust_family_probs(clf.predict_proba(X(ca)), list(clf.classes_), structure, ca)
    adj = float(np.mean(np.array(clf.classes_)[adj_p.argmax(1)] == truth))
    joblib.dump(clf, os.path.join(out, "family_clf.joblib"))
    meta = dict(heldout_accuracy=round(max(raw, adj), 4), heldout_accuracy_text_only=round(raw, 4), heldout_accuracy_structure=round(adj, 4),
                use_structure=adj >= raw, structure=structure, training_tasks=len(tr), calibration_tasks=len(ca), sklearn=sklearn.__version__)
    json.dump(meta, open(os.path.join(out, "family_clf.json"), "w"), indent=2)
    return meta


DIGIT = re.compile(r"\d")


def family_structure(tasks, classes, a=1.0):
    """Per family: smoothed P(has context) and P(instruction has a digit), from training tasks only.
    Campaign families are structural: grounded_qa, extraction, summarization and tabular always carry context,
    the others never do, and 98% of math tasks contain a number."""
    out = {}
    for f in classes:
        x = [t for t in tasks if t["family"] == f]; n = len(x)
        c = sum(bool(t.get("context")) for t in x); d = sum(bool(DIGIT.search(t["instruction"])) for t in x)
        out[f] = [round((c + a) / (n + 2 * a), 6), round((d + a) / (n + 2 * a), 6)]
    return out


def adjust_family_probs(P, classes, structure, tasks):
    """Down-weight "math" for instructions without a digit (98% of campaign math tasks contain one), then renormalise.
    Chosen by training cross-validation as the change aimed at the costly error: a plain question labelled math gets a
    looping, cap-hitting forecast. Other families are left to the text classifier."""
    P = np.array(P, dtype=float)
    if "math" not in classes:
        return P
    k = classes.index("math"); pd = structure["math"][1]
    for r, t in enumerate(tasks):
        hd = bool(DIGIT.search(t["instruction"]))
        P[r, k] *= (pd if hd else 1 - pd) / max(pd, 1 - pd)
    return P / P.sum(1, keepdims=True)


def family_text(task):
    return task["instruction"] + (" [CTX] " if task.get("context") else " [NOCTX] ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--tasks", required=True); ap.add_argument("--requests", required=True)
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    card = fit_all(a.runs, a.tasks, a.requests, a.out)
    card["family_classifier"] = fit_family_classifier(a.runs, a.tasks, a.out)
    json.dump(card, open(os.path.join(a.out, "model_card.json"), "w"), indent=2)
    print(json.dumps(card, indent=1))


def fit_all(runs_csv, tasks_json, requests_csv, out, captured=None, version="base"):
    """Train, calibrate and write models.joblib, calibration.json and model_card.json into `out`. Returns the card."""
    os.makedirs(out, exist_ok=True); t0 = time.time()
    a = SimpleNamespace(runs=runs_csv, tasks=tasks_json, requests=requests_csv, out=out)
    captured = captured or []
    D, S = build_frames(a.runs, a.tasks, a.requests, captured)
    tr, ca = D[D.partition == "training"].reset_index(drop=True), D[D.partition == "calibration"].reset_index(drop=True)
    Str, Sca = S[S.partition == "training"].reset_index(drop=True), S[S.partition == "calibration"].reset_index(drop=True)
    gidx = {g: i for i, g in enumerate(sorted(tr.group_id.unique()))}
    folds = list(GroupKFold(n_splits=5).split(tr, groups=tr.group_id.map(gidx)))
    card = dict(created_unix=int(t0), python=platform.python_version(), sklearn=sklearn.__version__, alpha=ALPHA, hyperparameters={k: v for k, v in HP.items()}, point_hyperparameters=dict(POINT_HP),
                data_sha256={os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (a.runs, a.tasks, a.requests)},
                rows=dict(training=len(tr), calibration=len(ca), training_groups=int(tr.group_id.nunique()), calibration_groups=int(ca.group_id.nunique()),
                          local_training=len(captured)), version=version)

    # ---- pre-execution point model: OOF on training for honest estimates
    tr["oof"] = 0.0
    for k, (i, j) in enumerate(folds):
        m = HistGradientBoostingRegressor(**POINT_HP).fit(tr.loc[i, PRE], np.log1p(tr.loc[i, "total_tokens"]))
        tr.loc[j, "oof"] = np.expm1(m.predict(tr.loc[j, PRE]))
    tr["fold"] = 0
    for k, (i, j) in enumerate(folds): tr.loc[j, "fold"] = k
    cv = dict(point=point(tr, "oof"))
    for rule in ("global", "max"):  # cross-conformal: factors from the other four folds
        u = pd.Series(0.0, index=tr.index)
        for k in range(5):
            gf, ff = factors(tr[tr.fold != k], "oof"); m = tr.fold == k
            u[m] = budget(tr[m], "oof", gf, ff, rule)
        cv[f"budget_{rule}"] = coverage(tr, u)
    pre = HistGradientBoostingRegressor(**POINT_HP).fit(tr[PRE], np.log1p(tr.total_tokens))
    ca["pred"] = np.expm1(pre.predict(ca[PRE]))
    gf_oof, ff_oof = factors(tr, "oof")  # training-OOF factors: honest held-out check
    held = dict(point=point(ca, "pred"),
                budget_global_trainfactor=coverage(ca, budget(ca, "pred", gf_oof, ff_oof, "global")),
                budget_max_trainfactor=coverage(ca, budget(ca, "pred", gf_oof, ff_oof, "max")))
    gf, ff = factors(ca, "pred")  # shipped: split conformal on calibration partition
    card.update(pre_cv_training=cv, pre_heldout_calibration=held,
                shipped_budget=dict(rule="max(global, family)", global_factor=round(gf, 4), family_factor={k: round(v, 4) for k, v in ff.items()},
                                    calibration_groups=int(ca.group_id.nunique())))

    # ---- staged remaining-token model
    Str["oof"] = 0.0
    sfold = Str.group_id.map(dict(zip(tr.group_id, tr.fold)))
    for k in range(5):
        i, j = sfold != k, sfold == k
        m = HistGradientBoostingRegressor(**HP).fit(Str.loc[i, STAGED], np.log1p(Str.loc[i, "remaining"]))
        Str.loc[j, "oof"] = np.expm1(m.predict(Str.loc[j, STAGED]))
    staged = HistGradientBoostingRegressor(**HP).fit(Str[STAGED], np.log1p(Str.remaining))
    capclf = HistGradientBoostingClassifier(**HP).fit(Str[STAGED], Str.termination == "request_limit")
    Sca["pred"] = np.expm1(staged.predict(Sca[STAGED]))
    def stage_factor(df, col):
        r = np.log1p(df.remaining) - np.log1p(df[col])
        return float(np.exp(conf_q(r.groupby(df.group_id).max())))
    stage_ship, stage_eval = {}, {}
    for k in range(1, 6):
        trk, cak = Str[Str.k == k], Sca[Sca.k == k]
        if len(cak) == 0: continue
        f_oof = stage_factor(trk, "oof"); f_ship = stage_factor(cak, "pred")
        ub = np.expm1(np.log1p(cak.pred) + np.log(f_oof)); c = cak.remaining <= ub
        stage_ship[k] = round(f_ship, 4)
        stage_eval[k] = dict(runs=int(len(cak)), groups=int(cak.group_id.nunique()),
                             static_mae=round(float((np.maximum(cak.total_tokens * 0 + ca.set_index("run_id").pred.reindex(cak.run_id).values - cak.C, 0) - cak.remaining).abs().mean()), 1),
                             staged_mae=round(float((cak.pred - cak.remaining).abs().mean()), 1),
                             run_cov_trainfactor=round(float(c.mean()), 3), group_cov_trainfactor=round(float(c.groupby(cak.group_id).all().mean()), 3))
    card.update(staged_heldout_calibration=stage_eval, shipped_stage_factor=stage_ship)

    # ---- scope: ranges seen in training, per family
    scope = {f: dict(initial_tokens=[int(g.initial_input_tokens.min()), int(g.initial_input_tokens.max())],
                     context_chars=[int(g.context_chars.min()), int(g.context_chars.max())],
                     size_bands=sorted({BANDS[i] for i in g.size_band_ord.unique()}),
                     sources=sorted({str(s) for s in g.source_id.unique()}))
             for f, g in tr.groupby(tr.family.astype(str))}
    # ---- pre-run cap risk: P(run hits the six-request cap), from pre-execution features only
    from sklearn.metrics import brier_score_loss, roc_auc_score
    precap = HistGradientBoostingClassifier(**HP).fit(tr[PRE], tr.termination == "request_limit")
    yc = (ca.termination == "request_limit").values; pc = precap.predict_proba(ca[PRE])[:, 1]
    card["precap_heldout_calibration"] = dict(auc=round(float(roc_auc_score(yc, pc)), 4), brier=round(float(brier_score_loss(yc, pc)), 4),
                                              base_brier=round(float(brier_score_loss(yc, np.full(len(yc), yc.mean()))), 4), cap_rate=round(float(yc.mean()), 4))
    joblib.dump(dict(pre=pre, staged=staged, cap=capclf, precap=precap), os.path.join(a.out, "models.joblib"))
    json.dump(dict(global_factor=gf, family_factor=ff, stage_factor=stage_ship, scope=scope, features_pre=PRE, features_staged=STAGED,
                   models=MODELS, families=FAMILIES, sources=SOURCES), open(os.path.join(a.out, "calibration.json"), "w"), indent=2)
    card["models_sha256"] = hashlib.sha256(open(os.path.join(a.out, "models.joblib"), "rb").read()).hexdigest()
    card["train_seconds"] = round(time.time() - t0, 1)
    json.dump(card, open(os.path.join(a.out, "model_card.json"), "w"), indent=2)
    return card


if __name__ == "__main__":
    main()
