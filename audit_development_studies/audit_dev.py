"""Audit development studies: 40-group prospective assessment, 51-task provisional cohort, schema / math-check / natural-math repeats."""
import sqlite3, pandas as pd, json, glob, numpy as np, os
EV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evidence")
OUT = os.path.dirname(os.path.abspath(__file__))
def load(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(EV, pat))):
        con = sqlite3.connect(f); p = pd.read_sql("select * from predictions", con); c = pd.read_sql("select * from completions", con)
        P = pd.json_normalize([json.loads(x) for x in p.payload]); P["prediction_id"] = p.prediction_id; P["created_at"] = p.created_at
        C = pd.json_normalize([json.loads(x) for x in c.payload]); C["prediction_id"] = c.prediction_id; C["recorded_at"] = c.recorded_at
        m = P.merge(C, on="prediction_id", how="left"); m["seed"] = int(f.split("-s")[-1].split(".")[0]); out.append(m)
    return pd.concat(out, ignore_index=True)
def summ(d):
    ok = d[d.telemetry_complete == True]; e = ok.predicted_total_tokens - ok.total_tokens; cov = ok.total_tokens <= ok.upper_budget
    pv = ok.pivot_table(index=["task_id", "model"], columns="seed", values="total_tokens")
    top = ok.loc[ok.total_tokens.idxmax()]; ex = ok[ok.group_id != top.group_id]
    return dict(runs=len(d), complete=len(ok), groups=int(d.group_id.nunique()),
        status=d.status.value_counts().to_dict(), family=d["pre_task.family"].value_counts().to_dict(),
        prediction_before_completion=bool((pd.to_datetime(ok.created_at) < pd.to_datetime(ok.recorded_at)).all()),
        mae=float(e.abs().mean()), medae=float(e.abs().median()), bias=float(e.mean()), rmse=float(np.sqrt((e**2).mean())),
        mae_by_model=ok.assign(a=e.abs()).groupby("model").a.mean().round(1).to_dict(),
        budget_run_cov=float(cov.mean()), budget_group_cov=float(cov.groupby(ok.group_id).all().mean()),
        uncovered_runs=ok[~cov][["task_id", "model", "seed", "total_tokens", "upper_budget"]].to_dict("records"),
        mean_budget=float(ok.upper_budget.mean()), mean_actual=float(ok.total_tokens.mean()),
        largest_run=dict(task=top.task_id, model=top.model, actual=int(top.total_tokens), predicted=float(top.predicted_total_tokens)),
        mae_excluding_largest_group=float((ex.predicted_total_tokens - ex.total_tokens).abs().mean()),
        seed_identical_share=float((pv.iloc[:, 0] == pv.iloc[:, 1]).mean()) if pv.shape[1] == 2 else None)
res = {"assessment40": summ(load("TrueCost_40_Assessment_Results/assessment-*.sqlite")),
       "provisional51": summ(load("TrueCost_51_Smoke_Results/provisional51-*.sqlite"))}
s51 = load("TrueCost_51_Smoke_Results/provisional51-*.sqlite").set_index("run_id")
rows = []
for d in sorted(glob.glob(os.path.join(EV, "TrueCost_Controller_Schema_Experiment/live-job-*"))):
    st = json.load(open(d + "/study.json")); r = json.load(open(glob.glob(d + "/evidence/*/runs/*/report.json")[0]))
    b = s51.loc[st["source_run_id"]] if st["source_run_id"] in s51.index else None
    rows.append(dict(job=os.path.basename(d).split("-")[-1], task=r["task_id"], family=r["family"], variant=r["controller_version"],
        tokens=r["total_tokens"], requests=r["requests"], termination=r["termination"], quality=r.get("quality_check_passed"),
        v1_tokens=None if b is None else int(b.total_tokens), v1_requests=None if b is None else int(b.requests),
        v1_termination=None if b is None else b.status, v1_quality=None if b is None else b.task_success))
sc = pd.DataFrame(rows); sc.to_csv(os.path.join(OUT, "schema_math_runs.csv"), index=False)
tgt = sc[sc.v1_tokens.notna()]
for v, g in tgt.groupby("variant"):
    res[f"targeted_{v}"] = dict(n=len(g), v1_tokens_total=int(g.v1_tokens.sum()), new_tokens_total=int(g.tokens.sum()),
        median_change=float((g.tokens - g.v1_tokens).median()), v1_quality_true=int((g.v1_quality == True).sum()),
        new_quality_true=int((g.quality == True).sum()), v1_request_limit=int((g.v1_termination == "step_limit").sum()),
        new_request_limit=int((g.termination == "request_limit").sum()), tasks=g.task.tolist())
nm = sc[sc.variant.str.startswith("natural-math")].assign(arm=lambda x: x.variant.str.extract(r"natural-math-(\w+?)-experimental")[0])
p = nm.pivot_table(index="task", columns="arm", values="tokens"); q = nm.pivot_table(index="task", columns="arm", values="quality", aggfunc="first")
diff = p.math_check - p.schema_only
res["natural_math_paired"] = dict(tasks=len(p), schema_only_quality_true=int(q.schema_only.astype(bool).sum()), math_check_quality_true=int(q.math_check.astype(bool).sum()),
    quality_identical_all=bool((q.schema_only == q.math_check).all()), mean_token_change=float(diff.mean()), median_token_change=float(diff.median()),
    min_change=float(diff.min()), max_change=float(diff.max()))
json.dump(res, open(os.path.join(OUT, "development_studies.json"), "w"), indent=2, default=str)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("uncovered_runs", "tasks", "family")} for k, v in res.items()}, indent=1, default=str))
print(res["assessment40"]["uncovered_runs"], res["provisional51"]["uncovered_runs"])
