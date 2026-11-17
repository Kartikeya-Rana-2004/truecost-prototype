import json, hashlib, re, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
DATA = "../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv"
TASKS = "../evidence2/TrueCost_12000_Continuation_220/ml_feature_provenance/training_task_inputs.json"
HP = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=440, categorical_features="from_dtype")
BANDS = ["<=512", "513-2048", "2049-4096", "4097-8192"]; CATS = ["family", "source_id", "model"]
v = pd.read_csv(DATA); t = v[v.partition == "training"].reset_index(drop=True)
rows = []
for r in json.load(open(TASKS)):
    ins, ctx = r.get("instruction") or "", r.get("context") or ""
    tests = r.get("public_tests") or ""; tests = tests if isinstance(tests, str) else json.dumps(tests)
    allt = ins + "\n" + ctx + "\n" + tests
    rows.append(dict(task_id=r["task_id"], instruction_chars=len(ins), context_chars=len(ctx), instruction_words=len(ins.split()),
        context_words=len(ctx.split()), context_lines=len(ctx.splitlines()), tests_chars=len(tests), has_public_tests=int(bool(r.get("public_tests"))),
        digit_fraction=sum(c.isdigit() for c in allt) / max(len(allt), 1), number_count=len(re.findall(r"\d+(?:\.\d+)?", allt)),
        question_count=allt.count("?"), table_separators=allt.count("|"),
        code_markers=sum(allt.count(k) for k in ["def ", "return", "```", "import "]), log_total_chars=np.log1p(len(allt))))
D = pd.DataFrame(rows); TXT = [c for c in D.columns if c != "task_id"]
t = t.merge(D, on="task_id", how="left", validate="many_to_one"); assert t[TXT].notna().all().all() and len(t) == 8396
for c in CATS: t[c] = pd.Categorical(t[c])
t["size_band_ord"] = t.size_band.map({b: i for i, b in enumerate(BANDS)})
F1 = CATS + ["size_band_ord", "initial_input_tokens"]; F2 = F1 + TXT
grp = t.group_id.map({g: i for i, g in enumerate(sorted(t.group_id.unique()))})
folds = list(GroupKFold(n_splits=5).split(t, groups=grp))
def conf_q(s): s = np.sort(s); n = len(s); return float(s[min(int(np.ceil((n + 1) * .9)), n) - 1])
out = pd.DataFrame(index=t.index)
for name, F in [("F1", F1), ("F2", F2)]:
    m1 = np.zeros(len(t)); m2 = np.zeros(len(t)); fold = np.zeros(len(t), int)
    for k, (a, b) in enumerate(folds):
        A, B = t.iloc[a], t.iloc[b]
        m1[b] = np.expm1(HistGradientBoostingRegressor(**HP).fit(A[F], np.log1p(A.total_tokens)).predict(B[F]))
        m2[b] = HistGradientBoostingRegressor(loss="quantile", quantile=.9, **HP).fit(A[F], A.total_tokens).predict(B[F]); fold[b] = k
    out[f"{name}_m1"] = m1; out[f"{name}_m2"] = m2; out["fold"] = fold
    lr = np.log(t.total_tokens) - np.log(np.maximum(m1, 1)); gs = pd.DataFrame(dict(g=t.group_id, f=fold, s=lr)).groupby("g").agg(s=("s", "max"), f=("f", "first"))
    out[f"{name}_u"] = [m1[i] * np.exp(conf_q(gs[gs.f != fold[i]].s.values)) for i in range(len(t))]
    out[f"{name}_factor_by_fold"] = [np.exp(conf_q(gs[gs.f != fold[i]].s.values)) for i in range(len(t))]
t = pd.concat([t, out], axis=1); thr = t.total_tokens.quantile(.9)
def pm(d, p): e = d[p] - d.total_tokens; return dict(n=len(d), mae=float(e.abs().mean()), rmse=float(np.sqrt((e**2).mean())), bias=float(e.mean()))
def bm(d, u): c = d.total_tokens <= d[u]; return dict(run_cov=float(c.mean()), group_cov=float(c.groupby(d.group_id).all().mean()), mean_budget=float(d[u].mean()))
def block(d):
    r = {}
    for F in ["F1", "F2"]:
        tl = d[d.total_tokens >= thr]; cap = d[d.termination == "request_limit"]
        r[F] = dict(m1=pm(d, f"{F}_m1"), m2=pm(d, f"{F}_m2"), m1_tail=pm(tl, f"{F}_m1") if len(tl) else None,
            budget=bm(d, f"{F}_u"), budget_tail=bm(tl, f"{F}_u") if len(tl) else None, budget_cap=bm(cap, f"{F}_u") if len(cap) else None,
            m1_family_mae={str(k): round(float((g[f"{F}_m1"] - g.total_tokens).abs().mean()), 1) for k, g in d.groupby("family", observed=True)},
            budget_family_cov={str(k): round(float((g.total_tokens <= g[f"{F}_u"]).mean()), 3) for k, g in d.groupby("family", observed=True)})
    return r
B0 = t.groupby(["family", "model"], observed=True).total_tokens.transform("median")
res = dict(plan_sha256=hashlib.sha256(open("PLAN.md", "rb").read()).hexdigest(), tail_threshold=float(thr), text_features=TXT,
           all=block(t), excl_7b_math=block(t[~((t.family == "math") & (t.model == "qwen2.5-coder:7b"))]),
           b0_mae=float((B0 - t.total_tokens).abs().mean()))
json.dump(res, open("results_v2_cv.json", "w"), indent=2)
t.drop(columns=CATS).to_csv("oof_v2.csv", index=False)
for k in ["all", "excl_7b_math"]:
    for F in ["F1", "F2"]:
        r = res[k][F]; print(k, F, "MAE %.1f RMSE %.1f bias %.1f | tail MAE %.1f bias %.1f | cov run %.3f grp %.3f meanB %.0f tail %.3f cap %s" % (
            r["m1"]["mae"], r["m1"]["rmse"], r["m1"]["bias"], r["m1_tail"]["mae"], r["m1_tail"]["bias"], r["budget"]["run_cov"], r["budget"]["group_cov"],
            r["budget"]["mean_budget"], r["budget_tail"]["run_cov"], None if r["budget_cap"] is None else round(r["budget_cap"]["run_cov"], 3)))
    print("  fam MAE F1", res[k]["F1"]["m1_family_mae"]); print("  fam MAE F2", res[k]["F2"]["m1_family_mae"])
    print("  fam cov F2", res[k]["F2"]["budget_family_cov"])
print("b0", res["b0_mae"])
