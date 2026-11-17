import json, re, hashlib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
HP = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=440, categorical_features="from_dtype")
BANDS = ["<=512", "513-2048", "2049-4096", "4097-8192"]; CATS = ["family", "source_id", "model"]
T = json.load(open("../evidence3/TrueCost_LargeScale_12000_Reviewed_v2/frozen/tasks.json"))
key = "task_id" if "task_id" in T[0] else None
assert key, list(T[0])
def desc(r):
    ins, ctx = r.get("instruction") or "", r.get("context") or ""
    tests = r.get("public_tests") or ""; tests = tests if isinstance(tests, str) else json.dumps(tests); allt = ins + "\n" + ctx + "\n" + tests
    return dict(task_id=r[key], instruction_chars=len(ins), context_chars=len(ctx), instruction_words=len(ins.split()), context_words=len(ctx.split()),
        context_lines=len(ctx.splitlines()), tests_chars=len(tests), has_public_tests=int(bool(r.get("public_tests"))),
        digit_fraction=sum(c.isdigit() for c in allt) / max(len(allt), 1), number_count=len(re.findall(r"\d+(?:\.\d+)?", allt)),
        question_count=allt.count("?"), table_separators=allt.count("|"), code_markers=sum(allt.count(k) for k in ["def ", "return", "```", "import "]),
        log_total_chars=np.log1p(len(allt)))
D = pd.DataFrame([desc(r) for r in T])
# consistency: training descriptors must equal those built from training_task_inputs.json
D0 = pd.DataFrame([desc(r) for r in json.load(open("../evidence2/TrueCost_12000_Continuation_220/ml_feature_provenance/training_task_inputs.json"))])
chk = D0.merge(D, on="task_id", suffixes=("_a", "_b")); TXT = [c for c in D.columns if c != "task_id"]
same = all(np.allclose(chk[c + "_a"], chk[c + "_b"]) for c in TXT); print("training text identical:", same, len(chk), "/ 2100")
v = pd.read_csv("../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv").merge(D, on="task_id", how="left")
assert v[TXT].notna().all().all()
for c in CATS: v[c] = pd.Categorical(v[c])
v["size_band_ord"] = v.size_band.map({b: i for i, b in enumerate(BANDS)})
F2 = CATS + ["size_band_ord", "initial_input_tokens"] + TXT
tr, ev = v[v.partition == "training"].reset_index(drop=True), v[v.partition == "calibration"].reset_index(drop=True)
oof = pd.read_csv("oof_v2.csv")[["run_id", "group_id", "total_tokens", "F2_m1"]]
lr = np.log(oof.total_tokens) - np.log(np.maximum(oof.F2_m1, 1)); s = np.sort(lr.groupby(oof.group_id).max().values)
q = float(s[int(np.ceil((len(s) + 1) * .9)) - 1]); fac = float(np.exp(q))
m = HistGradientBoostingRegressor(**HP).fit(tr[F2], np.log1p(tr.total_tokens))
ev["m1"] = np.expm1(m.predict(ev[F2])); ev["u"] = ev.m1 * fac
e = ev.m1 - ev.total_tokens; thr = ev.total_tokens.quantile(.9); tl = ev[ev.total_tokens >= thr]; cov = ev.total_tokens <= ev.u
rng = np.random.default_rng(440); gids = ev.group_id.unique(); idx = ev.groupby("group_id").indices; bm, br, bg = [], [], []
for _ in range(2000):
    d = ev.iloc[np.concatenate([idx[g] for g in rng.choice(gids, len(gids))])]; c = d.total_tokens <= d.u
    bm.append((d.m1 - d.total_tokens).abs().mean()); br.append(c.mean()); bg.append(c.groupby(d.group_id.values).all().mean())
ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
res = dict(plan_sha256=hashlib.sha256(open("PLAN_heldout_addendum.md", "rb").read()).hexdigest(), training_text_identical=same, factor=fac,
    mae=float(e.abs().mean()), mae_ci=ci(bm), rmse=float(np.sqrt((e**2).mean())), bias=float(e.mean()), share_under=float((e < 0).mean()),
    tail_n=len(tl), tail_mae=float((tl.m1 - tl.total_tokens).abs().mean()), tail_bias=float((tl.m1 - tl.total_tokens).mean()),
    run_cov=float(cov.mean()), run_cov_ci=ci(br), group_cov=float(cov.groupby(ev.group_id).all().mean()), group_cov_ci=ci(bg),
    mean_budget=float(ev.u.mean()), tail_cov=float((tl.total_tokens <= tl.u).mean()),
    cap_cov=float((ev[ev.termination == "request_limit"].total_tokens <= ev[ev.termination == "request_limit"].u).mean()),
    mae_by_model={str(k): round(float((g.m1 - g.total_tokens).abs().mean()), 1) for k, g in ev.groupby("model", observed=True)},
    mae_by_family={str(k): round(float((g.m1 - g.total_tokens).abs().mean()), 1) for k, g in ev.groupby("family", observed=True)},
    cov_by_family={str(k): round(float((g.total_tokens <= g.u).mean()), 3) for k, g in ev.groupby("family", observed=True)})
json.dump(res, open("results_v2_heldout.json", "w"), indent=2); ev[["run_id", "group_id", "total_tokens", "m1", "u"]].to_csv("predictions_v2_heldout.csv", index=False)
print(json.dumps(res, indent=1))
