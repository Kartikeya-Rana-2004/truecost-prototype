"""v3: squared vs absolute-error loss for M1-F2. See PLAN.md. Run from this folder with the prototype venv."""
import json, re, hashlib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
HP = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=440, categorical_features="from_dtype")
LOSSES = {"m1": HP, "m1abs": dict(HP, loss="absolute_error")}
BANDS = ["<=512", "513-2048", "2049-4096", "4097-8192"]; CATS = ["family", "source_id", "model"]
T = json.load(open("../evidence3/TrueCost_LargeScale_12000_Reviewed_v2/frozen/tasks.json"))
def desc(r):
    ins, ctx = r.get("instruction") or "", r.get("context") or ""
    tests = r.get("public_tests") or ""; tests = tests if isinstance(tests, str) else json.dumps(tests); allt = ins + "\n" + ctx + "\n" + tests
    return dict(task_id=r["task_id"], instruction_chars=len(ins), context_chars=len(ctx), instruction_words=len(ins.split()), context_words=len(ctx.split()),
        context_lines=len(ctx.splitlines()), tests_chars=len(tests), has_public_tests=int(bool(r.get("public_tests"))),
        digit_fraction=sum(c.isdigit() for c in allt) / max(len(allt), 1), number_count=len(re.findall(r"\d+(?:\.\d+)?", allt)),
        question_count=allt.count("?"), table_separators=allt.count("|"), code_markers=sum(allt.count(k) for k in ["def ", "return", "```", "import "]),
        log_total_chars=np.log1p(len(allt)))
D = pd.DataFrame([desc(r) for r in T]); TXT = [c for c in D.columns if c != "task_id"]
v = pd.read_csv("../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv").merge(D, on="task_id", how="left")
assert v[TXT].notna().all().all()
for c in CATS: v[c] = pd.Categorical(v[c])
v["size_band_ord"] = v.size_band.map({b: i for i, b in enumerate(BANDS)})
F2 = CATS + ["size_band_ord", "initial_input_tokens"] + TXT
tr, ev = v[v.partition == "training"].reset_index(drop=True), v[v.partition == "calibration"].reset_index(drop=True)
assert len(tr) == 8396 and len(ev) == 1800
grp = tr.group_id.map({g: i for i, g in enumerate(sorted(tr.group_id.unique()))})
folds = list(GroupKFold(n_splits=5).split(tr, groups=grp))
fold = np.zeros(len(tr), int)
for k, (a, b) in enumerate(folds): fold[b] = k
def conf_q(s): s = np.sort(s); n = len(s); return float(s[min(int(np.ceil((n + 1) * .9)), n) - 1])
def gscores(d, p): return pd.DataFrame(dict(g=d.group_id, s=np.log(d.total_tokens) - np.log(np.maximum(d[p], 1)))).groupby("g").s.max()
def metrics(d, p, u, thr):
    e = d[p] - d.total_tokens; tl = d.total_tokens >= thr; cap = d.termination == "request_limit"; c = d.total_tokens <= d[u]
    return dict(mae=float(e.abs().mean()), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()), share_under=float((e < 0).mean()),
        tail_n=int(tl.sum()), tail_mae=float(e[tl].abs().mean()), tail_bias=float(e[tl].mean()),
        run_cov=float(c.mean()), group_cov=float(c.groupby(d.group_id).all().mean()), mean_budget=float(d[u].mean()),
        tail_cov=float(c[tl].mean()), cap_cov=float(c[cap].mean()),
        mae_by_model={str(k): round(float(g.abs().mean()), 1) for k, g in e.groupby(d.model, observed=True)},
        mae_by_family={str(k): round(float(g.abs().mean()), 1) for k, g in e.groupby(d.family, observed=True)},
        cov_by_family={str(k): round(float(g.mean()), 3) for k, g in c.groupby(d.family, observed=True)})
res = dict(plan_sha256=hashlib.sha256(open("PLAN.md", "rb").read()).hexdigest(), cv={}, heldout={})
thr_tr, thr_ev = tr.total_tokens.quantile(.9), ev.total_tokens.quantile(.9)
for name, hp in LOSSES.items():
    oof = np.zeros(len(tr))
    for a, b in folds:
        oof[b] = np.expm1(HistGradientBoostingRegressor(**hp).fit(tr.loc[a, F2], np.log1p(tr.loc[a, "total_tokens"])).predict(tr.loc[b, F2]))
    tr[name] = oof
    gs = pd.DataFrame(dict(s=gscores(tr, name))).join(pd.Series(fold, index=tr.group_id).groupby(level=0).first().rename("f"))
    fac = {k: np.exp(conf_q(gs[gs.f != k].s.values)) for k in range(5)}
    tr[name + "_u"] = tr[name] * pd.Series(fold).map(fac).values
    res["cv"][name] = metrics(tr, name, name + "_u", thr_tr)
    f_ho = float(np.exp(conf_q(gscores(tr, name).values)))
    m = HistGradientBoostingRegressor(**hp).fit(tr[F2], np.log1p(tr.total_tokens))
    ev[name] = np.expm1(m.predict(ev[F2])); ev[name + "_u"] = ev[name] * f_ho
    r = metrics(ev, name, name + "_u", thr_ev); r["factor"] = f_ho
    rng = np.random.default_rng(440); gids = ev.group_id.unique(); idx = ev.groupby("group_id").indices; bm, br, bg = [], [], []
    for _ in range(2000):
        d = ev.iloc[np.concatenate([idx[g] for g in rng.choice(gids, len(gids))])]; c = d.total_tokens <= d[name + "_u"]
        bm.append((d[name] - d.total_tokens).abs().mean()); br.append(c.mean()); bg.append(c.groupby(d.group_id.values).all().mean())
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    r.update(mae_ci=ci(bm), run_cov_ci=ci(br), group_cov_ci=ci(bg)); res["heldout"][name] = r
# paired bootstrap of the held-out MAE difference (abs - squared), resampling groups
rng = np.random.default_rng(441); idx = ev.groupby("group_id").indices; gids = ev.group_id.unique(); diff = []
for _ in range(2000):
    d = ev.iloc[np.concatenate([idx[g] for g in rng.choice(gids, len(gids))])]
    diff.append((d.m1abs - d.total_tokens).abs().mean() - (d.m1 - d.total_tokens).abs().mean())
res["heldout_mae_diff_abs_minus_sq"] = dict(mean=float(np.mean(diff)), ci=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))])
json.dump(res, open("results_v3.json", "w"), indent=2)
ev[["run_id", "group_id", "family", "model", "termination", "total_tokens", "m1", "m1_u", "m1abs", "m1abs_u"]].to_csv("predictions_v3_heldout.csv", index=False)
for part in ("cv", "heldout"):
    for n in LOSSES:
        r = res[part][n]
        print(part, n, "MAE %.1f RMSE %.1f bias %.1f under %.3f | tail MAE %.1f bias %.1f | cov run %.4f grp %.4f meanU %.0f tail %.3f cap %.3f" % (
            r["mae"], r["rmse"], r["bias"], r["share_under"], r["tail_mae"], r["tail_bias"], r["run_cov"], r["group_cov"], r["mean_budget"], r["tail_cov"], r["cap_cov"]),
            r.get("mae_ci", ""), r.get("group_cov_ci", ""), r["mae_by_model"])
print("diff", res["heldout_mae_diff_abs_minus_sq"])
