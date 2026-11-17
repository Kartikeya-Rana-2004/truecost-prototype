import json, hashlib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
HP = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=440, categorical_features="from_dtype")
o = pd.read_csv("../analysis_text_v2/oof_v2.csv")
V = pd.read_csv("../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv")[["run_id", "family", "source_id", "model"]]
o = o.merge(V, on="run_id")
R = pd.read_csv("requests.csv"); R = R[R.run_id.isin(o.run_id)].sort_values(["run_id", "k"])
R["tok"] = R.inp + R.out; R["C"] = R.groupby("run_id").tok.cumsum()
R["growth"] = R.groupby("run_id").inp.diff().fillna(0); R["maxout"] = R.groupby("run_id").out.cummax()
R["longout_share"] = R.assign(l=(R.out >= 1000).astype(int)).groupby("run_id").l.cumsum() / R.k
TXT = json.load(open("../analysis_text_v2/results_v2_cv.json"))["text_features"]
base = ["family", "source_id", "model", "size_band_ord", "initial_input_tokens"] + TXT
S = R[R.k <= 5].merge(o[["run_id", "group_id", "total_tokens", "requests", "termination", "fold", "F2_m1"] + base], on="run_id")
S = S[S.requests > S.k].reset_index(drop=True)
S["rem"] = S.total_tokens - S.C
for c in ["family", "source_id", "model"]: S[c] = pd.Categorical(S[c])
F = base + ["k", "C", "inp", "out", "maxout", "growth", "longout_share"]
S["p0"] = np.maximum(S.F2_m1 - S.C, 0); S["p1"] = 0.0; S["pcap"] = 0.0
for f in range(5):
    a, b = S.fold != f, S.fold == f
    S.loc[b, "p1"] = np.expm1(HistGradientBoostingRegressor(**HP).fit(S.loc[a, F], np.log1p(S.loc[a, "rem"])).predict(S.loc[b, F]))
    S.loc[b, "pcap"] = HistGradientBoostingClassifier(**HP).fit(S.loc[a, F], S.loc[a, "termination"] == "request_limit").predict_proba(S.loc[b, F])[:, 1]
def cq(s): s = np.sort(s); n = len(s); return float(s[min(int(np.ceil((n + 1) * .9)), n) - 1])
S["lres"] = np.log1p(S.rem) - np.log1p(S.p1); S["u"] = 0.0
for k in range(1, 6):
    for f in range(5):
        tr = S[(S.k == k) & (S.fold != f)].groupby("group_id").lres.max().values
        m = (S.k == k) & (S.fold == f); S.loc[m, "u"] = np.expm1(np.log1p(S.loc[m, "p1"]) + cq(tr))
def rep(D):
    out = {}
    for k, g in D.groupby("k"):
        e0, e1 = g.p0 - g.rem, g.p1 - g.rem; c = g.rem <= g.u; cap = g[g.termination == "request_limit"]
        out[int(k)] = dict(n=len(g), groups=int(g.group_id.nunique()), mean_remaining=float(g.rem.mean()),
            p0_mae=float(e0.abs().mean()), p0_bias=float(e0.mean()), p1_mae=float(e1.abs().mean()), p1_bias=float(e1.mean()),
            p1_under=float((e1 < 0).mean()), budget_run_cov=float(c.mean()), budget_group_cov=float(c.groupby(g.group_id).all().mean()),
            mean_budget=float(g.u.mean()), cap_n=len(cap), cap_cov=float((cap.rem <= cap.u).mean()) if len(cap) else None,
            cap_auc=float(roc_auc_score(g.termination == "request_limit", g.pcap)) if g.termination.nunique() > 1 else None)
    return out
res = dict(plan_sha256=hashlib.sha256(open("PLAN.md", "rb").read()).hexdigest(), features=F, all=rep(S),
           excl_7b_math=rep(S[~((S.family == "math") & (S.model == "qwen2.5-coder:7b"))]))
json.dump(res, open("results_v3_cv.json", "w"), indent=2); S.drop(columns=["family", "source_id", "model"]).to_csv("oof_v3.csv", index=False)
for key in ["all", "excl_7b_math"]:
    print(key)
    for k, r in res[key].items():
        print("  k=%d n=%5d grp=%4d meanR=%6.0f | P0 MAE %6.0f bias %6.0f | P1 MAE %6.0f bias %6.0f under %.2f | cov run %.3f grp %.3f meanU %6.0f | cap n=%4d cov %s AUC %s" % (
            k, r["n"], r["groups"], r["mean_remaining"], r["p0_mae"], r["p0_bias"], r["p1_mae"], r["p1_bias"], r["p1_under"], r["budget_run_cov"], r["budget_group_cov"], r["mean_budget"],
            r["cap_n"], None if r["cap_cov"] is None else round(r["cap_cov"], 3), None if r["cap_auc"] is None else round(r["cap_auc"], 3)))
