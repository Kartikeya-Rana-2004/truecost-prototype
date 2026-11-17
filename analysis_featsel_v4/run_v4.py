import json, hashlib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
HP = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=440, categorical_features="from_dtype")
o = pd.read_csv("../analysis_text_v2/oof_v2.csv")
V = pd.read_csv("../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv")[["run_id", "family", "source_id", "model"]]
t = o.merge(V, on="run_id"); assert len(t) == 8396
for c in ["family", "source_id", "model"]: t[c] = pd.Categorical(t[c])
G = {"MODEL": ["model"], "TASK": ["family", "source_id"], "SIZE": ["size_band_ord", "initial_input_tokens"],
     "LEN": ["instruction_chars", "context_chars", "instruction_words", "context_words", "context_lines", "tests_chars", "has_public_tests", "log_total_chars"],
     "STRUCT": ["digit_fraction", "number_count", "question_count", "table_separators", "code_markers"]}
grp = t.group_id.map({g: i for i, g in enumerate(sorted(t.group_id.unique()))}); folds = list(GroupKFold(n_splits=5).split(t, groups=grp))
thr = t.total_tokens.quantile(.9)
def cq(s): s = np.sort(s); n = len(s); return float(s[min(int(np.ceil((n + 1) * .9)), n) - 1])
def cv(groups):
    F = sum((G[g] for g in groups), []); p = np.zeros(len(t)); fold = np.zeros(len(t), int)
    for k, (a, b) in enumerate(folds):
        p[b] = np.expm1(HistGradientBoostingRegressor(**HP).fit(t.iloc[a][F], np.log1p(t.iloc[a].total_tokens)).predict(t.iloc[b][F])); fold[b] = k
    lr = np.log(t.total_tokens) - np.log(np.maximum(p, 1)); gs = pd.DataFrame(dict(g=t.group_id, f=fold, s=lr)).groupby("g").agg(s=("s", "max"), f=("f", "first"))
    fac = {k: np.exp(cq(gs[gs.f != k].s.values)) for k in range(5)}; u = p * np.array([fac[k] for k in fold]); c = t.total_tokens <= u
    e = p - t.total_tokens; tl = t.total_tokens >= thr
    return dict(groups=groups, n_features=len(F), mae=float(e.abs().mean()), bias=float(e.mean()), tail_mae=float(e[tl].abs().mean()),
                group_cov=float(c.groupby(t.group_id).all().mean()), run_cov=float(c.mean()), mean_budget=float(u.mean()))
R = {"full": cv(list(G))}
R["leave_one_out"] = {g: cv([h for h in G if h != g]) for g in G}
sel, rest, path, best = [], list(G), [], None
while rest:
    cand = {g: cv(sel + [g]) for g in rest}; g = min(cand, key=lambda x: cand[x]["mae"])
    if best is not None and (best - cand[g]["mae"]) / best < 0.01: path.append(dict(stop_candidate=g, **cand[g])); break
    sel.append(g); rest.remove(g); best = cand[g]["mae"]; path.append(cand[g])
R["forward"] = path; R["forward_selected"] = sel
R["plan_sha256"] = hashlib.sha256(open("PLAN.md", "rb").read()).hexdigest()
json.dump(R, open("results_v4.json", "w"), indent=2)
f = lambda r: "feat %2d MAE %6.1f bias %6.1f tailMAE %6.0f grpcov %.3f runcov %.3f meanU %5.0f" % (r["n_features"], r["mae"], r["bias"], r["tail_mae"], r["group_cov"], r["run_cov"], r["mean_budget"])
print("full        ", f(R["full"]))
for g, r in R["leave_one_out"].items(): print("drop %-7s" % g, f(r))
for r in path: print("fwd", r.get("stop_candidate", "") and "STOP-cand " + r["stop_candidate"], "+".join(r["groups"]), f(r))
print("selected", sel)
