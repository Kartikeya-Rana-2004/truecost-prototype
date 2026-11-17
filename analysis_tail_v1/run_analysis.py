"""TrueCost tail / upper-budget analysis v1. Follows PLAN.md (frozen)."""
import json, hashlib, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

DATA = "../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv"
STAGE = sys.argv[1] if len(sys.argv) > 1 else "cv"   # "cv" (training only) or "eval" (adds calibration partition)
COV = 0.90; SEED = 440
HP = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=SEED, categorical_features="from_dtype")
BANDS = ["<=512", "513-2048", "2049-4096", "4097-8192"]
CATS = ["family", "source_id", "model"]

sha = hashlib.sha256(open(DATA, "rb").read()).hexdigest()
v = pd.read_csv(DATA)
for c in CATS: v[c] = pd.Categorical(v[c])
v["size_band_ord"] = v.size_band.map({b: i for i, b in enumerate(BANDS)})
FEATS = CATS + ["size_band_ord", "initial_input_tokens"]
tr = v[v.partition == "training"].reset_index(drop=True)
ev = v[v.partition == "calibration"].reset_index(drop=True)

def fit_log(d):  return HistGradientBoostingRegressor(**HP).fit(d[FEATS], np.log1p(d.total_tokens))
def fit_q(d):    return HistGradientBoostingRegressor(loss="quantile", quantile=COV, **HP).fit(d[FEATS], d.total_tokens)
def b0_fit(d):   return d.groupby(["family", "model"], observed=True).total_tokens.median()
def b0_pred(m, d): return d.set_index(["family", "model"]).index.map(m).astype(float).values

def point(y, p):
    e = p - y
    return dict(n=int(len(y)), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
                medae=float(np.median(np.abs(e))), bias=float(e.mean()), share_under=float((e < 0).mean()))
def budget(y, u, g):
    cov = y <= u; s = np.maximum(y - u, 0)
    return dict(n=int(len(y)), run_cov=float(cov.mean()), group_cov=float(pd.Series(cov).groupby(g.values).all().mean()),
                mean_budget=float(u.mean()), mean_shortfall=float(s.mean()), max_shortfall=float(s.max()))
def conf_q(scores):
    s = np.sort(scores); n = len(s); k = int(np.ceil((n + 1) * COV)); return float(s[min(k, n) - 1])

def segments(d, fn):
    out = {"overall": fn(d)}
    thr = d.total_tokens.quantile(0.9); out["tail_threshold"] = float(thr)
    out["tail"] = fn(d[d.total_tokens >= thr])
    for col in ["family", "model", "termination"]:
        out[col] = {str(k): fn(g) for k, g in d.groupby(col, observed=True)}
    out["tail_by_termination"] = {str(k): fn(g) for k, g in d[d.total_tokens >= thr].groupby("termination")}
    return out

# ---------- grouped 5-fold CV on training ----------
grp_order = {g: i for i, g in enumerate(sorted(tr.group_id.unique()))}
gkf = GroupKFold(n_splits=5)
oof = pd.DataFrame(index=tr.index, columns=["fold", "b0", "m1", "m2"], dtype=float)
for f, (a, b) in enumerate(gkf.split(tr, groups=tr.group_id.map(grp_order))):
    A, B = tr.iloc[a], tr.iloc[b]
    oof.loc[b, "fold"] = f
    oof.loc[b, "b0"] = b0_pred(b0_fit(A), B)
    oof.loc[b, "m1"] = np.expm1(fit_log(A).predict(B[FEATS]))
    oof.loc[b, "m2"] = fit_q(A).predict(B[FEATS])
tro = pd.concat([tr, oof], axis=1)

# conformal factors from OOF group-max log residuals
tro["lres"] = np.log(tro.total_tokens) - np.log(np.maximum(tro.m1, 1))
gs = tro.groupby("group_id").agg(s=("lres", "max"), family=("family", "first"))
q_all = conf_q(gs.s.values)
q_fam = {str(k): conf_q(g.s.values) for k, g in gs.groupby("family", observed=True)}

res = dict(plan_sha256=hashlib.sha256(open("PLAN.md", "rb").read()).hexdigest(), data_sha256=sha,
           features=FEATS, conformal=dict(target=COV, q_log=q_all, factor=float(np.exp(q_all)),
           q_log_by_family=q_fam, factor_by_family={k: float(np.exp(x)) for k, x in q_fam.items()}))
res["cv_training"] = {m: segments(tro, lambda d, m=m: point(d.total_tokens.values, d[m].values)) for m in ["b0", "m1", "m2"]}
res["cv_training"]["u3_quantile_budget"] = segments(tro, lambda d: budget(d.total_tokens.values, d.m2.values, d.group_id))
tro.drop(columns=CATS + ["size_band_ord"]).to_csv("oof_training.csv", index=False)

if STAGE == "eval":
    m1 = fit_log(tr); m2 = fit_q(tr); b0 = b0_fit(tr)
    E_ = ev.copy()
    E_["b0"] = b0_pred(b0, E_); E_["m1"] = np.expm1(m1.predict(E_[FEATS])); E_["m2"] = m2.predict(E_[FEATS])
    E_["u1"] = E_.m1 * np.exp(q_all)
    E_["u2"] = E_.m1 * np.exp(E_.family.astype(str).map(q_fam).astype(float))
    ER = {m: segments(E_, lambda d, m=m: point(d.total_tokens.values, d[m].values)) for m in ["b0", "m1", "m2"]}
    for u in ["u1", "u2", "m2"]:
        ER[f"budget_{u}"] = segments(E_, lambda d, u=u: budget(d.total_tokens.values, d[u].values, d.group_id))
    # group bootstrap CIs
    rng = np.random.default_rng(SEED); gids = E_.group_id.unique(); idx = E_.groupby("group_id").indices
    bs = {k: [] for k in ["m1_mae", "b0_mae", "u1_run_cov", "u1_group_cov", "u2_run_cov"]}
    for _ in range(2000):
        rows = np.concatenate([idx[g] for g in rng.choice(gids, len(gids))]); d = E_.iloc[rows]
        bs["m1_mae"].append(np.abs(d.m1 - d.total_tokens).mean()); bs["b0_mae"].append(np.abs(d.b0 - d.total_tokens).mean())
        c = d.total_tokens <= d.u1; bs["u1_run_cov"].append(c.mean())
        bs["u1_group_cov"].append(c.groupby(d.group_id.values).all().mean()); bs["u2_run_cov"].append((d.total_tokens <= d.u2).mean())
    ER["bootstrap_95ci"] = {k: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] for k, x in bs.items()}
    res["eval_calibration_partition"] = ER
    E_.drop(columns=CATS + ["size_band_ord"]).to_csv("predictions_calibration_partition.csv", index=False)

json.dump(res, open(f"results_{STAGE}.json", "w"), indent=2)
print("done", STAGE)
