"""7B/14B routing v1. See PLAN.md. Run from this folder: ../prototype/.venv/bin/python run_route.py"""
import hashlib, json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
sys.path.insert(0, '../prototype')
from truecost.train import build_frames, HP, POINT_HP
from sklearn.ensemble import HistGradientBoostingRegressor
from truecost.features import PRE
R = '../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv'
T = '../evidence3/TrueCost_LargeScale_12000_Reviewed_v2/frozen/tasks.json'
Q = '../analysis_prefix_v3/requests.csv'
D, _ = build_frames(R, T, Q)
v = pd.read_csv(R)[['run_id', 'quality_check_passed', 'wall_seconds', 'seed']]
D = D.merge(v, on='run_id'); D = D[D.seed == 440]
rg = pd.read_csv('../evidence2/truecost_math_regrade.csv')[['run_id', 'lenient_pass']]
D = D.merge(rg, on='run_id', how='left')
fam = D.family.astype(str)
D['passed'] = np.where(fam == 'math', D.lenient_pass, D.quality_check_passed)
# TrueCost forecast of each run's tokens: grouped OOF on training, fit-on-training for calibration (all families)
Dt, Dc = D[D.partition == 'training'], D[D.partition == 'calibration']
gt = Dt.group_id.map({x: i for i, x in enumerate(sorted(Dt.group_id.unique()))})
D['fc_tokens'] = np.nan
for a, b in GroupKFold(5).split(Dt, groups=gt):
    m = HistGradientBoostingRegressor(**POINT_HP).fit(Dt.iloc[a][PRE], np.log1p(Dt.iloc[a].total_tokens))
    D.loc[Dt.index[b], 'fc_tokens'] = np.expm1(m.predict(Dt.iloc[b][PRE]))
m = HistGradientBoostingRegressor(**POINT_HP).fit(Dt[PRE], np.log1p(Dt.total_tokens))
D.loc[Dc.index, 'fc_tokens'] = np.expm1(m.predict(Dc[PRE]))
TFIT = {}
for mm, g in D[D.partition == 'training'].groupby(D.model.astype(str)):
    b1, a1 = np.polyfit(g.total_tokens, g.wall_seconds, 1); TFIT[mm] = (float(a1), float(b1))
D['fc_sec'] = [TFIT[str(mm)][0] + TFIT[str(mm)][1] * t for mm, t in zip(D.model, D.fc_tokens)]
CHECK = ['coding', 'math', 'tabular']
M7, M14 = 'qwen2.5-coder:7b', 'qwen2.5-coder:14b'
FEAT = [c for c in PRE if c != 'model']
def wide(d):
    a = d[d.model.astype(str) == M7].set_index('task_id'); b = d[d.model.astype(str) == M14].set_index('task_id')
    w = a[FEAT + ['group_id', 'partition']].copy()
    for k, x in (('7', a), ('14', b)):
        w['pass' + k] = x.passed.astype(float); w['sec' + k] = x.wall_seconds; w['tok' + k] = x.total_tokens; w['fsec' + k] = x.fc_sec
    return w.dropna(subset=['pass7', 'pass14']).reset_index()
W = wide(D[fam.isin(CHECK)])
W['family'] = W.family.astype(str); W['family'] = pd.Categorical(W.family)
tr, ca = W[W.partition == 'training'].reset_index(drop=True), W[W.partition == 'calibration'].reset_index(drop=True)
def fit(d, y): return HistGradientBoostingClassifier(**HP).fit(d[FEAT], d[y].astype(int))
def evaluate(d, use7):
    use7 = np.asarray(use7, bool)
    return dict(n=int(len(d)), pass_rate=float(np.where(use7, d.pass7, d.pass14).mean()), gpu_seconds=float(np.where(use7, d.sec7, d.sec14).sum()),
                tokens=int(np.where(use7, d.tok7, d.tok14).sum()), share_7b=float(use7.mean()))
# CV on training tasks to choose delta
g = tr.group_id.map({x: i for i, x in enumerate(sorted(tr.group_id.unique()))})
p7, p14 = np.zeros(len(tr)), np.zeros(len(tr))
for a, b in GroupKFold(5).split(tr, groups=g):
    p7[b] = fit(tr.iloc[a], 'pass7').predict_proba(tr.iloc[b][FEAT])[:, 1]; p14[b] = fit(tr.iloc[a], 'pass14').predict_proba(tr.iloc[b][FEAT])[:, 1]
base14 = tr.pass14.mean(); grid = np.round(np.arange(-0.5, 0.501, 0.01), 2)
cheaper_tr = (tr.fsec7 < tr.fsec14).values
def choose(extra):
    cv = {float(dl): evaluate(tr, (p7 >= p14 - dl) & extra) for dl in grid}
    ok = [float(dl) for dl in grid if cv[float(dl)]['pass_rate'] >= base14 - 0.01]
    return max(ok), cv
delta, cv = choose(np.ones(len(tr), bool))
delta_c, cv_c = choose(cheaper_tr)
# held-out
c7, c14 = fit(tr, 'pass7'), fit(tr, 'pass14')
q7, q14 = c7.predict_proba(ca[FEAT])[:, 1], c14.predict_proba(ca[FEAT])[:, 1]
route = q7 >= q14 - delta
route_c = (q7 >= q14 - delta_c) & (ca.fsec7 < ca.fsec14).values
pol = dict(always_14b=np.zeros(len(ca), bool), always_7b=np.ones(len(ca), bool), router=route, cost_router=route_c, oracle=ca.pass7.values == 1)
held = {k: evaluate(ca, u) for k, u in pol.items()}
byfam = {f: {k: evaluate(ca[ca.family == f], u[(ca.family == f).values]) for k, u in pol.items()} for f in CHECK}
rng = np.random.default_rng(440); gi = ca.groupby('group_id').indices; gids = list(gi); boot = {k: ([], []) for k in ('router', 'cost_router')}
for _ in range(2000):
    ix = np.concatenate([gi[x] for x in rng.choice(gids, len(gids))]); d = ca.iloc[ix]; b = evaluate(d, np.zeros(len(ix), bool))
    for k in boot:
        r = evaluate(d, pol[k][ix]); boot[k][0].append(r['pass_rate'] - b['pass_rate']); boot[k][1].append(r['gpu_seconds'] / b['gpu_seconds'] - 1)
ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
# descriptive, families without a binary check
other = D[~fam.isin(CHECK) & (D.partition == 'calibration')].copy()
desc = other.groupby([other.family.astype(str), other.model.astype(str)]).agg(gpu_seconds=('wall_seconds', 'sum'), tokens=('total_tokens', 'sum'),
        runs=('total_tokens', 'size')).round(3)
res = dict(plan_sha256=hashlib.sha256(open('PLAN.md', 'rb').read()).hexdigest(), families=CHECK, delta=delta, delta_cost_router=delta_c,
           time_fit=TFIT, cv_training=dict(always_14b_pass=float(base14), always_7b_pass=float(tr.pass7.mean()), router=cv[delta], cost_router=cv_c[delta_c]),
           heldout=held, heldout_by_family=byfam,
           vs_always_14b={k: dict(pass_diff=held[k]['pass_rate'] - held['always_14b']['pass_rate'], pass_diff_ci=ci(boot[k][0]),
                                  gpu_seconds_change=held[k]['gpu_seconds'] / held['always_14b']['gpu_seconds'] - 1, gpu_seconds_change_ci=ci(boot[k][1]),
                                  token_change=held[k]['tokens'] / held['always_14b']['tokens'] - 1) for k in boot},
           descriptive_other_families={f"{a}|{b}": r for (a, b), r in desc.to_dict('index').items()})
json.dump(res, open('results_route_v1.json', 'w'), indent=1, default=float)
json.dump({k: res[k] for k in ('families', 'delta', 'delta_cost_router', 'heldout', 'heldout_by_family', 'vs_always_14b', 'descriptive_other_families')}, open('../prototype/artifacts/routing_results.json', 'w'), indent=1, default=float)
print('delta', delta, 'delta_c', delta_c, 'cv', {k: (round(v['pass_rate'],3), round(v['share_7b'],2)) if isinstance(v, dict) else v for k, v in res['cv_training'].items()})
for k, r in held.items(): print(f'{k:11s}', {a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()})
for f in CHECK: print(f, {k: (round(r['pass_rate'], 3), round(r['gpu_seconds']), round(r['share_7b'], 2)) for k, r in byfam[f].items()})
print('vs 14b', json.dumps(res['vs_always_14b'])); print('other', res['descriptive_other_families'])
