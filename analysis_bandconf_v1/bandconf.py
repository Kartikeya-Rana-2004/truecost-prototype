"""Loop-risk-banded budgets with ONE group-level conformal step (normalized / Mondrian-scaled conformal).
Run from prototype/:  .venv/bin/python ../analysis_bandconf_v1/bandconf.py [--final]
Design is chosen by grouped CV on the training partition only. --final scores the chosen design once on calibration."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingRegressor as HR, HistGradientBoostingClassifier as HC
from sklearn.model_selection import GroupKFold
from truecost.train import build_frames, HP, POINT_HP, conf_q, factors, budget, coverage
from truecost.features import PRE

R = '../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv'
T = '../evidence3/TrueCost_LargeScale_12000_Reviewed_v2/frozen/tasks.json'
Q = '../analysis_prefix_v3/requests.csv'
D, _ = build_frames(R, T, Q)
tr = D[D.partition == 'training'].reset_index(drop=True); ca = D[D.partition == 'calibration'].reset_index(drop=True)
cap = lambda d: (d.termination == 'request_limit')
gid = {x: i for i, x in enumerate(sorted(tr.group_id.unique()))}
folds = list(GroupKFold(5).split(tr, groups=tr.group_id.map(gid)))
tr['oof'] = 0.0; tr['pc'] = 0.0; tr['fold'] = -1
for k, (i, j) in enumerate(folds):
    tr.loc[j, 'oof'] = np.expm1(HR(**POINT_HP).fit(tr.loc[i, PRE], np.log1p(tr.loc[i, 'total_tokens'])).predict(tr.loc[j, PRE]))
    tr.loc[j, 'pc'] = HC(**HP).fit(tr.loc[i, PRE], cap(tr)[i]).predict_proba(tr.loc[j, PRE])[:, 1]
    tr.loc[j, 'fold'] = k
EDGES = {'2 bands [0.1,0.5]': [0.1, 0.5], '4 bands [0.05,0.2,0.6]': [0.05, 0.2, 0.6]}
MIN_CELL = 30  # groups; a smaller band x family cell falls back to its band


def logres(d, col): return np.log(d.total_tokens.values) - np.log(np.maximum(d[col].values, 1))


def fit_scaled(cal, col, edges, by_family):
    """Scale per band (or band x family), then one conformal quantile over group-max scaled scores."""
    b = np.digitize(cal.pc.values, edges); r = logres(cal, col); fam = cal.family.astype(str).values
    df = pd.DataFrame(dict(g=cal.group_id.values, b=b, f=fam, r=r))
    a_band = {bb: conf_q(x.groupby('g').r.max()) for bb, x in df.groupby('b')}
    a_cell = {}
    if by_family:
        for (bb, ff), x in df.groupby(['b', 'f']):
            if x.g.nunique() >= MIN_CELL: a_cell[(bb, ff)] = conf_q(x.groupby('g').r.max())
    a = np.array([a_cell.get((bb, ff), a_band[bb]) for bb, ff in zip(b, fam)])
    q = conf_q(pd.Series(r - a).groupby(cal.group_id.values).max())
    return dict(edges=edges, a_band=a_band, a_cell=a_cell, q=q)


def apply_scaled(m, d, col):
    b = np.digitize(d.pc.values, m['edges']); fam = d.family.astype(str).values
    a = np.array([m['a_cell'].get((bb, ff), m['a_band'][bb]) for bb, ff in zip(b, fam)])
    return pd.Series(d[col].values * np.exp(a + m['q']), index=d.index)


def designs():
    yield 'current: max(global, family)', None
    for name, e in EDGES.items():
        yield f'scaled, {name}', (e, False)
        yield f'scaled, {name} x family', (e, True)


def cv_eval():
    out = {}
    for name, spec in designs():
        us = []
        for k in range(5):
            cal, ev = tr[tr.fold != k], tr[tr.fold == k]
            if spec is None:
                gf, ff = factors(cal, 'oof'); u = budget(ev, 'oof', gf, ff, 'max')
            else:
                u = apply_scaled(fit_scaled(cal, 'oof', *spec), ev, 'oof')
            us.append(u)
        u = pd.concat(us).reindex(tr.index); c = coverage(tr, u)
        out[name] = dict(run_cov=c['run_cov'], group_cov=c['group_cov'], mean_budget=c['mean_budget'], cap_cov=c['cap_cov'], worst_family=c['worst_family'])
        print(f"CV  {name:42s} run {c['run_cov']:.3f} group {c['group_cov']:.3f} mean budget {c['mean_budget']:7.0f} cap-run {c['cap_cov']:.3f} worst {c['worst_family']}")
    return out


res = cv_eval()
base = res['current: max(global, family)']['mean_budget']
ok = {n: v for n, v in res.items() if n != 'current: max(global, family)' and v['group_cov'] >= 0.90 and v['run_cov'] >= 0.90}
choice = min(ok, key=lambda n: ok[n]['mean_budget']) if ok else None
print('CV choice (smallest mean budget with CV run and group coverage >= 0.90):', choice,
      f"({100 * (ok[choice]['mean_budget'] / base - 1):+.1f}% vs current)" if choice else '')
json.dump(dict(cv=res, choice=choice), open('../analysis_bandconf_v1/bandconf_cv.json', 'w'), indent=1)

if '--final' in sys.argv and choice:
    ca['pred'] = np.expm1(HR(**POINT_HP).fit(tr[PRE], np.log1p(tr.total_tokens)).predict(ca[PRE]))
    ca['pc'] = HC(**HP).fit(tr[PRE], cap(tr)).predict_proba(ca[PRE])[:, 1]
    gf, ff = factors(tr, 'oof'); cur = coverage(ca, budget(ca, 'pred', gf, ff, 'max'))
    spec = dict(designs())[choice]; m = fit_scaled(tr, 'oof', *spec); new = coverage(ca, apply_scaled(m, ca, 'pred'))
    for n, c in (('current', cur), ('chosen', new)):
        print(f"CAL {n:8s} run {c['run_cov']:.3f} group {c['group_cov']:.3f} mean budget {c['mean_budget']:7.0f} cap-run {c['cap_cov']:.3f} worst {c['worst_family']}")
    print('factors by band:', {int(k): round(float(np.exp(v + m['q'])), 2) for k, v in m['a_band'].items()},
          'cells:', {f'{k[0]}/{k[1]}': round(float(np.exp(v + m['q'])), 2) for k, v in m['a_cell'].items()})
