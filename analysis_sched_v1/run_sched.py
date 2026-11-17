"""Scheduling simulation v1. See PLAN.md. Run from this folder: ../prototype/.venv/bin/python run_sched.py"""
import hashlib, json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '../prototype')
from truecost.predictor import Predictor
from truecost.tokencount import TokenCounter
from truecost.tasks import normalize
from truecost import schedule as S

t0 = time.time()
v = pd.read_csv('../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv')
v = v[v.seed == 440]
# per-model seconds ~ a + b*tokens, fitted on training runs only
fit = {}
for m, g in v[v.partition == 'training'].groupby('model'):
    b, a = np.polyfit(g.total_tokens, g.wall_seconds, 1); fit[m] = (float(a), float(b))
P = Predictor('../prototype/artifacts'); tc = TokenCounter('../prototype/artifacts/tokenizer.json')
lib = {t['task_id']: t for t in json.load(open('../prototype/artifacts/library.json'))}
pool = []
for r in v[v.partition == 'calibration'].itertuples():
    t = normalize(dict(lib[r.task_id])); p = P.predict(t, r.model, tc.count(t, r.model))
    a, b = fit[r.model]
    pool.append(dict(task_id=r.task_id, model=r.model, family=r.family, seconds=float(r.wall_seconds), actual=int(r.total_tokens),
                     forecast=int(p['point']), forecast_seconds=round(max(a + b * p['point'], 0.5), 3)))
assert len(pool) == 900
json.dump(pool, open('../prototype/artifacts/schedule_pool.json', 'w'))
sec = np.array([j['seconds'] for j in pool]); fs = np.array([j['forecast_seconds'] for j in pool])
from scipy.stats import spearmanr
res = dict(plan_sha256=hashlib.sha256(open('PLAN.md', 'rb').read()).hexdigest(), model_version=P.version, time_fit=fit,
           pool=dict(n=len(pool), mean_seconds=round(float(sec.mean()), 2), p95_seconds=round(float(np.percentile(sec, 95)), 1),
                     forecast_seconds_spearman=round(float(spearmanr(fs, sec).correlation), 3)),
           by_load={}, max_load={}, sensitivity={})
for load in (0.70, 0.80, 0.90):
    res['by_load'][str(load)] = S.compare(pool, gpus=4, load=load)
for target in (10, 30):
    res['max_load'][f'critical_p95<={target}s'] = {p: S.max_load(pool, p, target) for p in S.POLICIES}
res['max_load']['batch_p95<=60s'] = {p: S.max_load(pool, p, 60, metric='batch_p95') for p in S.POLICIES}
for share in (0.1, 0.4):
    res['sensitivity'][f'critical_share_{share}'] = S.compare(pool, gpus=4, load=0.9, critical_share=share)
res['sensitivity']['gpus_8'] = S.compare(pool, gpus=8, load=0.9)
res['seconds'] = round(time.time() - t0)
json.dump(res, open('results_sched_v1.json', 'w'), indent=1)
json.dump({k: res[k] for k in ('model_version', 'pool', 'by_load', 'max_load', 'sensitivity')}, open('../prototype/artifacts/schedule_results.json', 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('pool', 'time_fit')}, indent=0))
for load, r in res['by_load'].items():
    print('load', load); [print(f'  {p:9s}', r[p]) for p in S.POLICIES]
print('max load', res['max_load']); print('sens', json.dumps(res['sensitivity'])[:1200]); print('secs', res['seconds'])
