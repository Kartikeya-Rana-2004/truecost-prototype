"""Recompute the campaign-level claims (Methods tables, usage distribution) from the audited export."""
import json, numpy as np, pandas as pd
R = 'evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv'
v = pd.read_csv(R)
T = json.load(open('evidence3/TrueCost_LargeScale_12000_Reviewed_v2/frozen/tasks.json'))
t = pd.DataFrame(T)
out = {}
def ck(name, got, paper):
    ok = (abs(float(got) - float(paper)) <= (0.051 if isinstance(paper, float) else 0.5))
    print(f"{'OK ' if ok else 'BAD'} {name:55s} paper={paper} data={got}"); out[name] = dict(paper=paper, data=got, ok=bool(ok))
ck('tasks.json task groups', t.task_id.nunique() if 'group_id' not in t else t.group_id.nunique(), 3000)
fam = t.groupby('family').size() if 'family' in t else None
print('tasks per family', None if fam is None else fam.to_dict())
print('visible partitions', v.partition.value_counts().to_dict())
ck('visible attempts', len(v), 10196)
ck('training complete runs', (v.partition == 'training').sum(), 8396)
ck('calibration complete runs', (v.partition == 'calibration').sum(), 1800)
ck('median total tokens', v.total_tokens.median(), 598.5)
ck('min total tokens', v.total_tokens.min(), 132)
ck('max total tokens', v.total_tokens.max(), 50239)
ck('mean total tokens', round(v.total_tokens.mean()), 1814)
ck('completed terminations', (v.termination == 'completed').sum(), 9090)
ck('request_limit terminations', (v.termination == 'request_limit').sum(), 1106)
for m, p in [('qwen2.5-coder:7b', 21.2), ('qwen2.5-coder:14b', 0.5)]:
    ck(f'cap rate % {m}', round(100 * (v[v.model == m].termination == 'request_limit').mean(), 1), p)
m7 = v[(v.model == 'qwen2.5-coder:7b') & (v.family == 'math')]
ck('visible 7B math attempts', len(m7), 850); ck('visible 7B math capped', (m7.termination == 'request_limit').sum(), 850)
ck('7B math share of capped %', round(100 * 850 / (v.termination == 'request_limit').sum()), 77)
med = v.groupby('family').total_tokens.median()
for f, p in dict(coding=1570, math=2298, grounded_qa=460, extraction=471, classification=202, summarization=5325, tabular=1791, ideation=191).items():
    ck(f'median tokens {f}', med[f], p)
# seeds identical per task-model pair
for part in ('training', 'calibration'):
    d = v[v.partition == part]; g = d.groupby(['task_id', 'model']).total_tokens.nunique()
    print(f'{part}: pairs {len(g)}, pairs with >1 distinct total {int((g > 1).sum())}, pairs with 2 seeds {int((d.groupby(["task_id","model"]).size() == 2).sum())}')
ck('training task-model pairs', v[v.partition == 'training'].groupby(['task_id', 'model']).ngroups, 4198)
# held-out top decile
ca = v[v.partition == 'calibration']; thr = ca.total_tokens.quantile(.9); tl = ca[ca.total_tokens >= thr]
ck('held-out tail threshold', thr, 5499); ck('held-out tail n', len(tl), 180)
print('tail by family', tl.family.value_counts().to_dict(), 'tail 7B', int((tl.model == 'qwen2.5-coder:7b').sum()), 'tail capped', int((tl.termination == 'request_limit').sum()))
ck('tail summarization', (tl.family == 'summarization').sum(), 116); ck('tail math', (tl.family == 'math').sum(), 48)
ck('tail 7B', (tl.model == 'qwen2.5-coder:7b').sum(), 122); ck('tail capped', (tl.termination == 'request_limit').sum(), 64)
ck('mean actual held-out (about 1,800)', round(ca.total_tokens.mean()), 1800)
json.dump(out, open('paper/audit/check_data.json', 'w'), indent=1, default=str)
