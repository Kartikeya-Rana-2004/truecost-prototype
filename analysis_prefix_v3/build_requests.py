"""Build a per-request table from the raw visible ledgers and reconcile it against the audited export."""
import glob, json, os, pandas as pd
rows = []
for f in glob.glob("../evidence2/raw/**/runs/*/ledger.jsonl", recursive=True):
    rid = f.split("/")[-2]
    for l in open(f):
        e = json.loads(l); rows.append(dict(run_id=rid, k=e["index"], inp=e["input_tokens"], out=e["output_tokens"]))
R = pd.DataFrame(rows).sort_values(["run_id", "k"]); R.to_csv("requests.csv", index=False)
V = pd.read_csv("../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv")
s = R.groupby("run_id").agg(n=("k", "size"), kmax=("k", "max"), tot=("inp", "sum"), o=("out", "sum")); s["tot"] += s.o
m = V.merge(s, left_on="run_id", right_index=True, how="left")
print("ledgers", s.shape[0], "| visible matched", m.n.notna().sum(), "/", len(V))
print("requests match", (m.n == m.requests).mean(), "| totals match", (m.tot == m.total_tokens).mean(), "| contiguous", (m.n == m.kmax).mean())
print("extra ledgers not in export", len(set(s.index) - set(V.run_id)))
print("output==1024 share", (R.out >= 1024).mean(), "| max out", R.out.max())
