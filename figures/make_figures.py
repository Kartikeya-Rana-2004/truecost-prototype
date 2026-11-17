"""Paper figures from verified artifacts (light mode, print). Data: audited_visible_runs.csv and analysis_tail_v1 outputs."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, INK, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300, "legend.frameon": False})
V = pd.read_csv("../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv")
R = json.load(open("../analysis_tail_v1/results_eval.json"))["eval_calibration_partition"]
FAM = {"classification": "Classification", "extraction": "Extraction", "grounded_qa": "Grounded QA", "ideation": "Ideation",
       "math": "Math", "coding": "Coding", "tabular": "Tabular", "summarization": "Summarization"}
order = V.groupby("family").total_tokens.median().sort_values().index.tolist()
def save(fig, name): fig.savefig(name + ".pdf", bbox_inches="tight"); fig.savefig(name + ".png", bbox_inches="tight"); plt.close(fig)

# Fig 1: total tokens per run by family and model (unique task×model outcomes; seeds identical)
U = V[V.seed == 440]
fig, ax = plt.subplots(figsize=(3.5, 2.9))
for i, f in enumerate(order):
    for j, (m, c, lab) in enumerate([("qwen2.5-coder:7b", BLUE, "7B"), ("qwen2.5-coder:14b", ORANGE, "14B")]):
        x = U[(U.family == f) & (U.model == m)].total_tokens.values; y = i + (-0.18 if j == 0 else 0.18)
        q1, med, q3 = np.percentile(x, [25, 50, 75]); lo, hi = np.percentile(x, [5, 95])
        ax.plot([lo, hi], [y, y], color=c, lw=1, solid_capstyle="round")
        ax.plot([q1, q3], [y, y], color=c, lw=4.5, solid_capstyle="round")
        ax.plot(med, y, marker="o", ms=4.5, mfc="white", mec=c, mew=1.2)
ax.set_xscale("log"); ax.set_yticks(range(len(order))); ax.set_yticklabels([FAM[f] for f in order]); ax.grid(axis="y", visible=False)
ax.set_xlabel("Total tokens per attempt (log scale)")
ax.plot([], [], color=BLUE, lw=4.5, label="Qwen2.5-Coder 7B"); ax.plot([], [], color=ORANGE, lw=4.5, label="Qwen2.5-Coder 14B")
ax.legend(loc="lower right", fontsize=6.5, handlelength=1.2)
ax.set_title("Thick bar: IQR; line: 5th–95th pct; dot: median\nTraining + calibration, n = 5,098 unique task–model outcomes", fontsize=6.5, color=INK2, loc="left")
save(fig, "fig1_tokens_by_family")

# Fig 2: held-out run coverage by segment, F1 vs F2 (+text) budgets, target 0.90
P1 = pd.read_csv("../analysis_tail_v1/predictions_calibration_partition.csv")[["run_id", "family", "termination", "total_tokens", "u1", "m1", "model", "seed"]]
P2 = pd.read_csv("../analysis_text_v2/predictions_v2_heldout.csv")[["run_id", "m1", "u"]].rename(columns={"m1": "m1t", "u": "ut"})
P = P1.merge(P2, on="run_id"); assert len(P) == 1800
thr = P.total_tokens.quantile(.9)
def cov(d, u): return (d.total_tokens <= d[u]).mean(), len(d)
segs = [("Overall", P)] + [(FAM[f], P[P.family == f]) for f in order] + [("Request-cap runs", P[P.termination == "request_limit"]), ("Top-10% tail", P[P.total_tokens >= thr])]
fig, ax = plt.subplots(figsize=(3.5, 3.0)); ys = np.arange(len(segs))[::-1]
ax.axvline(0.9, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1); ax.text(0.9, ys[0] + 0.75, "90% target", fontsize=6, color=INK2, ha="center")
for y, (lab, d) in zip(ys, segs):
    a1, n = cov(d, "u1"); a2, _ = cov(d, "ut")
    ax.plot([a1, a2], [y, y], color=GRID, lw=1.5, zorder=2)
    ax.plot(a1, y, "o", ms=5, color=BLUE, mec="white", mew=1, zorder=3); ax.plot(a2, y, "D", ms=4.5, color=ORANGE, mec="white", mew=1, zorder=3)
ax.set_yticks(ys); ax.set_yticklabels([f"{l}  (n={len(d)})" for l, d in segs]); ax.grid(axis="y", visible=False)
ax.set_xlim(0.6, 1.02); ax.set_xlabel("Share of held-out runs within budget")
ax.plot([], [], "o", color=BLUE, label="Metadata model (\u00d71.66)"); ax.plot([], [], "D", color=ORANGE, label="+ task text (\u00d71.57)")
ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.13), ncol=2, fontsize=6.3, handletextpad=0.3)
save(fig, "fig2_budget_coverage")

# Fig 3: predicted (text model) vs actual, held-out, log-log, with budget line
Q = P[P.seed == 440]; fac = float((P.ut / P.m1t).median())
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for m, c, mk, lab in [("qwen2.5-coder:7b", BLUE, "o", "7B"), ("qwen2.5-coder:14b", ORANGE, "D", "14B")]:
    d = Q[Q.model == m]; ax.scatter(d.m1t, d.total_tokens, s=9, marker=mk, facecolors="none", edgecolors=c, linewidths=0.7, alpha=0.8, label=lab)
lim = [100, 3e4]; xs = np.array(lim)
ax.plot(xs, xs, color=INK2, lw=0.9, label="actual = predicted"); ax.plot(xs, xs * fac, color=INK, lw=0.9, ls=(0, (3, 2)), label=f"budget (\u00d7{fac:.2f})")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Predicted total tokens (metadata + task text, pre-execution)"); ax.set_ylabel("Actual total tokens")
ax.legend(loc="upper left", fontsize=6.3, markerscale=1.3)
ax.set_title("Held-out calibration partition, 900 unique outcomes (450 groups)\nPoints above the dashed line exceed the budget", fontsize=6.5, color=INK2, loc="left")
save(fig, "fig3_pred_vs_actual")
print("ok")
