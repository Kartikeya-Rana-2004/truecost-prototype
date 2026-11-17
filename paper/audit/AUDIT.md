# Number audit of TrueCost_Paper.tex (2026-11-12)

Every number in the paper body was traced to a saved artifact or recomputed from the audited export.

## Method
1. `match_numbers.py`: extracts all 345 numbers ≥ 10 from the paper body and matches each against values in the result
   JSONs (`analysis_*/`, `audit_development_studies/`, prototype model cards). Long prediction lists are excluded so
   matches are not by chance. Output: `number_matches.json`. 334 matched; the 11 unmatched were checked by hand (below).
   A match only shows that the value exists, so step 3 compared each table and claim to its specific key.
2. `check_data.py`: recomputes campaign counts and distribution claims from
   `evidence/.../audited_visible_runs.csv` and `frozen/tasks.json`. Output: `check_data.json`.
3. Key-by-key checks:
   - Point table: `analysis_tail_v1/results_eval.json`, `results_cv.json`; `analysis_text_v2/results_v2_*.json`;
     `analysis_loss_v3/results_v3.json`.
   - Feature-selection table: `analysis_featsel_v4/results_v4.json`.
   - Staged table: `analysis_prefix_v3/results_v3_cv.json`.
   - Cohort table and controller studies: `audit_development_studies/development_studies.json`,
     `evidence/TrueCost_Controller_Full/paired_summary.json`.
   - Telemetry accounting: `evidence/.../audit_summary.json`, `assignment_dispositions.csv`.
   - Math regrade: `evidence2/truecost_math_regrade.csv`.
   - Prototype: model cards, `family_clf.json`, `loop_ledger.jsonl`, `tokenizer_check.json` (re-run today: 900/900
     initial and 900/900 source-bearing counts exact). The 16,384 context and 1,024 output tokens are in `controller.py`.

## Verified (no change)
Campaign design and accounting tables, manifest hash, the 4 incomplete runs, the usage distribution (median 598.5,
range 132–50,239, mean 1,814, 9,090 / 1,106), cap rates, seed identity (4,198 + 900 pairs), the point table (all 11
rows), the feature-selection table, the budget table, the staged table, the cohort table, the controller studies
(−434 [−1,164, +439], 14→8, 4/28; 35,969→7,697, 7→1, 2 correct; +68 median), the math regrade (14B 3.5% → 41.9–46.1%,
7B 0% → 16.5–20.2%, 1,700 attempts), per-model, per-family and tail figures, and the prototype numbers.

## Corrected
| Location | Was | Now | Evidence |
|---|---|---|---|
| Upper-budget coverage | mean actual "about 1,800" | 1,858 | held-out mean of `total_tokens` |
| Point forecasts | M2 "doubled overall error (MAE 817)" | "raised overall error by 70% (MAE 817 against 480)" | 816.5 / 479.9 |
| Point forecasts | top decile "actual ≥5,499" | ≥5,500 | 90th percentile = 5,499.2; tokens are integers; n = 180 |
| Staged forecasts | stage budgets covered "0.57–0.61" | 0.56–0.61 | excl. 7B math, k = 3–5: 0.614, 0.565, 0.585 |
| End-to-end prototype | earlier dashboard: 4 runs, 342–3,024 tokens, all within budget | removed | no saved record on the Mac |

Removed earlier, the same day: retrain rejections (MAE 376.5–380.1). They had no ledger entry.

## Figures (checked 2026-11-12)
- `figures/make_figures.py` was re-run in a scratch copy with absolute data paths, using `/usr/local/bin/python3`
  (matplotlib 3.10.8; the prototype venv has no matplotlib). All three PNGs are pixel-identical to
  `figures/*.png`, and the PDFs in `paper/` are byte-identical to `figures/*.pdf`.
- Data sources: fig1 = audited export (seed 440, 5,098 task–model outcomes); fig2 = `analysis_tail_v1` U1 (×1.66)
  and `analysis_text_v2` U1+text (×1.57) held-out predictions; fig3 = v2 held-out text-model predictions, 900
  outcomes. All 900 fig3 points fall inside the axes (actual 132–22,512, predicted ≤ 11,561).
- The figures show the squared-loss models, as their captions say. The median-loss model appears in tables only.

## Citations (checked 2026-11-12)
- 15 references. Every `\cite` key resolves, every reference is cited, and no undefined-citation warnings appear in
  `compile.log`. Each citing sentence makes a claim its source supports.
- Checked online: Langfuse URL (live, page "Token & Cost Tracking"); SWE-agent (NeurIPS 2024, author order matches);
  SWE-bench (ICLR 2024, authors match); GovReport (NAACL-HLT 2021, pp. 1419–1436); Lei et al. (JASA 113(523),
  1094–1111, 2018); Cawley & Talbot (JMLR 11, 2079–2107, 2010); Qwen2.5-Coder (arXiv 2409.12186, first author Hui).
- Checked from standard records, not online: HumanEval (2107.03374), MBPP (2108.07732), GSM8K (2110.14168), Dolly
  (Databricks blog 2023), TabFact (ICLR 2020), Guyon & Elisseeff (JMLR 3, 2003), Angelopoulos & Bates (2107.07511),
  Vovk et al. (Springer 2005).
- No changes needed.

## Not covered
- `truecost_methods_results.tex`, an older excerpt that was not updated.
- The coding median is 1,569.5 and the ideation median 190.5. The table shows them rounded (1,570 and 191).
- "any number" for the regrade was recomputed on 120-character answer excerpts, so it is approximate.

## Final-revision check (2026-11-17)
All text added on 2026-11-17 was checked against code, saved files or a recomputation. `match_numbers.py`: 442
checked, 13 unmatched, each hand-checked.
- Reproduced: 7B repaired-controller table, quality 45/56, drift 359/450 and 1,060,495 (`roar_calibration_p100/` vs
  audited export); 14B partial comparison; local correction (`artifacts/local_correction*.json`, ledger); local error
  breakdown 78%, 96, 573→361, 1,120→548 and 101/26 runs (`runs.sqlite`, read-only); stop-guard replay of
  `dolly:8155` (38,386 → stop at 1,142, run in a scratch artifacts copy); scheduling and routing
  (`schedule_results.json`, `routing_results.json`); risk-banded calibration score (re-ran `bandconf.py --final` with
  output redirected to scratch; same 0.941/0.891/2,695); wheel 13.7 MB.
- Code-checked: training eligibility, promotion gate, correction formula and budget floor, quota admission, 127.0.0.1
  binding, scope labels, runner limits, repaired-controller prompt/calculator, package exclusions.
- Online: LangSmith "Cost tracking" (per trace, run, project), OpenAI "Spend limits" (monthly org/project hard limits
  return 429), Zheng 2023, Fu 2024, FrugalGPT, RouteLLM (ICLR title "from preference data").
- Corrected: RouteLLM title; promotion gate now mentions the local hold-out check; correction can raise the tabular
  budget; after-request-1 MAE attributed to the active model, not the recorded forecast; clean install "completed a
  live run" (not "reproduced"); banded-budget explanation softened; correction "cannot lower coverage"; scope-label
  list matches code; runner file-size limit is macOS/Linux only; database "sent nowhere" (user can export); GPU-saving
  claim conditioned on the 4-GPU simulation; stop-guard example marked as a replay. AI disclosure removed (submitted
  separately).
