# TrueCost

TrueCost is a local web app that forecasts an LLM agent run's total tokens, with a calibrated 90% budget, before the
first model request. It updates the forecast after every request and can stop a run once it passes its budget. It was
built as a DS 440 capstone prototype at Penn State.

```bash
pip install truecost-0.1.0-py3-none-any.whl   # Python 3.9-3.13
truecost                                       # opens http://127.0.0.1:8766
```

Live runs need Ollama with `qwen2.5-coder:7b` and/or `qwen2.5-coder:14b`. Replay mode and the forecasts work without
it. The first start copies the bundled model files to a per-user data folder (`truecost --where` prints it). Runs are
saved there in `runs.sqlite`, including task text.

Held-out results on 450 task groups: point MAE 343 tokens, 97% of runs within budget, cap-risk AUC 0.98. The results
are validated only for qwen2.5-coder 7B/14B, the V1 controller and eight task families.
