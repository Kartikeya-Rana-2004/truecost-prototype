# Scheduling simulation v1 (written 2026-11-12, before running)

Question: on a fixed GPU pool, does ordering work by the pre-run TrueCost forecast let critical requests wait less than
FIFO or priority-only ordering, and how much more load can the pool take at a fixed critical waiting-time target?

- Jobs: the 900 held-out calibration-partition attempts (450 groups x 2 models, seed 440; seeds are identical). Each
  job keeps its measured ROAR wall-seconds (V100), actual tokens and the active prototype model's pre-run forecast
  (model `v20261111-143706-medianloss`, which never saw these runs in training).
- Forecast GPU time: per-model linear fit seconds ~ a + b * tokens on the training partition (seed 440), applied to
  the forecast tokens. Fitted once; no tuning on calibration runs.
- Simulation (truecost/schedule.py): Poisson arrivals at a target load, 4 identical GPUs, one attempt per GPU, no
  preemption; 20% of jobs tagged critical at random; 4,000 jobs per run, first 10% dropped; 5 seeds (440-444).
- Policies: fifo, priority, forecast, oracle (true time, upper bound).
- Report: critical p95/mean wait, batch p95/p99/mean wait, utilisation, at loads 0.70, 0.80, 0.90; and the highest
  load (grid 0.50-0.98 by 0.02, 3 seeds) at which critical p95 wait <= 10 s and <= 30 s.
- Sensitivity: critical share 10% and 40% at load 0.90; 8 GPUs at load 0.90.
- Caveats stated up front: single-stream service (no batching), synthetic arrivals and random priority tags, V100
  timings; results are a simulation, not a measured deployment.

## Addendum (2026-11-12, after the first run, before this rerun)
The first run showed that priority tags alone already meet the critical waiting targets (max load 0.98 for priority,
forecast and oracle), and that shortest-forecast-first starves long batch jobs (batch p99 241 s vs 105 s for priority
at load 0.90). Added before rerunning: (1) policy `forecast_aged`: a batch job that has waited more than 60 s goes next
after critical jobs, oldest first; the 60 s limit is fixed, not tuned. (2) A second capacity target on batch work:
highest load at which batch p95 wait <= 60 s. Everything else unchanged. Both runs are reported.
