# Drift detection

## Data drift
Per model feature (calendar features excluded) the live window (last `live_window_hours`, 72) is compared with the model's training
window from registry metadata (`train_start..train_end`).
- **PSI** with 10 reference-quantile bins (epsilon 1e-4): <0.1 stable, 0.1 to 0.25 moderate, >=0.25 significant.
- **KS statistic and p-value** are stored for reference only; hourly data is autocorrelated so p-values are optimistic.
- Drift is declared when >= 20% of features have PSI >= 0.25. Fewer than 100 reference rows, 24 live rows or 5 comparable features gives `insufficient_data` (no verdict).

## Model drift
Stored forecasts (ledger) are matched with later observed values. Over the last 168 h: recent RMSE (MAE-style circular error for wind direction, Brier for rain) vs the registered validation score.
- Drift if ratio > 1.5 with at least 48 matched pairs; fewer pairs gives `insufficient_history`.
- Also stored: first-half vs second-half error (`worsening` if > 1.2x) and the error slope per day.

## Events and retraining
Each condition is **one** event per kind and metric (`drift_events`); repeat sightings increase `seen_count`. When the condition clears the event resolves.
A drift event of kind `data` or `model` creates one **retraining request** per metric (`retraining_requests`, status pending) and a notification (log, ledger, optional `NOTIFY_WEBHOOK_URL`). Nothing retrains automatically.
To approve: run the `retrain.yml` workflow (or the two pipelines locally), then `python -m agentweather.pipelines.agent_pipeline --resolve-retraining completed --note "..."`. That closes pending requests and open drift events of those metrics. A new model only replaces the registered one if it beats it by the Phase 3 margin.

## Caveats
Observed data so far is short (about 530 hours): the reference window is about 15 days, so PSI on a 72 h live window is noisy and a regime change (for example an AQI episode) shows up as drift. On the real Phase 1 data the first run flagged data drift (all 34 features, max PSI 5.2); treat that as a signal to look at, not proof the model is wrong. Model drift needs 48 past forecasts matched to observations, so it stays `insufficient_history` until the agents have run for a while.
