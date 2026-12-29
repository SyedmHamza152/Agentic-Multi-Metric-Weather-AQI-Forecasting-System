# Phase 4: agentic system

Implemented as approved: SQLite ledger, retraining by request plus manual workflow, proposed alert thresholds, daily report at 07:00 PKT, Groq via env vars.

## What was added
- `agents/`: state, ledger, alert_rules, context, forecast_agent, alert_agent, report_agent, drift_agent, retraining, runner, graph.
- `llm/service.py`, `observability/history.py`, `pipelines/agent_pipeline.py`, `config/alert_rules.yaml`.
- Config: `llm:` and `agents:` sections, `GROQ_API_KEY`, `NOTIFY_WEBHOOK_URL`. `requirements-agents.txt` (`langgraph`, `scipy`).
- Workflows: `agents.yml` (hourly), `retrain.yml` (manual).
- Fix: `ForecastService` reads the model family from the loaded model.

## Verification status (verified 2026-12-30 against live services)

| Component | Status | Evidence |
|---|---|---|
| Sequential + LangGraph runners | verified locally | `test_langgraph_graph_matches_sequential` passes; both ran end to end on real data |
| Forecast agent | verified locally + CI | 7/8 metrics forecast (168 ledger rows/run); `uv_index` correctly unavailable; stale features (> `max_feature_age_hours`) return `no_forecast`, never a guess |
| Hopsworks Model Registry | verified locally | all 7 models downloaded from registry v2 during a real pipeline run; `registry_backend: hopsworks` |
| Hopsworks Feature Store writes | NOT working | compute quota frozen (`exceeded quota: frozen`); `storage.backend` stays `csv`; `hopsworks-sync` workflow retries uploads but will keep failing until quota is restored |
| Groq LLM | verified with real API | `qwen/qwen3.8-27b` returns valid reports (~0.7 s); `llama-3.3-70b-versatile` is retired (HTTP 404) and `gpt-oss-*` reasoning models need `max_tokens` ≥ ~2000. Invalid/empty responses fall back to the deterministic template (`fallback_reason` stored) |
| Discord notifications | verified | `NOTIFY_WEBHOOK_URL` delivers via `content` field (fixed: Discord rejects `text`-only payloads with HTTP 400); webhook failures are logged + ledgered, never raised |
| Alert rules | verified locally | 7 active alerts generated from real forecasts; rules live in `config/alert_rules.yaml` |
| Drift detection | verified locally | PSI/KS + error-ratio checks ran on all supported metrics; 7 open `data`-kind events (see below). No `model`-kind (error-based) drift observed |
| Retraining | manual only by design | `retrain.yml` is `workflow_dispatch` only; drift never triggers training automatically |
| GitHub Actions | partially verified | `agents.yml` ran once via dispatch (run 52636638207): it exposed the missing `hopsworks` dependency — fixed by adding `requirements-hopsworks.txt`; failed agents now emit `::error::` annotations and exit non-zero, and the ledger commit runs `if: always()`. **No scheduled `agents.yml` run has completed yet** — GitHub cron on this repo is heavily delayed (ingestion `7 * * * *` observed ~8 h between runs instead of hourly). `hopsworks-sync` (`42 */6 * * *`) has zero runs because its first cron slot (00:42 UTC) had not arrived when last checked — trigger config verified valid |
| Secrets handling | verified | all workflows pass secrets only via `env:` (`${{ secrets.* }}`); nothing echoes or logs values |

## Drift evidence (7 pending retraining requests, reviewed 2026-12-30)

All 7 events are `kind=data`, `status=open`, `seen_count=5`, detected 2026-12-29T23:11Z. Identical scores across metrics (the drift agent scores the shared feature table once per metric): **139/155 features drifted (89% vs 20% threshold), max PSI 8.36 vs 0.25 threshold**. Top drifted features are rolling/lagged pressure, PM2.5 and US AQI windows (e.g. `pressure_hpa_roll_min_24h` PSI 8.36, KS p ~1e-90).

Interpretation: this is a large, uniform input-distribution shift, most plausibly the **source seam** — the 2-year ERA5 archive backfill vs the recent Open-Meteo *forecast-API* rows (and OpenWeather) produce systematically different feature distributions. It is NOT evidence of model degradation: zero `model`-kind (forecast-error) drift events exist. Recommendation: do not approve retraining on this evidence alone; first check whether the live window mixes sources and consider aligning the reference window. The 7 requests stay `pending` until `retrain.yml` is run manually.

## UV index data gap

`uv_index` is only published by the Open-Meteo **forecast** API — the archive (ERA5) API has no UV variable, so the 2-year backfill rows are all NULL. Forecast-API rows (`past_days: 30`) currently provide ~307 hourly UV values (2026-12-17 → 12-29), yielding only 68 complete 24 h training origins (need 168). Because `CSVStore` keeps the last row per key, UV values accumulate automatically as the 30-day window slides — roughly 24 new usable rows/day, so ~5 more days should cross the threshold. Optional faster path: a one-off `--mode historical --days 90 --include-openmeteo` run would backfill ~90 days of forecast-API UV, but it would also overwrite 90 days of ERA5 archive weather values with forecast-model values (keep="last" dedup) — that deepens the source seam behind the current drift flags, so it is **not** recommended until the drift question is resolved.

## Real-data run (2026-12-30, local, live Hopsworks registry + Groq + Discord)
`data_preparation ok` → `forecast_agent degraded` (7/8 metrics; `uv_index` has no model) → `alert_agent ok` (7 active alerts) → `weather_report_agent degraded` on the first run (LLM `invalid_response` under the retired/default model → template fallback; model since switched to `qwen/qwen3.8-27b`) → `drift_agent ok` (7 active events) → `retraining_requests ok` (7 pending). Workflow `degraded`, exit 0 — degraded is an expected state, `failed` agents now exit 1.

## Known limitations
- The daily report only fires at/after `agents.daily_report_hour_local` (07:00 PKT) and once per local day; alert-triggered updates respect `report_cooldown_hours`.
- `uv_index` has no trained model (insufficient history) until UV data accumulates.
- Feature-store writes remain unproven until the Hopsworks quota is unfrozen — do not treat `storage.backend: hopsworks` as working.

See `AGENT_ARCHITECTURE.md`, `ALERT_RULES.md`, `DRIFT_DETECTION.md`, `LLM_LOGGING.md`.
