# Phase 4: agentic system

Implemented as approved: SQLite ledger, retraining by request plus manual workflow, proposed alert thresholds, daily report at 07:00 PKT, Groq via env vars.

## What was added
- `agents/`: state, ledger, alert_rules, context, forecast_agent, alert_agent, report_agent, drift_agent, retraining, runner, graph.
- `llm/service.py`, `observability/history.py`, `pipelines/agent_pipeline.py`, `config/alert_rules.yaml`.
- Config: `llm:` and `agents:` sections, `GROQ_API_KEY`, `NOTIFY_WEBHOOK_URL`. `requirements-agents.txt` (`langgraph`, `scipy`).
- Workflows: `agents.yml` (hourly), `retrain.yml` (manual).
- Fix: `ForecastService` reads the model family from the loaded model.

## Verification status (updated after porting to the main repo)
- `langgraph` is installed and the LangGraph workflow runs end to end on real data, producing the same `agent_status` as the sequential runner (`test_langgraph_graph_matches_sequential` passes).
- Hopsworks Model Registry is exercised through `registry_backend: hopsworks`; feature storage stays on CSV while the compute quota is frozen (the `hopsworks-sync` workflow mirrors rows).
- Still unverified: a real Groq API call (all LLM tests use fakes; `GROQ_API_KEY` is not set locally), `NOTIFY_WEBHOOK_URL` delivery, and the GitHub Actions runs themselves (need `GROQ_API_KEY`/`HOPSWORKS_API_KEY` secrets).

## Real-data run
Latest local run (Dec 30): `data_preparation ok`, `forecast_agent no_forecast` (features older than the 3-hour freshness limit - the last local data predates the hourly ingestion runs), `drift_agent ok` (drift flagged on all metrics; 7 retraining requests are pending in `data/ledger/forecast_ledger.db` for `retrain.yml` to resolve), `alert_agent`/`weather_report_agent` skipped, workflow `degraded`. It becomes fully useful once the hourly ingestion keeps data fresh.

See `AGENT_ARCHITECTURE.md`, `ALERT_RULES.md`, `DRIFT_DETECTION.md`, `LLM_LOGGING.md`.
