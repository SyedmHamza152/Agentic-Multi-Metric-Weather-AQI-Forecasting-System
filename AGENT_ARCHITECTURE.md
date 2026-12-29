# Agent architecture (Phase 4)

Four agents cooperate in **one** LangGraph `StateGraph` with one shared, typed state (`agents/state.py: AgentState`). They are
not four chatbots: the Forecast Agent produces data, the Alert Agent applies deterministic rules to it, the Report Agent
explains it, and the Drift Agent audits the models behind it.

```mermaid
flowchart TD
    S([start]) --> P[prepare_data<br/>refresh features, load table]
    P -->|data_ready| F[Forecast Agent<br/>24h x 8 metrics]
    P -->|no data| Z[finalize]
    F -->|forecast ok| A[Alert Agent<br/>rules from alert_rules.yaml]
    F -->|no forecast| D
    A -->|daily report due or new significant alert| R[Weather Report Agent<br/>Groq LLM + template fallback]
    A -->|otherwise| D[Drift Agent<br/>data drift + model drift]
    R --> D
    D -->|open drift event| T[Retraining request<br/>ledger + notification]
    D -->|none| Z
    T --> Z
    Z --> E([end])
```

| Agent | Input | Output | LLM? |
|---|---|---|---|
| Forecast | newest feature row, registered models | 24 hourly values per metric (`forecast_records`), latest *observed* values | no |
| Alert | forecast | alerts with severity, audience, threshold, expected value, explanation, action | optional rephrase, off by default |
| Weather Report | forecast, observations, alerts | headline/body/advice, JSON, saved in `weather_reports` | yes, with validation and template fallback |
| Drift | table, registry metadata, past forecasts | PSI/KS data drift, error-based model drift, events | no |

## Design decisions
- **Shared state, pure nodes.** Node logic lives in plain functions `fn(state, ctx) -> update`. `agents/runner.py` wraps each in `make_node` (logging, bounded retries) and holds the routers, so `agents/graph.py` (LangGraph) and `run_sequential` (no langgraph needed) use identical routing.
- **Failure isolation.** An agent exception is caught, recorded in `errors`, `agent_status` and `agent_execution_logs`, and the routers continue with whatever can still run. Only transient errors (OS/network/storage/API) are retried, `agents.max_retries` times.
- **Never invent.** No model, stale features or missing data means `no_forecast`/`unavailable`, no alerts and no report, never a guess.
- **Forecasts and observations are separate** in state, in the report facts and in wording.
- **Ledger** (`agents/ledger.py`, SQLite, standard library): `forecast_records, alert_records, weather_reports, drift_events, retraining_requests, agent_execution_logs, llm_calls, notifications`. Append-only except status of drift events and retraining requests.
- **Retraining is a request, never automatic.** See `DRIFT_DETECTION.md`.

## Running
`python -m agentweather.pipelines.agent_pipeline` (LangGraph) or `--sequential`. History: `--history` or `python -m agentweather.observability.history`.
GitHub Actions: `agents.yml` (hourly at :22), `retrain.yml` (manual).
