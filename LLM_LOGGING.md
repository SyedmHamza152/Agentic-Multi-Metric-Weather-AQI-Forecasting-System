# LLM usage and logging

Provider: Groq through its OpenAI-compatible HTTP endpoint (`llm.base_url`, `llm.model`), called with `requests` in `llm/service.py`. Key from env `GROQ_API_KEY` (GitHub secret); without it the system works with the deterministic template.

**Every call** is one row in `llm_calls`: call_id, run_id, agent, timestamp, model, prompt, response, latency, status, error, attempts. The key is replaced by `***` in any stored text; it is sent only in the Authorization header.

| Status | Behaviour |
|---|---|
| ok | validated output returned |
| disabled | `llm.enabled` false or no key; no request made |
| timeout / network_error / 5xx | retried up to `max_retries` with exponential backoff |
| rate_limited (429) | retried, honouring Retry-After (capped at `max_retry_after_seconds`) |
| auth_error (401/403), other 4xx | not retried |
| invalid_response | missing content or failed validation; not retried; caller falls back |

Report validation: JSON with headline/body/advice, length limits, the words forecast/expected present, and **every number in the text must be in the supplied facts** (tolerance 0.51; 24, 2.5, 10 allowed). Failures use the template and store `fallback_reason` in `weather_reports`.
Prompts contain only computed facts. Unit tests use fake sessions and never call Groq. Inspect with `ExecutionHistory.llm_calls()`.
