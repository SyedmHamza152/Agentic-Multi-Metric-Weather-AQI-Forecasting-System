# Alert rules

Rules live in `config/alert_rules.yaml` and are applied by plain code (`agents/alert_agent.py`). The LLM never creates, removes
or changes an alert, severity or threshold.

**The thresholds are my proposals and should be reviewed** (AQI bands follow US EPA categories; others are reasonable defaults for Lahore, not official guidance).

| Rule | Metric | Fires when any forecast hour is | Severities (general audience) |
|---|---|---|---|
| aqi_high | US AQI | >= | medium 151, high 201, critical 301 (sensitive and outdoor workers also low 101) |
| heat | temperature | >= | medium 40, high 45 |
| cold, heavy_rain, rain_likely, uv_high, strong_wind, humid, dry_air | see yaml | >= / <= | see yaml |

- **Audiences:** general, sensitive, outdoor_workers, each with its own thresholds and recommended action.
- **Evaluation:** for each rule and audience the highest severity whose threshold is crossed is reported once per episode, with peak hour (PKT), window start/end, expected value, threshold and unit. A value exactly at the threshold fires.
- **No forecast, no alert.** A metric without a forecast creates nothing.
- **Duplicates:** an alert is `is_new` unless the same rule and audience was stored within `agents.report_cooldown_hours` at the same or higher severity. Escalation counts as new.
- **Report triggers:** daily after 07:00 PKT (once per local day), or after a new alert at or above `agents.significant_severity` if the last report is older than the cooldown.
- **Optional LLM rephrase** (`agents.llm_explain_alerts`, default false): rejected if the text contains a number not in the alert.
- Loader validation rejects unknown metrics, bad comparisons, thresholds that do not get stricter, and missing actions.
