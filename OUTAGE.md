# Hopsworks Outage — Impact, Resilience and Recovery

This document records the Hopsworks Feature Store outage, what it affected, the
resilience architecture built in response, and what remains blocked. All statements
below are based on observed behaviour, not assumptions.

## 1. Timeline

| Date (UTC) | Event |
|---|---|
| ~2025-12-21 | Last successful Hopsworks feature-group write (Spark materialization job completed) |
| after 2025-12-21 | Project compute quota froze — every subsequent materialization job fails with `exceeded quota: frozen` |
| 2026-12 (Phase 4 CI run 52636638207) | `agents.yml` failed because `requirements-hopsworks.txt` was not installed — fixed separately |
| resilience work | `ResilientStore`/`ResilientRegistry`, checksums, backup export, recovery sync, dashboard implemented |

The exact freeze date is unknown; the last known-good write is Dec 21 and the first
observed failure is the quota error above. The REST API (login, feature-group reads,
model registry) kept working throughout — **only Spark compute was frozen**.

## 2. Affected components

| Component | Impact during outage | Mitigation now in place |
|---|---|---|
| Feature-group writes (`hopsworks` backend) | Every `save()` raised `StorageError` at the Spark materialization step | `ResilientStore` writes CSV first, always; Hopsworks attempted best-effort behind a circuit breaker |
| Feature-group reads | Worked (REST/FQS), but CSV is fresher anyway | `ResilientStore.load` prefers CSV, falls back to Hopsworks only when CSV is empty |
| Model Registry | **Never affected** — REST-only, verified listing/downloading/loading v1+v2 | `ResilientRegistry` merges local + remote versions; local registry is permanent fallback |
| Ingestion / forecasting / agents | Would have stopped if `storage.backend: hopsworks` raised | CSV remains source of truth; all pipelines run unchanged during the outage |
| AQICN datasets | Cannot be archived in Hopsworks by design | Always CSV (`BLOCKED_DATASETS`), unaffected |

## 3. What was NOT affected

- **CSV storage** — `data/raw`, `data/processed` untouched and authoritative.
- **Model Registry** — REST-only; all 7 metrics' models list/download/load fine.
- **Forecast ledger** — SQLite, local, unaffected.
- **Groq / Discord / alerting** — unrelated to Hopsworks.

## 4. Backup architecture

- `pipelines/backup.py` exports raw datasets, processed features, the forecast
  ledger and model artifacts into `backup_export/` with a manifest of SHA-256
  checksums, row counts, timestamps and schemas.
- `.github/workflows/backup.yml` runs it on a schedule and publishes snapshots as
  **GitHub Releases** (durable, versioned) — GitHub Actions artifacts are used only
  for temporary run outputs.
- Model artifacts are the real serialized files (`model.joblib`/`.pt` etc.), not
  just metadata; `artifact_manifest.json` (SHA-256 per file) is written at
  registration in both registries and verified on download
  (`registry/checksum.py` distinguishes `missing` legacy manifests from `mismatch`).
- No secrets are ever exported: the manifest records paths, hashes and row counts only.

## 5. Missing weather data

Investigation result: **there is no missing weather period**.

- `openmeteo_weather.csv`: 17,856 hourly rows, 2024-12-16 → 2026-12-29, **zero missing
  hours**, no duplicate timestamps.
- Column-level gaps are *variable availability*, not missing timestamps:
  - `uv_index`, `rain_probability`: only present for `source=openmeteo` rows (307 h,
    forecast API). The archive API does not publish them — they are forecast-only
    variables and are **never fabricated** for archive rows.
  - `weather_description`: was empty for all `openmeteo` (forecast API) rows due to a
    client bug — `weather_code` was requested but never mapped. Fixed; new rows get a
    description. Existing rows were left untouched.
- `openaq_air.csv` has ~2,288 missing hours — those are **AQI** gaps, deliberately not
  mixed with weather gaps.
- `openweather_weather.csv` holds irregular current-condition snapshots, not a
  continuous series — its "gaps" are expected sampling, not missing history.

## 6. Backfill methodology

`pipelines/weather_backfill.py`:

- Computes missing hourly timestamps only; existing rows are never rewritten.
- Fetches contiguous gap ranges from the Open-Meteo **Archive API (ERA5 reanalysis)**
  in ≤92-day chunks, only for gaps older than `openmeteo.archive_lag_days` (5) —
  recent hours belong to the forecast-API `past_days` fetch which also provides
  `rain_probability`/`uv_index`.
- Writes rows with `source="openmeteo_archive"`, keeping ERA5 reanalysis distinct from
  forecast-API observations (`openmeteo`) and OpenWeather rows.
- Verified live: `0 missing hours → nothing backfillable`.

## 7. Model availability

- Local registry (`models/registry/agentweather_*/v1`) holds all 7 metric models with
  `model_metadata.json` + `artifact_manifest.json` checksums — verified loadable.
- Hopsworks registry holds v1+v2 per metric; `ResilientRegistry` serves the merged view
  and downloads with checksum verification plus last-known-good fallback.
- **Retraining is never automatic**: 7 `data`-drift retraining requests remain `pending`
  until a human runs `retrain.yml` manually. A failed or unfinished training run cannot
  replace a working model — registration only happens after successful training, and the
  local registry keeps the previous version.

## 8. Original test-result preservation

- Pre-outage ledger rows were migrated in place: `forecast_records.provenance` was added
  via `ALTER TABLE` with default `'operational'` — all 504 existing rows are correctly
  labeled operational (they were generated at run time). No row was recalculated or
  overwritten.
- `forecast_predictions` CSV/FG history is append-only; backtests write separate rows.

## 9. Forecast provenance and backtest labeling

`forecast_records.provenance` ∈ {`operational`, `backtest`, `historical_observation`,
`reanalysis`}:

- `ForecastService.forecast(..., provenance=...)` validates the label; the agent
  pipeline always produces `operational`.
- Any retrospective forecast (historical `now`, replayed features) must pass
  `provenance="backtest"` — backtests are never mixed into operational metrics.
- `historical_observation` / `reanalysis` label stored observations (e.g. ERA5 rows),
  not model output.
- The dashboard shows the provenance breakdown from the ledger.

## 10. Recovery and synchronization

`pipelines/hopsworks_sync.py` (workflow `hopsworks-sync.yml`, every 6 h + manual):

1. **Probe** — login + feature-group listing; result recorded in
   `data/hopsworks_sync_state.json` (`meta.hopsworks_available`, `probe_detail`).
   Unreachable → dataset sync skipped, models still attempted (REST works even with
   frozen compute), exit 0 — CSV stays source of truth.
2. **Dataset sync** — per-row content hashes; only new/changed rows upload, in batches,
   state persisted after every batch; failed batches stay pending. Primary keys
   verified on the canonical frame; every successful `save()` is an Hopsworks upsert
   (idempotent, no duplicates).
3. **Model sync** — every local model version is checked against the remote registry;
   `training_metrics` equality identifies an already-registered equivalent (no
   re-upload), otherwise `register()` pushes artifacts + metadata + checksum manifest.
   Mapping `local vN -> remote vM` persisted in the sync ledger.
4. **Dashboard** (`app/dashboard.py` → `app/index.html`, regenerated by `agents.yml`)
   shows: last-updated (PKT), active storage/registry backends, Hopsworks availability,
   fallback state, last ingestion/forecast/agent run, pending sync rows, serving model
   versions — all from live metadata.

Backups are **never deleted after synchronization** — the sync ledger only records
what was confirmed; CSV and release snapshots remain.

## 11. Remaining limitations

- **Feature-group writes still unproven end-to-end**: every batch fails at Spark
  materialization while the quota is frozen. The sync workflow goes red on purpose —
  that is the honest signal. First successful upload must be observed before claiming
  Feature Store writes work.
- **GitHub cron delays**: scheduled workflows on this repo run hours late (observed
  ~8 h spacing on an hourly cron). Timely execution may need `workflow_dispatch` or a
  self-hosted runner.
- **`uv_index` history** cannot be backfilled (forecast-only variable); the UV model
  stays untrained until ~168 forecast-API rows accumulate (~5 days from Dec 29).
- **AQI gaps** in `openaq_air` are source-side and were not backfilled.
- Dashboard failover status depends on status files written at runtime; before the
  first `hopsworks`-backend run it honestly shows "no data yet".
