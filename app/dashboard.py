"""AgentWeather operations dashboard — regenerates app/index.html from LIVE metadata.

Everything shown comes from actual execution artifacts, never hardcoded:

  - config/settings.yaml                  -> active storage backend, registry backend, city
  - data/hopsworks_sync_state.json        -> Hopsworks probe result, sync ledger, pending rows
  - data/storage_status.json              -> ResilientStore failover state (only when
                                             storage.backend=hopsworks has run at least once)
  - data/registry_status.json             -> ResilientRegistry failover state
  - data/ledger/forecast_ledger.db        -> last forecast, serving model versions, provenance
  - data/raw/*.csv                        -> last successful ingestion (max ingested_at_utc)

Run from the project root:  python app/dashboard.py
Stdlib + pandas + the agentweather package only; no web framework, no secrets.
"""
from __future__ import annotations

import argparse
import html
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentweather.config.settings import load_settings          # noqa: E402
from agentweather.utils.status_file import read_status          # noqa: E402

PKT = "Asia/Karachi"
OUT_HTML = PROJECT_ROOT / "app" / "index.html"


def _pkt(ts) -> str:
    """Any timestamp -> 'YYYY-MM-DD HH:MM PKT' (Asia/Karachi, UTC+5 no DST)."""
    if ts is None:
        return "—"
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert(PKT).strftime("%Y-%m-%d %H:%M PKT")


def _utc(ts) -> str:
    if ts is None:
        return "—"
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC").isoformat()


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _last_ingestion(settings) -> str:
    """Newest ingested_at_utc across raw CSVs — actual ingestion metadata."""
    newest = None
    for csv_path in Path(settings.storage.raw_dir).glob("*.csv"):
        try:
            s = pd.read_csv(csv_path, usecols=["ingested_at_utc"])["ingested_at_utc"].dropna()
        except (ValueError, OSError):
            continue
        if s.empty:
            continue
        local_max = pd.to_datetime(s, utc=True).max()
        newest = local_max if newest is None or local_max > newest else newest
    return _utc(newest)


def _ledger_facts(settings) -> dict:
    """Forecast ledger facts: last forecast, provenance mix, models currently serving."""
    facts = {"last_forecast_utc": None, "provenance": {}, "serving": {}, "last_agent_run_utc": None}
    db = settings.project_root / settings.agents.ledger_path
    if not db.exists():
        return facts
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT MAX(generated_at_utc) g, MAX(created_at_utc) c FROM forecast_records").fetchone()
        if row and row["g"]:
            facts["last_forecast_utc"] = row["g"]
        for r in conn.execute("SELECT provenance, COUNT(*) n FROM forecast_records GROUP BY provenance"):
            facts["provenance"][r["provenance"] or "unknown"] = r["n"]
        # the model/version that produced the newest forecast per metric = what is serving now
        for r in conn.execute(
                "SELECT metric, model_name, model_version, model_family, MAX(generated_at_utc) g "
                "FROM forecast_records WHERE model_name IS NOT NULL GROUP BY metric, model_name, "
                "model_version, model_family ORDER BY g DESC"):
            if r["metric"] not in facts["serving"]:
                facts["serving"][r["metric"]] = {
                    "model": f"{r['model_name']} v{r['model_version']}",
                    "family": r["model_family"], "since_utc": r["g"]}
        run = conn.execute("SELECT MAX(started_at_utc) s FROM agent_execution_logs").fetchone()
        facts["last_agent_run_utc"] = run["s"] if run else None
        conn.close()
    except sqlite3.Error:
        pass
    return facts


def collect_status() -> dict:
    settings = load_settings()
    root = settings.project_root
    sync_state = _read_json(root / "data" / "hopsworks_sync_state.json") or {}
    meta = sync_state.get("meta", {})
    storage_status = read_status(root / "data" / "storage_status.json") or {}
    registry_status = read_status(root / "data" / "registry_status.json") or {}
    ledger = _ledger_facts(settings)

    pending = meta.get("pending_rows") or {}
    reg = registry_status.get("registry") or {}
    reg_breaker = registry_status.get("breaker") or {}
    sto = storage_status.get("storage") or {}
    sto_breaker = storage_status.get("breaker") or {}

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "city": settings.city.name,
        "storage_backend": settings.storage.backend,
        "registry_backend": settings.training.registry_backend,
        "hopsworks": {
            "available": meta.get("hopsworks_available"),
            "probe_detail": meta.get("probe_detail", "no probe recorded yet"),
            "last_probe_utc": meta.get("last_probe_utc"),
        },
        "sync": {
            "last_run_utc": meta.get("last_run_utc"),
            "uploaded": meta.get("last_run_uploaded"),
            "failures": meta.get("last_run_failures"),
            "pending_rows": pending,
            "pending_total": sum(pending.values()) if pending else None,
        },
        "storage_failover": {
            "engaged": bool(storage_status),
            "hopsworks_ok": sto.get("hopsworks_ok"),
            "active": sto.get("active"),
            "last_error": sto.get("last_error"),
            "updated_utc": sto.get("updated_at"),
            "breaker_open": sto_breaker.get("open"),
        },
        "registry_failover": {
            "engaged": bool(registry_status),
            "preferred": reg.get("preferred"),
            "hopsworks_ok": reg.get("hopsworks_ok"),
            "active_fallback": reg.get("active"),
            "last_error": reg.get("last_error"),
            "updated_utc": reg.get("updated_at"),
            "breaker_open": reg_breaker.get("open"),
        },
        "last_ingestion_utc": _last_ingestion(settings),
        "last_forecast_utc": ledger["last_forecast_utc"],
        "last_agent_run_utc": ledger["last_agent_run_utc"],
        "provenance_counts": ledger["provenance"],
        "serving_models": ledger["serving"],
    }


def _esc(v) -> str:
    return html.escape(str(v))


def _pill(ok) -> str:
    if ok is True:
        return '<span class="pill ok">OK</span>'
    if ok is False:
        return '<span class="pill bad">DOWN</span>'
    return '<span class="pill unk">unknown</span>'


def render_html(s: dict) -> str:
    pending_rows = "".join(
        f"<tr><td>{_esc(k)}</td><td class='num'>{v:,}</td></tr>" for k, v in
        sorted((s["sync"]["pending_rows"] or {}).items())) or "<tr><td colspan=2>—</td></tr>"
    serving_rows = "".join(
        f"<tr><td>{_esc(m)}</td><td>{_esc(v['model'])}</td><td>{_esc(v['family'])}</td>"
        f"<td>{_pkt(v['since_utc'])}</td></tr>" for m, v in sorted(s["serving_models"].items())) \
        or "<tr><td colspan=4>—</td></tr>"
    prov_rows = "".join(
        f"<tr><td>{_esc(k)}</td><td class='num'>{v:,}</td></tr>"
        for k, v in sorted(s["provenance_counts"].items())) or "<tr><td colspan=2>—</td></tr>"
    pending_total = s["sync"]["pending_total"]
    pending_display = f"{pending_total:,}" if pending_total is not None else "—"

    def failover_block(title, f):
        if title == "storage" and not f["engaged"]:
            state = "CSV primary — Hopsworks failover not engaged"
        elif title == "model registry" and not f["engaged"]:
            state = "local registry — no remote status recorded"
        else:
            state = ("fallback ACTIVE" if f.get("hopsworks_ok") is False
                     else "Hopsworks serving" if f.get("hopsworks_ok") is True else "no data yet")
        breaker = "open (throttling)" if f.get("breaker_open") else "closed"
        return (f"<tr><td>{title}</td><td>{_esc(state)}</td><td>{_esc(f.get('active') or '—')}</td>"
                f"<td>{_esc(f.get('last_error') or '—')}</td><td>{_esc(breaker)}</td>"
                f"<td>{_pkt(f.get('updated_utc'))}</td></tr>")

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>AgentWeather — Operations</title>
<style>
 body{{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:2rem;background:#f6f7f9;color:#1c2430}}
 h1{{font-size:1.4rem}} h2{{font-size:1.05rem;margin-top:1.6rem}}
 table{{border-collapse:collapse;background:#fff;min-width:42rem}}
 td,th{{border:1px solid #dde2e8;padding:.35rem .7rem;text-align:left;font-size:.9rem}}
 th{{background:#eef1f5}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
 .pill{{padding:.1rem .55rem;border-radius:1rem;font-size:.8rem;font-weight:600}}
 .ok{{background:#d9f2e3;color:#146c2e}} .bad{{background:#fbdcdc;color:#8f1d1d}}
 .unk{{background:#eee;color:#555}} .meta{{color:#667;font-size:.8rem}}
</style></head><body>
<h1>AgentWeather — Operations Dashboard</h1>
<p class="meta">City: {_esc(s['city'])} · generated {_pkt(s['generated_utc'])} · all times Asia/Karachi</p>

<h2>Backends</h2>
<table><tr><th>Setting</th><th>Value</th></tr>
<tr><td>Storage backend</td><td>{_esc(s['storage_backend'])} (CSV fallback always on)</td></tr>
<tr><td>Model registry backend</td><td>{_esc(s['registry_backend'])} (local registry always on)</td></tr>
<tr><td>Hopsworks reachable</td><td>{_pill(s['hopsworks']['available'])} — {_esc(s['hopsworks']['probe_detail'])}
    <span class="meta">probed {_pkt(s['hopsworks']['last_probe_utc'])}</span></td></tr>
</table>

<h2>Failover status</h2>
<table><tr><th>Component</th><th>State</th><th>Fallback</th><th>Last error</th><th>Circuit breaker</th><th>Updated</th></tr>
{failover_block('storage (feature store)', s['storage_failover'])}
{failover_block('model registry', s['registry_failover'])}
</table>

<h2>Freshness</h2>
<table><tr><th>Signal</th><th>Timestamp (PKT)</th></tr>
<tr><td>Last successful ingestion</td><td>{_pkt(s['last_ingestion_utc'])}</td></tr>
<tr><td>Last successful forecast</td><td>{_pkt(s['last_forecast_utc'])}</td></tr>
<tr><td>Last agent workflow run</td><td>{_pkt(s['last_agent_run_utc'])}</td></tr>
<tr><td>Last sync run</td><td>{_pkt(s['sync']['last_run_utc'])}
    <span class="meta">({_esc(s['sync']['uploaded'])} uploaded, {_esc(s['sync']['failures'])} failures)</span></td></tr>
</table>

<h2>Pending synchronization to Hopsworks</h2>
<p class="meta">Total pending: <b>{pending_display}</b> rows</p>
<table><tr><th>Dataset</th><th>Pending rows</th></tr>{pending_rows}</table>

<h2>Forecast provenance (ledger)</h2>
<table><tr><th>Provenance</th><th>Rows</th></tr>{prov_rows}</table>

<h2>Models currently serving (latest forecast per metric)</h2>
<table><tr><th>Metric</th><th>Model</th><th>Family</th><th>Since (PKT)</th></tr>{serving_rows}</table>

<p class="meta">Regenerate with <code>python app/dashboard.py</code>. Sources: settings.yaml,
data/hopsworks_sync_state.json, data/*_status.json, data/ledger/forecast_ledger.db, data/raw/*.csv.</p>
</body></html>"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate app/index.html from live metadata")
    parser.add_argument("--out", default=str(OUT_HTML))
    args = parser.parse_args(argv)
    status = collect_status()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(status), encoding="utf-8")
    print(f"wrote {out} (generated {_pkt(status['generated_utc'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
