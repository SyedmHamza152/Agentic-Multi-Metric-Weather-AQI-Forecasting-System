"""Write the measured training results to JSON and a Markdown comparison report. Only numbers that were measured."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from agentweather.models.metrics import primary_metric_name


def _fmt(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def _overall(ev: Optional[Dict], key: str) -> str:
    return _fmt(ev["overall"].get(key)) if ev else "n/a"


def render_markdown(report: Dict[str, Any]) -> str:
    lines = ["# Model Comparison Report", "",
             f"Generated (UTC): {report['generated_at_utc']}. Every number below was measured by "
             "`python -m agentweather.pipelines.training_pipeline`; nothing is estimated or copied from elsewhere.", ""]
    for metric, r in report["results"].items():
        prim = primary_metric_name(metric)
        lines += [f"## {metric}", "", f"Status: **{r['status']}**. {r.get('reason', '')}", ""]
        if "rows" in r:
            lines.append(f"Rows (complete 24 h targets): {r['rows']}")
            lines.append("")
        if "baseline" not in r:
            continue
        lines += [f"Primary metric: **{prim}** (lower is better). Secondary metrics shown where they apply.", "",
                  f"| Model | status | val {prim} | val MAE/F1 | test {prim} | test MAE/F1 |", "|---|---|---|---|---|---|"]
        second = "f1" if metric == "rain_probability" else ("circ_rmse" if metric == "wind_direction" else "mae")
        b = r["baseline"]
        lines.append(f"| baseline (same hour yesterday) | ok | {_overall(b['val'], prim)} | {_overall(b['val'], second)} "
                     f"| {_overall(b['test'], prim)} | {_overall(b['test'], second)} |")
        for fam, c in r["candidates"].items():
            if c["status"] != "ok":
                lines.append(f"| {fam} | {c['status']}: {c.get('reason', '')} | | | | |")
            else:
                lines.append(f"| {fam} | ok | {_overall(c['val'], prim)} | {_overall(c['val'], second)} "
                             f"| {_overall(c['test'], prim)} | {_overall(c['test'], second)} |")
        sel = r.get("selection", {})
        lines += ["", f"Selected (validation only): **{sel.get('winner')}**. {sel.get('reason', '')}"]
        reg = r.get("registered")
        if reg:
            lines.append(f"Registry: {reg.get('decision')}; version: {reg.get('version')}")
        win = sel.get("winner")
        if win:
            lines += ["", f"Per-horizon validation {prim} for the selected model vs baseline:", "",
                      "| Horizon (h) | model | baseline |", "|---|---|---|"]
            for h in (1, 3, 6, 12, 18, 24):
                m = r["candidates"][win]["val"]["per_horizon"][h - 1].get(prim)
                bb = b["val"]["per_horizon"][h - 1].get(prim)
                lines.append(f"| {h} | {_fmt(m)} | {_fmt(bb)} |")
        lines.append("")
    return "\n".join(lines)


def write_report(report: Dict[str, Any], directory: Path) -> Dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path, md_path = directory / "training_report.json", directory / "model_comparison.md"
    json_path.write_text(json.dumps(report, indent=2, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))
    md_path.write_text(render_markdown(report))
    return {"json": json_path, "markdown": md_path}
