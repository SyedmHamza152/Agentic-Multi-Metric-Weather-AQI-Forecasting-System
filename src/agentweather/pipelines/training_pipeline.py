"""Phase 3 pipeline: processed features -> train all model families -> select -> register -> report.

    python -m agentweather.pipelines.training_pipeline
    python -m agentweather.pipelines.training_pipeline --metrics aqi --families ridge random_forest --no-register
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from agentweather.config.settings import load_settings
from agentweather.models.data import load_training_table
from agentweather.models.reporting import write_report
from agentweather.models.training import train_all
from agentweather.registry.factory import get_registry
from agentweather.store import CSVStore, get_store
from agentweather.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="AgentWeather Phase 3 training")
    p.add_argument("--metrics", nargs="*", help="subset of forecast metrics (default: all in settings)")
    p.add_argument("--families", nargs="*", help="subset of model families (default: all in settings)")
    p.add_argument("--no-register", action="store_true", help="train and report but do not touch the model registry")
    args = p.parse_args(argv)

    settings = load_settings()
    setup_logging(settings.log_level, settings.project_root / "logs")
    store = get_store(settings) if settings.storage.backend == "hopsworks" else CSVStore(settings.storage.processed_dir)
    table = load_training_table(store)
    registry = None if args.no_register else get_registry(settings)
    report = train_all(table, settings, registry, args.metrics, args.families, register=not args.no_register)
    out = Path(settings.training.report_dir)
    out = out if out.is_absolute() else settings.project_root / out
    paths = write_report(report, out)
    for metric, r in report["results"].items():
        logger.info("%-17s %-24s %s", metric, r["status"], r.get("reason", ""))
    logger.info("reports written to %s", paths["markdown"].parent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
