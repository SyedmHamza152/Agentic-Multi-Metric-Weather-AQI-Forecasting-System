"""Everything the agents need, passed in explicitly so tests can swap in fakes (no network, no paid calls)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import requests

from agentweather.agents.alert_rules import AlertRules
from agentweather.agents.ledger import ForecastLedger, iso, new_id
from agentweather.config.settings import Settings
from agentweather.llm.service import LLMService
from agentweather.registry.local_registry import ModelRegistry
from agentweather.store.base import DataStore
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)


class Notifier:
    """Tell the team about something important. Always logged and stored in the ledger; optionally a webhook too."""

    def __init__(self, ledger: Optional[ForecastLedger] = None, webhook_url: Optional[str] = None, session=None) -> None:
        self.ledger, self.webhook_url = ledger, webhook_url
        self.session = session or requests.Session()

    def notify(self, run_id: str, subject: str, body: str) -> str:
        status, error = "logged", ""
        logger.warning("NOTIFY: %s | %s", subject, body)
        channel = "log"
        if self.webhook_url:
            channel = "log+webhook"
            message = f"*{subject}*\n{body}"
            # Discord webhooks take "content"; Slack-style webhooks take "text".
            payload = {"content": message} if "discord" in self.webhook_url else {"text": message}
            try:
                resp = self.session.post(self.webhook_url, json=payload, timeout=10)
                status = "sent" if resp.status_code < 300 else "webhook_failed"
                error = "" if status == "sent" else f"HTTP {resp.status_code}"
            except requests.exceptions.RequestException as exc:
                status, error = "webhook_failed", type(exc).__name__
            if status != "sent":
                logger.error("webhook notification failed: %s", error)
        if self.ledger is not None:
            self.ledger.add_notification({"notification_id": new_id(), "run_id": run_id,
                                          "created_at_utc": iso(pd.Timestamp.now(tz="UTC")), "channel": channel,
                                          "subject": subject, "body": body, "status": status, "error": error})
        return status


@dataclass
class AgentContext:
    settings: Settings
    ledger: ForecastLedger
    registry: ModelRegistry
    table_provider: Callable[[], pd.DataFrame]
    llm: LLMService
    notifier: Notifier
    rules: AlertRules
    forecast_store: Optional[DataStore] = None
    refresh_features: Optional[Callable[[], Any]] = None
    sleep: Callable[[float], None] = time.sleep
    _table: Optional[pd.DataFrame] = field(default=None, repr=False)

    def table(self, reload: bool = False) -> pd.DataFrame:
        if self._table is None or reload:
            self._table = self.table_provider()
        return self._table
