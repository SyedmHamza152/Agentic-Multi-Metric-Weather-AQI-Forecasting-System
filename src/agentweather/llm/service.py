"""LLM service (Groq, OpenAI-compatible chat API) with timeouts, controlled retries, rate-limit handling,
latency tracking, response validation and full call logging.

An LLM failure NEVER stops the workflow: the caller gets `ok=False` and a status, and uses its deterministic
fallback. The API key is read from the environment, sent only in the Authorization header, and scrubbed from
everything that is logged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import pandas as pd
import requests

from agentweather.agents.ledger import ForecastLedger, iso, new_id
from agentweather.config.settings import LLMConfig
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)
Validator = Callable[[str], Tuple[bool, str]]


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    status: str = "ok"          # ok | disabled | timeout | rate_limited | auth_error | http_error | network_error | invalid_response
    latency_ms: int = 0
    attempts: int = 0
    error: str = ""
    call_id: str = ""


class LLMService:
    def __init__(self, config: LLMConfig, api_key: Optional[str], ledger: Optional[ForecastLedger] = None,
                 session=None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.config, self._key, self.ledger = config, api_key, ledger
        self.session = session or requests.Session()
        self._sleep, self._clock = sleep, clock
        self.calls_made = 0

    @property
    def available(self) -> bool:
        return bool(self.config.enabled and self._key)

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key and text else text

    def complete(self, agent: str, system: str, user: str, run_id: str = "",
                 validator: Optional[Validator] = None) -> LLMResult:
        if not self.config.enabled:
            return self._finish(agent, run_id, system, user, LLMResult(False, status="disabled", error="LLM disabled in settings"))
        if not self._key:
            return self._finish(agent, run_id, system, user, LLMResult(False, status="disabled", error="GROQ_API_KEY is not set"))

        cfg = self.config
        payload = {"model": cfg.model, "temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        started, result = self._clock(), LLMResult(False, status="network_error")
        for attempt in range(1, cfg.max_retries + 2):
            result.attempts = attempt
            retry_after = None
            try:
                resp = self.session.post(url, json=payload, headers=headers, timeout=cfg.timeout_seconds)
            except requests.exceptions.Timeout:
                result.status, result.error = "timeout", f"no response within {cfg.timeout_seconds}s"
            except requests.exceptions.RequestException as exc:
                result.status, result.error = "network_error", type(exc).__name__
            else:
                code = resp.status_code
                if code == 200:
                    text = self._extract(resp)
                    if text is None:
                        result.status, result.error = "invalid_response", "response had no message content"
                        break
                    if validator is not None:
                        good, why = validator(text)
                        if not good:
                            result.status, result.error, result.text = "invalid_response", f"validation failed: {why}", text
                            break
                    result.ok, result.status, result.text, result.error = True, "ok", text, ""
                    break
                if code == 429:
                    result.status, result.error = "rate_limited", "HTTP 429"
                    retry_after = self._retry_after(resp)
                elif code in (401, 403):
                    result.status, result.error = "auth_error", f"HTTP {code} (key rejected)"
                    break
                elif code >= 500:
                    result.status, result.error = "http_error", f"HTTP {code}"
                else:
                    result.status, result.error = "http_error", f"HTTP {code}"
                    break
            if attempt <= cfg.max_retries:
                wait = retry_after if retry_after is not None else cfg.backoff_seconds * (2 ** (attempt - 1))
                self._sleep(min(wait, cfg.max_retry_after_seconds))
        result.latency_ms = int((self._clock() - started) * 1000)
        return self._finish(agent, run_id, system, user, result)

    def _retry_after(self, resp) -> Optional[float]:
        try:
            return float(resp.headers.get("Retry-After"))
        except (TypeError, ValueError, AttributeError):
            return None

    @staticmethod
    def _extract(resp) -> Optional[str]:
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            return None
        return content.strip() if isinstance(content, str) and content.strip() else None

    def _finish(self, agent: str, run_id: str, system: str, user: str, result: LLMResult) -> LLMResult:
        result.call_id = new_id()
        if result.status != "disabled":
            self.calls_made += 1
        log = logger.info if result.ok else logger.warning
        log("LLM call agent=%s status=%s attempts=%d latency=%dms %s", agent, result.status, result.attempts,
            result.latency_ms, self._scrub(result.error))
        if self.ledger is not None:
            self.ledger.log_llm_call({
                "call_id": result.call_id, "run_id": run_id, "agent": agent, "timestamp_utc": iso(pd.Timestamp.now(tz="UTC")),
                "model": self.config.model, "prompt": self._scrub(f"SYSTEM:\n{system}\n\nUSER:\n{user}"),
                "response": self._scrub(result.text), "latency_ms": result.latency_ms, "status": result.status,
                "error": self._scrub(result.error), "attempts": result.attempts})
        result.error = self._scrub(result.error)
        return result
