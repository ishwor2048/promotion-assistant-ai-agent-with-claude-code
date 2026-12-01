"""Structured JSON telemetry built only from the safe trace and run status.

Each run gets a generated request ID. One JSON line is emitted per tool call and
one at the end of the run. Records are built from an explicit allowlist of
fields: no question text, answer text, tool arguments, tool results, figures or
credentials can appear, because they are never read here.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any, Callable

from agent import AgentResult, TraceEntry

logger = logging.getLogger("promotion_telemetry")

TOOL_EVENT_FIELDS = ("event", "request_id", "order", "tool", "outcome", "error_code", "duration_ms")
RUN_EVENT_FIELDS = (
    "event", "request_id", "status", "error_code", "model_requests", "tool_calls", "duration_ms"
)

_KNOWN_TOOLS = frozenset(
    {"get_campaign_financials", "search_promotion_policy", "calculate_promotion_scenario"}
)
_KNOWN_STATUSES = frozenset(
    {"completed", "budget_exhausted", "provider_error", "incomplete", "invalid_input"}
)
_CODE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def new_request_id() -> str:
    return uuid.uuid4().hex


def _safe_code(value: Any) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) and _CODE_PATTERN.fullmatch(value) else "OTHER"


def _safe_duration(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return round(float(value), 1)
    return None


def _check_fields(record: dict[str, Any], allowed: tuple[str, ...]) -> None:
    if tuple(record) != allowed:  # guards future edits; survives python -O
        raise RuntimeError("telemetry record fields drifted from the allowlist")


def tool_event(request_id: str, entry: TraceEntry) -> dict[str, Any]:
    ok = entry.outcome == "ok"
    record = {
        "event": "tool_call",
        "request_id": request_id,
        "order": entry.order if isinstance(entry.order, int) else None,
        "tool": entry.tool if entry.tool in _KNOWN_TOOLS else "<unknown>",
        "outcome": "ok" if ok else "error",
        "error_code": None if ok else _safe_code(entry.outcome),
        "duration_ms": _safe_duration(entry.duration_ms),
    }
    _check_fields(record, TOOL_EVENT_FIELDS)
    return record


def run_event(request_id: str, result: AgentResult, duration_ms: float) -> dict[str, Any]:
    error = result.error if isinstance(result.error, dict) else {}
    record = {
        "event": "run_end",
        "request_id": request_id,
        "status": result.status if result.status in _KNOWN_STATUSES else "unknown",
        "error_code": _safe_code(error.get("code")),
        "model_requests": result.model_requests,
        "tool_calls": result.tool_calls,
        "duration_ms": _safe_duration(duration_ms),
    }
    _check_fields(record, RUN_EVENT_FIELDS)
    return record


def emit_run(
    result: AgentResult,
    *,
    duration_ms: float,
    request_id: str | None = None,
    sink: Callable[[str], None] | None = None,
) -> str:
    """Emit JSON lines for one run to ``sink`` (or the telemetry logger). Returns the request ID."""
    request_id = request_id or new_request_id()
    write = sink or logger.info
    for entry in result.trace:
        write(json.dumps(tool_event(request_id, entry), sort_keys=True))
    write(json.dumps(run_event(request_id, result, duration_ms), sort_keys=True))
    return request_id
