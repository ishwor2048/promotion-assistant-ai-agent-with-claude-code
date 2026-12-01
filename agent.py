"""Manual Messages API tool loop for the Promotion Decision Agent (SCOPE.md §9–§11).

``run_agent`` drives one user turn against an injectable Anthropic Messages client
(anything with ``client.messages.create(**kwargs)``). It enforces:

- at most ``MAX_MODEL_REQUESTS`` model requests and ``MAX_TOOL_CALLS`` requested
  client tool calls per run, with a finite ``MAX_OUTPUT_TOKENS``;
- all-or-nothing batches: an assistant turn whose tool calls would exceed the
  tool budget, or that arrives when no model request remains to read the
  results, is not executed at all;
- evidence rules for the calculator (fixture mode needs records retrieved in an
  earlier turn of this run; custom mode needs exact agreement with the
  immutable, pre-validated ``simulation_inputs``).

Financial data flows only through tool results sent to the model and the
returned ``calculation``. The safe ``trace`` and the log carry only call order,
tool name, outcome, duration and evidence ID.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import tools

logger = logging.getLogger("promotion_agent")

MAX_MODEL_REQUESTS = 4
MAX_TOOL_CALLS = 6
MAX_OUTPUT_TOKENS = 4096
MAX_QUESTION_LEN = 2000

STATUS_COMPLETED = "completed"
STATUS_BUDGET_EXHAUSTED = "budget_exhausted"
STATUS_PROVIDER_ERROR = "provider_error"
STATUS_INCOMPLETE = "incomplete"
STATUS_INVALID_INPUT = "invalid_input"

CALCULATOR = "calculate_promotion_scenario"
FINANCIALS = "get_campaign_financials"


class AgentErrorCode:
    """Agent-level tool error codes, in addition to tools.ErrorCode."""

    CAMPAIGN_NOT_RETRIEVED = "CAMPAIGN_NOT_RETRIEVED"
    MIXED_MODE = "MIXED_MODE"
    CUSTOM_INPUTS_NOT_SUBMITTED = "CUSTOM_INPUTS_NOT_SUBMITTED"
    CUSTOM_INPUTS_MISMATCH = "CUSTOM_INPUTS_MISMATCH"
    RECORD_MISMATCH = "RECORD_MISMATCH"
    HANDLER_ERROR = "HANDLER_ERROR"


@dataclass(frozen=True)
class TraceEntry:
    order: int
    tool: str
    outcome: str  # "ok" or an error code
    duration_ms: float
    evidence_id: str | None


@dataclass(frozen=True)
class AgentResult:
    status: str
    answer: str
    trace: tuple[TraceEntry, ...] = ()
    calculation: dict[str, Any] | None = None  # verified calculator result (completed runs only)
    campaign_id: str | None = None  # verified campaign for UI state (completed runs only)
    model_requests: int = 0
    tool_calls: int = 0
    error: dict[str, Any] | None = None


@dataclass
class _RunState:
    simulation_inputs: Mapping[str, int] | None
    # campaign_id -> (baseline, observed) visible to the model in an earlier turn
    retrieved: dict[str, tuple[dict[str, int], dict[str, int]]] = field(default_factory=dict)
    pending: dict[str, tuple[dict[str, int], dict[str, int]]] = field(default_factory=dict)
    calculation: dict[str, Any] | None = None
    campaign_id: str | None = None
    trace: list[TraceEntry] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Input preparation
# --------------------------------------------------------------------------- #


def _freeze_simulation_inputs(raw: Any) -> Mapping[str, int]:
    if not isinstance(raw, Mapping):
        raise tools.ToolError(tools.ErrorCode.INVALID_TYPE, "simulation_inputs must be a mapping.")
    unknown = sorted(set(raw) - set(tools.CUSTOM_FIELDS))
    if unknown:
        raise tools.ToolError(tools.ErrorCode.UNKNOWN_FIELD, f"Unknown field(s): {', '.join(unknown)}.", unknown[0])
    missing = [f for f in tools.CUSTOM_FIELDS if f not in raw]
    if missing:
        raise tools.ToolError(tools.ErrorCode.MISSING_FIELD, f"Missing field '{missing[0]}'.", missing[0])
    values = {f: raw[f] for f in tools.CUSTOM_FIELDS}
    tools.compute_custom_scenario(**values)  # full validation; raises ToolError
    return MappingProxyType(values)


def _build_user_content(
    question: str, previous_campaign_id: str | None, inputs: Mapping[str, int] | None
) -> list[dict[str, str]]:
    context = ["Application context (not written by the user):"]
    if previous_campaign_id:
        context.append(
            f"- Last completed campaign ID: {previous_campaign_id}. Use it only if the "
            "question does not name a campaign explicitly."
        )
    else:
        context.append("- No previous campaign ID is retained.")
    if inputs is not None:
        context.append(
            "- Submitted custom simulation inputs (whole USD): "
            + json.dumps(dict(inputs), sort_keys=True)
            + ". For a custom calculation, call calculate_promotion_scenario with "
            "mode='custom' and exactly these values."
        )
    else:
        context.append("- No custom simulation inputs were submitted.")
    return [
        {"type": "text", "text": "\n".join(context)},
        {"type": "text", "text": f"Question: {question}"},
    ]


# --------------------------------------------------------------------------- #
# Evidence rules
# --------------------------------------------------------------------------- #


def _error(code: str, message: str, field_name: str | None = None) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message, "field": field_name}}


def _strip_profit(record: Mapping[str, Any]) -> dict[str, Any]:
    return {k: record.get(k) for k in tools.FINANCE_FIELDS}


def _check_calculator_preconditions(args: Any, state: _RunState) -> dict[str, Any] | None:
    """Return an error envelope if the call must not run; None to proceed to dispatch."""
    if not isinstance(args, dict):
        return None  # dispatcher reports INVALID_ARGUMENTS
    mode = args.get("mode")
    if mode == "fixture":
        mixed = [f for f in tools.CUSTOM_FIELDS if f in args]
        if mixed:
            return _error(AgentErrorCode.MIXED_MODE, f"Custom field '{mixed[0]}' is not allowed in fixture mode.", mixed[0])
        campaign_id = args.get("campaign_id")
        if not isinstance(campaign_id, str) or campaign_id not in state.retrieved:
            return _error(
                AgentErrorCode.CAMPAIGN_NOT_RETRIEVED,
                "Call get_campaign_financials for this campaign and read its result before "
                "calculating a fixture scenario.",
                "campaign_id",
            )
        return None
    if mode == "custom":
        mixed = [f for f in (*tools.PRESET_SWITCHES, "campaign_id") if f in args]
        if mixed:
            return _error(AgentErrorCode.MIXED_MODE, f"Field '{mixed[0]}' is not allowed in custom mode.", mixed[0])
        inputs = state.simulation_inputs
        if inputs is None:
            return _error(
                AgentErrorCode.CUSTOM_INPUTS_NOT_SUBMITTED,
                "No custom simulation inputs were submitted; custom mode is unavailable.",
            )
        unknown = sorted(set(args) - {"mode", *tools.CUSTOM_FIELDS})
        if unknown:
            return _error(tools.ErrorCode.UNKNOWN_FIELD, f"Unknown field(s): {', '.join(unknown)}.", unknown[0])
        for name in tools.CUSTOM_FIELDS:
            value = args.get(name)
            if type(value) is not int or value != inputs[name]:
                return _error(
                    AgentErrorCode.CUSTOM_INPUTS_MISMATCH,
                    f"'{name}' must equal the submitted simulation value exactly.",
                    name,
                )
        return None
    return None  # missing/invalid mode: dispatcher reports it


def _verify_fixture_result(result: Mapping[str, Any], state: _RunState) -> dict[str, Any] | None:
    expected = state.retrieved.get(result.get("campaign_id"))
    if expected is None:
        return _error(AgentErrorCode.CAMPAIGN_NOT_RETRIEVED, "Campaign records were not retrieved in this run.")
    baseline, observed = expected
    if _strip_profit(result.get("baseline", {})) != baseline or _strip_profit(result.get("observed", {})) != observed:
        return _error(AgentErrorCode.RECORD_MISMATCH, "Calculator records do not match the retrieved records.")
    return None


def _evidence_id(name: str, result: Mapping[str, Any]) -> str | None:
    if name == FINANCIALS:
        return result.get("source_id")
    if name == "search_promotion_policy":
        matches = result.get("matches") or []
        return matches[0].get("source_id") if matches else None
    if name == CALCULATOR:
        sources = result.get("sources") or []
        return sources[0] if sources else None
    return None


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #


def _execute_tool_use(block: Any, state: _RunState) -> dict[str, Any]:
    name = getattr(block, "name", None)
    args = getattr(block, "input", None)
    started = time.perf_counter()

    envelope: dict[str, Any] | None = None
    if name == CALCULATOR:
        envelope = _check_calculator_preconditions(args, state)
    if envelope is None:
        try:
            envelope = tools.dispatch_tool(name, args)
        except Exception:  # handler bug: never leak details to the model or logs
            envelope = _error(AgentErrorCode.HANDLER_ERROR, "The tool failed unexpectedly.")
    if envelope.get("ok") and name == CALCULATOR and envelope["result"].get("mode") == "fixture":
        mismatch = _verify_fixture_result(envelope["result"], state)
        if mismatch is not None:
            envelope = mismatch

    duration_ms = round((time.perf_counter() - started) * 1000, 1)
    # Model-supplied names are logged only if they are known tools.
    tool_name = name if isinstance(name, str) and name in tools._HANDLERS else "<unknown>"
    if envelope.get("ok"):
        result = envelope["result"]
        outcome, evidence = "ok", _evidence_id(tool_name, result)
        if name == FINANCIALS:
            state.pending[result["campaign_id"]] = (
                _strip_profit(result["baseline"]),
                _strip_profit(result["observed"]),
            )
            state.campaign_id = result["campaign_id"]
        elif name == CALCULATOR:
            state.calculation = copy.deepcopy(result)
            if result.get("mode") == "fixture":
                state.campaign_id = result["campaign_id"]
        content, is_error = json.dumps(result, sort_keys=True), False
    else:
        outcome, evidence = envelope["error"]["code"], None
        content, is_error = json.dumps(envelope["error"], sort_keys=True), True

    entry = TraceEntry(len(state.trace) + 1, tool_name, outcome, duration_ms, evidence)
    state.trace.append(entry)
    logger.info(
        "tool_call order=%d tool=%s outcome=%s duration_ms=%.1f evidence=%s",
        entry.order, entry.tool, entry.outcome, entry.duration_ms, entry.evidence_id,
    )
    tool_result: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id, "content": content}
    if is_error:
        tool_result["is_error"] = True
    return tool_result


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #


def _finish(state: _RunState, status: str, answer: str, requests: int, calls: int,
            error: dict[str, Any] | None = None) -> AgentResult:
    completed = status == STATUS_COMPLETED
    logger.info("run_end status=%s model_requests=%d tool_calls=%d", status, requests, calls)
    return AgentResult(
        status=status,
        answer=answer,
        trace=tuple(state.trace),
        calculation=state.calculation if completed else None,
        campaign_id=state.campaign_id if completed else None,
        model_requests=requests,
        tool_calls=calls,
        error=error,
    )


def run_agent(
    question: str,
    *,
    client: Any,
    model: str,
    system_prompt: str,
    previous_campaign_id: str | None = None,
    simulation_inputs: Mapping[str, Any] | None = None,
) -> AgentResult:
    empty = _RunState(simulation_inputs=None)

    # ---- validate inputs before any model request ----
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION_LEN:
        return _finish(empty, STATUS_INVALID_INPUT, "Please enter a question.", 0, 0,
                       {"code": tools.ErrorCode.INVALID_VALUE, "field": "question"})
    if previous_campaign_id is not None:
        try:
            tools._validate_campaign_id(previous_campaign_id)
        except tools.ToolError as exc:
            return _finish(empty, STATUS_INVALID_INPUT, "The retained campaign ID is invalid.", 0, 0,
                           {"code": exc.code, "field": "previous_campaign_id"})
    inputs: Mapping[str, int] | None = None
    if simulation_inputs is not None:
        try:
            inputs = _freeze_simulation_inputs(simulation_inputs)
        except tools.ToolError as exc:
            return _finish(empty, STATUS_INVALID_INPUT, f"Invalid simulation inputs: {exc.message}", 0, 0,
                           exc.to_dict())

    state = _RunState(simulation_inputs=inputs)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": _build_user_content(question.strip(), previous_campaign_id, inputs)}
    ]
    requests = calls = 0

    while True:
        if requests >= MAX_MODEL_REQUESTS:
            return _finish(state, STATUS_BUDGET_EXHAUSTED, "Stopped: model request budget reached.",
                           requests, calls, {"code": "MODEL_REQUEST_BUDGET"})
        requests += 1
        try:
            response = client.messages.create(
                model=model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system_prompt,
                tools=tools.TOOL_SCHEMAS,
                messages=messages,
            )
        except Exception as exc:  # provider/network/client failure
            return _finish(state, STATUS_PROVIDER_ERROR, "The model provider request failed.", requests, calls,
                           {"code": "PROVIDER_ERROR", "type": type(exc).__name__,
                            "status_code": getattr(exc, "status_code", None)})

        content = list(getattr(response, "content", None) or [])
        stop_reason = getattr(response, "stop_reason", None)
        messages.append({"role": "assistant", "content": content})  # preserve all blocks unchanged
        tool_uses = [b for b in content if getattr(b, "type", None) == "tool_use"]
        text = "\n".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text").strip()

        if stop_reason == "end_turn" and not tool_uses:
            if not text:
                return _finish(state, STATUS_INCOMPLETE, "The model returned no answer.", requests, calls,
                               {"code": "EMPTY_ANSWER"})
            return _finish(state, STATUS_COMPLETED, text, requests, calls)

        if stop_reason != "tool_use" or not tool_uses:
            return _finish(state, STATUS_INCOMPLETE, "The model response was incomplete.", requests, calls,
                           {"code": "INCOMPLETE_RESPONSE", "stop_reason": stop_reason})

        ids = [getattr(b, "id", None) for b in tool_uses]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            return _finish(state, STATUS_INCOMPLETE, "The model returned malformed tool calls.", requests, calls,
                           {"code": "MALFORMED_TOOL_USE"})

        # All-or-nothing batch checks, before executing anything.
        if calls + len(tool_uses) > MAX_TOOL_CALLS:
            return _finish(state, STATUS_BUDGET_EXHAUSTED, "Stopped: tool call budget reached.",
                           requests, calls, {"code": "TOOL_CALL_BUDGET", "requested": len(tool_uses)})
        if requests >= MAX_MODEL_REQUESTS:
            return _finish(state, STATUS_BUDGET_EXHAUSTED, "Stopped: model request budget reached.",
                           requests, calls, {"code": "MODEL_REQUEST_BUDGET"})

        calls += len(tool_uses)
        results = [_execute_tool_use(block, state) for block in tool_uses]
        # Records become usable evidence only once the model has seen them.
        state.retrieved.update(state.pending)
        state.pending.clear()
        messages.append({"role": "user", "content": results})  # one message for the whole batch
