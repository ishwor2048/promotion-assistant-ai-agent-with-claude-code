"""Offline tests for agent.py using a fake Messages client. No network, no paid calls."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

import agent
import tools

MODEL = "test-model"
SYSTEM = "You are a read-only promotion decision assistant."
CUSTOM = {
    "baseline_net_revenue": 100000,
    "baseline_contribution_profit": 30000,
    "proposed_net_revenue": 125000,
    "proposed_contribution_profit": 34000,
}


# --------------------------------------------------------------------------- #
# Fake client and helpers
# --------------------------------------------------------------------------- #


class FakeClient:
    """Records each request (deep-copied) and replays scripted responses or exceptions."""

    def __init__(self, *responses, on_create=None):
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.messages = self
        self._on_create = on_create

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if self._on_create:
            self._on_create(len(self.requests))
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def text(t):
    return SimpleNamespace(type="text", text=t)


def use(id_, name, input_):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=input_)


def resp(stop_reason, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


def final(t="Hold full rollout pending finance review."):
    return resp("end_turn", text(t))


def run(client, question="Should we repeat weekend-promo?", **kw):
    return agent.run_agent(question, client=client, model=MODEL, system_prompt=SYSTEM, **kw)


def tool_results(client, request_index):
    """tool_result blocks the agent sent in request #request_index (0-based)."""
    last = client.requests[request_index]["messages"][-1]
    assert last["role"] == "user"
    return last["content"]


def payload(block):
    return json.loads(block["content"])


GET = use("t1", "get_campaign_financials", {"campaign_id": "weekend-promo"})
SEARCH = use("t2", "search_promotion_policy", {"query": "repeat campaign below baseline profit"})
CALC = use("t3", "calculate_promotion_scenario", {"mode": "fixture", "campaign_id": "weekend-promo"})


@pytest.fixture
def dispatch_spy(monkeypatch):
    calls = []
    real = tools.dispatch_tool

    def spy(name, args):
        calls.append(name)
        return real(name, args)

    monkeypatch.setattr(tools, "dispatch_tool", spy)
    return calls


# --------------------------------------------------------------------------- #
# Successful run
# --------------------------------------------------------------------------- #


def test_successful_fixture_run():
    client = FakeClient(
        resp("tool_use", text("Looking up data."), GET, SEARCH),
        resp("tool_use", CALC),
        final(),
    )
    r = run(client)

    assert r.status == agent.STATUS_COMPLETED
    assert r.answer == "Hold full rollout pending finance review."
    assert (r.model_requests, r.tool_calls) == (3, 3)
    assert r.campaign_id == "weekend-promo"
    assert r.error is None
    calc = r.calculation
    assert calc["result"]["contribution_profit"] == 18000
    assert calc["changes_vs_baseline"]["contribution_profit"]["change_pct"] == -40.0
    assert calc["policy_outcome"]["status"] == tools.STATUS_FINANCE_REVIEW

    # Request configuration: finite tokens, three schemas, system prompt, model.
    for req in client.requests:
        assert req["model"] == MODEL and req["system"] == SYSTEM
        assert req["max_tokens"] == agent.MAX_OUTPUT_TOKENS > 0
        assert [t["name"] for t in req["tools"]] == [
            "get_campaign_financials", "search_promotion_policy", "calculate_promotion_scenario"
        ]

    # Assistant blocks preserved unchanged, including the text block.
    second = client.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert [b.type for b in second[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert second[1]["content"][1].id == "t1"

    # Batched results in ONE user message, IDs matched in order, no errors.
    batch = tool_results(client, 1)
    assert [b["tool_use_id"] for b in batch] == ["t1", "t2"]
    assert all(b["type"] == "tool_result" and "is_error" not in b for b in batch)
    assert payload(batch[0])["source_id"] == "finance:weekend-promo"
    assert payload(batch[1])["matches"][0]["source_id"] == "policy:promotion-approval"
    assert [b["tool_use_id"] for b in tool_results(client, 2)] == ["t3"]

    # Safe trace.
    assert [(e.order, e.tool, e.outcome, e.evidence_id) for e in r.trace] == [
        (1, "get_campaign_financials", "ok", "finance:weekend-promo"),
        (2, "search_promotion_policy", "ok", "policy:promotion-approval"),
        (3, "calculate_promotion_scenario", "ok", "finance:weekend-promo"),
    ]
    assert all(e.duration_ms >= 0 for e in r.trace)


def test_fixture_calculation_matches_retrieved_records_exactly():
    client = FakeClient(resp("tool_use", GET), resp("tool_use", CALC), final())
    r = run(client)
    retrieved = payload(tool_results(client, 1)[0])
    calc_sent = payload(tool_results(client, 2)[0])
    for period in ("baseline", "observed"):
        assert calc_sent[period] == retrieved[period]
        assert r.calculation[period] == retrieved[period]
    assert r.calculation == calc_sent  # displayed result is exactly what the model saw


def test_previous_campaign_id_is_passed_as_context():
    client = FakeClient(final("ok"))
    run(client, previous_campaign_id="weekend-promo")
    first = client.requests[0]["messages"][0]["content"]
    assert "Last completed campaign ID: weekend-promo" in first[0]["text"]
    assert first[1]["text"] == "Question: Should we repeat weekend-promo?"


# --------------------------------------------------------------------------- #
# Evidence rules: out-of-order and altered calculations
# --------------------------------------------------------------------------- #


def test_calculation_before_retrieval_is_rejected():
    client = FakeClient(resp("tool_use", CALC), final("Cannot confirm."))
    r = run(client)
    block = tool_results(client, 1)[0]
    assert block["tool_use_id"] == "t3" and block["is_error"] is True
    assert payload(block)["code"] == agent.AgentErrorCode.CAMPAIGN_NOT_RETRIEVED
    assert r.status == agent.STATUS_COMPLETED and r.calculation is None
    assert r.trace[0].outcome == agent.AgentErrorCode.CAMPAIGN_NOT_RETRIEVED


def test_calculation_in_same_batch_as_retrieval_is_rejected():
    client = FakeClient(resp("tool_use", GET, CALC), final())
    r = run(client)
    get_block, calc_block = tool_results(client, 1)
    assert "is_error" not in get_block
    assert calc_block["is_error"] and payload(calc_block)["code"] == agent.AgentErrorCode.CAMPAIGN_NOT_RETRIEVED
    assert r.calculation is None


def test_calculation_for_other_campaign_is_rejected():
    other = use("t9", "calculate_promotion_scenario", {"mode": "fixture", "campaign_id": "spring-sale"})
    client = FakeClient(resp("tool_use", GET), resp("tool_use", other), final())
    run(client)
    assert payload(tool_results(client, 2)[0])["code"] == agent.AgentErrorCode.CAMPAIGN_NOT_RETRIEVED


@pytest.mark.parametrize(
    "args, code",
    [
        ({"mode": "fixture", "campaign_id": "weekend-promo", "proposed_net_revenue": 1}, agent.AgentErrorCode.MIXED_MODE),
        ({"mode": "fixture", "campaign_id": "weekend-promo", "observed_revenue": 1}, tools.ErrorCode.UNKNOWN_FIELD),
        ({"mode": "fixture", "campaign_id": "weekend-promo", "remove_free_shipping": "yes"}, tools.ErrorCode.INVALID_TYPE),
        ({"mode": "forecast", "campaign_id": "weekend-promo"}, tools.ErrorCode.INVALID_VALUE),
    ],
)
def test_altered_or_unsupported_fixture_arguments_rejected(args, code):
    bad = use("t5", "calculate_promotion_scenario", args)
    client = FakeClient(resp("tool_use", GET), resp("tool_use", bad), final())
    r = run(client)
    block = tool_results(client, 2)[0]
    assert block["is_error"] and payload(block)["code"] == code
    assert r.calculation is None


def test_record_mismatch_after_dispatch_is_rejected(monkeypatch):
    real = tools.dispatch_tool

    def tampered(name, args):
        out = real(name, args)
        if name == "calculate_promotion_scenario" and out["ok"]:
            out["result"]["observed"]["revenue"] += 1
        return out

    monkeypatch.setattr(tools, "dispatch_tool", tampered)
    client = FakeClient(resp("tool_use", GET), resp("tool_use", CALC), final())
    r = run(client)
    block = tool_results(client, 2)[0]
    assert block["is_error"] and payload(block)["code"] == agent.AgentErrorCode.RECORD_MISMATCH
    assert r.calculation is None


# --------------------------------------------------------------------------- #
# Custom mode
# --------------------------------------------------------------------------- #


def custom_use(id_="c1", **overrides):
    return use(id_, "calculate_promotion_scenario", {"mode": "custom", **CUSTOM, **overrides})


def test_custom_calculation_matches_submitted_values_without_fixture(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fixture lookup in custom mode")

    monkeypatch.setattr(tools, "open_finance_db", boom)
    monkeypatch.setattr(tools, "load_campaign_records", boom)
    client = FakeClient(resp("tool_use", custom_use()), final("Supports a controlled test."))
    r = run(client, simulation_inputs=dict(CUSTOM))

    assert r.status == agent.STATUS_COMPLETED
    assert r.calculation["sources"][0] == "input:custom-simulation"
    assert r.calculation["baseline"]["net_revenue"] == 100000
    assert r.calculation["proposed"]["contribution_profit"] == 34000
    assert r.calculation["changes_vs_baseline"]["net_revenue"]["change_pct"] == 25.0
    assert r.calculation["changes_vs_baseline"]["contribution_profit"]["change"] == 4000
    assert r.campaign_id is None  # custom mode never updates retained campaign
    assert r.trace[0].evidence_id == "input:custom-simulation"
    assert json.dumps(CUSTOM, sort_keys=True) in client.requests[0]["messages"][0]["content"][0]["text"]


@pytest.mark.parametrize(
    "overrides, code",
    [
        ({"proposed_contribution_profit": 34001}, agent.AgentErrorCode.CUSTOM_INPUTS_MISMATCH),
        ({"proposed_net_revenue": 125000.0}, agent.AgentErrorCode.CUSTOM_INPUTS_MISMATCH),
        ({"baseline_net_revenue": "100000"}, agent.AgentErrorCode.CUSTOM_INPUTS_MISMATCH),
        ({"remove_free_shipping": False}, agent.AgentErrorCode.MIXED_MODE),
        ({"campaign_id": "weekend-promo"}, agent.AgentErrorCode.MIXED_MODE),
        ({"note": "x"}, tools.ErrorCode.UNKNOWN_FIELD),
    ],
)
def test_custom_altered_inputs_rejected(overrides, code):
    client = FakeClient(resp("tool_use", custom_use(**overrides)), final())
    r = run(client, simulation_inputs=dict(CUSTOM))
    block = tool_results(client, 1)[0]
    assert block["is_error"] and payload(block)["code"] == code
    assert r.calculation is None


def test_custom_missing_field_in_call_rejected():
    args = {"mode": "custom", **CUSTOM}
    del args["baseline_contribution_profit"]
    client = FakeClient(resp("tool_use", use("c1", "calculate_promotion_scenario", args)), final())
    run(client, simulation_inputs=dict(CUSTOM))
    assert payload(tool_results(client, 1)[0])["code"] == agent.AgentErrorCode.CUSTOM_INPUTS_MISMATCH


def test_custom_without_submitted_inputs_rejected():
    client = FakeClient(resp("tool_use", custom_use()), final())
    r = run(client)
    assert payload(tool_results(client, 1)[0])["code"] == agent.AgentErrorCode.CUSTOM_INPUTS_NOT_SUBMITTED
    assert r.calculation is None


def test_simulation_inputs_are_immutable_after_submission():
    submitted = dict(CUSTOM)

    def tamper(n):
        if n == 1:
            submitted["proposed_contribution_profit"] = 99999  # caller mutates mid-run

    client = FakeClient(
        resp("tool_use", custom_use("c1", proposed_contribution_profit=99999), custom_use("c2")),
        final(),
        on_create=tamper,
    )
    r = run(client, simulation_inputs=submitted)
    altered, original = tool_results(client, 1)
    assert altered["is_error"] and payload(altered)["code"] == agent.AgentErrorCode.CUSTOM_INPUTS_MISMATCH
    assert "is_error" not in original
    assert r.calculation["proposed"]["contribution_profit"] == 34000


@pytest.mark.parametrize(
    "inputs",
    [
        {**CUSTOM, "proposed_contribution_profit": 125001},  # profit > revenue
        {**CUSTOM, "baseline_net_revenue": -1},
        {**CUSTOM, "baseline_net_revenue": True},
        {**CUSTOM, "extra": 1},
        {k: v for k, v in CUSTOM.items() if k != "proposed_net_revenue"},
        "not a mapping",
    ],
)
def test_invalid_simulation_inputs_stop_before_any_model_request(inputs):
    client = FakeClient()
    r = run(client, simulation_inputs=inputs)
    assert r.status == agent.STATUS_INVALID_INPUT
    assert client.requests == [] and r.model_requests == 0


# --------------------------------------------------------------------------- #
# Handler errors and unknown tool
# --------------------------------------------------------------------------- #


def test_structured_handler_error_sets_is_error():
    missing = use("m1", "get_campaign_financials", {"campaign_id": "spring-sale"})
    client = FakeClient(resp("tool_use", missing), final("No data for that campaign."))
    r = run(client)
    block = tool_results(client, 1)[0]
    assert block["tool_use_id"] == "m1" and block["is_error"] is True
    assert payload(block)["code"] == tools.ErrorCode.CAMPAIGN_NOT_FOUND
    assert r.status == agent.STATUS_COMPLETED and r.campaign_id is None
    assert (r.trace[0].outcome, r.trace[0].evidence_id) == (tools.ErrorCode.CAMPAIGN_NOT_FOUND, None)


def test_unexpected_handler_exception_is_contained(monkeypatch):
    def broken(name, args):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(tools, "dispatch_tool", broken)
    client = FakeClient(resp("tool_use", GET, SEARCH), final())
    r = run(client)
    blocks = tool_results(client, 1)
    assert [b["tool_use_id"] for b in blocks] == ["t1", "t2"]
    for b in blocks:
        assert b["is_error"] and payload(b)["code"] == agent.AgentErrorCode.HANDLER_ERROR
        assert "secret" not in b["content"]
    assert r.status == agent.STATUS_COMPLETED


def test_unknown_tool_returns_error_with_matching_id():
    client = FakeClient(resp("tool_use", use("u1", "run_sql", {"sql": "DROP TABLE x"}), GET), final())
    r = run(client)
    bad, good = tool_results(client, 1)
    assert bad["tool_use_id"] == "u1" and bad["is_error"]
    assert payload(bad)["code"] == tools.ErrorCode.UNKNOWN_TOOL
    assert good["tool_use_id"] == "t1" and "is_error" not in good
    assert r.trace[0].tool == "<unknown>"


def test_non_object_tool_input_rejected():
    client = FakeClient(resp("tool_use", use("x1", "get_campaign_financials", "weekend-promo")), final())
    run(client)
    assert payload(tool_results(client, 1)[0])["code"] == tools.ErrorCode.INVALID_ARGUMENTS


# --------------------------------------------------------------------------- #
# Budgets
# --------------------------------------------------------------------------- #


def test_oversized_batch_is_not_partially_executed(dispatch_spy):
    batch = [use(f"b{i}", "search_promotion_policy", {"query": "finance review"}) for i in range(7)]
    client = FakeClient(resp("tool_use", *batch))
    r = run(client)
    assert r.status == agent.STATUS_BUDGET_EXHAUSTED and r.error["code"] == "TOOL_CALL_BUDGET"
    assert dispatch_spy == [] and r.trace == () and r.tool_calls == 0
    assert r.calculation is None and r.campaign_id is None


def test_tool_budget_counts_across_turns(dispatch_spy):
    first = [use(f"a{i}", "search_promotion_policy", {"query": "finance review"}) for i in range(4)]
    second = [use(f"b{i}", "search_promotion_policy", {"query": "finance review"}) for i in range(3)]
    client = FakeClient(resp("tool_use", *first), resp("tool_use", *second))
    r = run(client)
    assert r.status == agent.STATUS_BUDGET_EXHAUSTED and r.error["code"] == "TOOL_CALL_BUDGET"
    assert len(dispatch_spy) == 4 and r.tool_calls == 4


def test_exactly_six_tool_calls_allowed():
    batch = [use(f"b{i}", "search_promotion_policy", {"query": "finance review"}) for i in range(6)]
    client = FakeClient(resp("tool_use", *batch), final())
    r = run(client)
    assert r.status == agent.STATUS_COMPLETED and r.tool_calls == 6


def test_model_request_budget_no_tools_without_remaining_request(dispatch_spy):
    q = lambda i: use(f"s{i}", "search_promotion_policy", {"query": "finance review"})  # noqa: E731
    client = FakeClient(*(resp("tool_use", q(i)) for i in range(4)))
    r = run(client)
    assert r.status == agent.STATUS_BUDGET_EXHAUSTED and r.error["code"] == "MODEL_REQUEST_BUDGET"
    assert len(client.requests) == agent.MAX_MODEL_REQUESTS == 4
    assert len(dispatch_spy) == 3  # 4th batch not executed: nothing could read its results
    assert r.model_requests == 4 and r.tool_calls == 3


# --------------------------------------------------------------------------- #
# Provider and incomplete responses
# --------------------------------------------------------------------------- #


def test_provider_error_surfaces():
    exc = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.example.invalid"))
    client = FakeClient(exc)
    r = run(client)
    assert r.status == agent.STATUS_PROVIDER_ERROR
    assert r.error == {"code": "PROVIDER_ERROR", "type": "APIConnectionError", "status_code": None}
    assert r.model_requests == 1 and r.calculation is None


def test_provider_error_mid_run_discards_calculation():
    exc = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.example.invalid"))
    client = FakeClient(resp("tool_use", GET), resp("tool_use", CALC), exc)
    r = run(client)
    assert r.status == agent.STATUS_PROVIDER_ERROR
    assert r.calculation is None and r.campaign_id is None
    assert len(r.trace) == 2  # trace still shows what ran


@pytest.mark.parametrize(
    "response, code",
    [
        (resp("max_tokens", text("partial")), "INCOMPLETE_RESPONSE"),
        (resp("refusal"), "INCOMPLETE_RESPONSE"),
        (resp("tool_use", text("no tool block")), "INCOMPLETE_RESPONSE"),
        (resp("end_turn"), "EMPTY_ANSWER"),
        (resp("tool_use", use("", "search_promotion_policy", {"query": "x"})), "MALFORMED_TOOL_USE"),
        (resp("tool_use", GET, GET), "MALFORMED_TOOL_USE"),  # duplicate IDs
    ],
)
def test_incomplete_responses_surface(response, code):
    r = run(FakeClient(response))
    assert r.status == agent.STATUS_INCOMPLETE and r.error["code"] == code
    assert r.answer and r.calculation is None


@pytest.mark.parametrize("question", ["", "   ", None, "x" * (agent.MAX_QUESTION_LEN + 1)])
def test_invalid_question(question):
    client = FakeClient()
    r = run(client, question=question)
    assert r.status == agent.STATUS_INVALID_INPUT and client.requests == []


def test_invalid_previous_campaign_id():
    client = FakeClient()
    r = run(client, previous_campaign_id="Bad ID")
    assert r.status == agent.STATUS_INVALID_INPUT and client.requests == []


# --------------------------------------------------------------------------- #
# Safe trace and logs
# --------------------------------------------------------------------------- #


def test_trace_and_logs_exclude_question_arguments_output_and_secrets(caplog, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-SECRET")
    caplog.set_level(logging.DEBUG, logger="promotion_agent")
    question = "UNIQUE-QUESTION-MARKER should we repeat weekend-promo?"
    search = use("t2", "search_promotion_policy", {"query": "ARG-MARKER finance review"})
    client = FakeClient(resp("tool_use", GET, search), resp("tool_use", CALC), final("ANSWER-MARKER"))
    r = run(client, question=question)
    assert r.status == agent.STATUS_COMPLETED

    assert [f.name for f in dataclasses.fields(agent.TraceEntry)] == [
        "order", "tool", "outcome", "duration_ms", "evidence_id"
    ]
    rendered = caplog.text + repr(r.trace)
    for forbidden in ("UNIQUE-QUESTION-MARKER", "ARG-MARKER", "ANSWER-MARKER", "sk-ant",
                      "120000", "73000", "18000", "contribution", "Repeating a campaign"):
        assert forbidden not in rendered, forbidden
    assert "tool_call order=1 tool=get_campaign_financials outcome=ok" in caplog.text
    assert "run_end status=completed" in caplog.text
