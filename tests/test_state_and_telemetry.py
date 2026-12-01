"""Offline tests for session_state.py, telemetry.py, the smoke integration and the
/review-stage skill. No network, no paid calls."""

from __future__ import annotations

import io
import json
import logging
import re
import subprocess
from pathlib import Path

import pytest

import agent
import session_state
import smoke
import telemetry
from agent import AgentResult, TraceEntry
from session_state import SessionState
from test_agent import CALC, GET, SEARCH, FakeClient, custom_use, final, resp, use

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / ".claude" / "skills" / "review-stage" / "SKILL.md"
FAKE_KEY = "sk-ant-test-NOT-A-REAL-KEY-456"
ENV = {"ANTHROPIC_API_KEY": FAKE_KEY, "ANTHROPIC_MODEL": "claude-opus-5-5"}
CUSTOM = {
    "baseline_net_revenue": 100000,
    "baseline_contribution_profit": 30000,
    "proposed_net_revenue": 125000,
    "proposed_contribution_profit": 34000,
}


def run(client, question, state=None, **kw):
    return agent.run_agent(
        question,
        client=client,
        model="test-model",
        system_prompt=smoke.load_system_prompt(),
        previous_campaign_id=state.campaign_id if state else None,
        **kw,
    )


def lookup_entry(campaign="weekend-promo", outcome="ok"):
    evidence = f"finance:{campaign}" if outcome == "ok" else None
    return TraceEntry(1, "get_campaign_financials", outcome, 0.1, evidence)


def context_text(client):
    return client.requests[0]["messages"][0]["content"][0]["text"]


def question_text(client):
    return client.requests[0]["messages"][0]["content"][1]["text"]


# --------------------------------------------------------------------------- #
# Session state: isolation, reset, verified-only updates
# --------------------------------------------------------------------------- #


def test_new_session_is_empty():
    assert SessionState().campaign_id is None


def test_sessions_are_isolated():
    a, b = SessionState(), SessionState()
    assert a.record_result(run(FakeClient(resp("tool_use", GET), final()), "Repeat weekend-promo?"))
    assert (a.campaign_id, b.campaign_id) == ("weekend-promo", None)
    b.clear()
    assert a.campaign_id == "weekend-promo"


def test_no_global_mutable_state_or_durable_storage():
    for name, value in vars(session_state).items():
        if name.startswith("__"):
            continue
        assert not isinstance(value, (dict, list, set, SessionState)), name
    src = Path(session_state.__file__).read_text(encoding="utf-8")
    for forbidden in ("open(", "sqlite3", "shelve", "pickle", "json.dump", "write_text", "os.environ"):
        assert forbidden not in src, forbidden
    with pytest.raises(AttributeError):
        SessionState().extra = 1  # __slots__: only the campaign ID can be held


def test_campaign_id_is_read_only_property():
    with pytest.raises(AttributeError):
        SessionState().campaign_id = "weekend-promo"


def test_clear_resets_and_next_run_has_no_previous_id():
    s = SessionState()
    s.record_result(run(FakeClient(resp("tool_use", GET), final()), "Repeat weekend-promo?"))
    s.clear()
    assert s.campaign_id is None
    client = FakeClient(final("Which campaign do you mean?"))
    run(client, "What about free shipping?", s)
    assert "No previous campaign ID is retained." in context_text(client)


def test_verified_lookup_updates_state():
    s = SessionState()
    r = run(FakeClient(resp("tool_use", GET), resp("tool_use", CALC), final()), "Repeat weekend-promo?")
    assert s.record_result(r) is True and s.campaign_id == "weekend-promo"


@pytest.mark.parametrize(
    "result",
    [
        # Claimed in text only, no lookup.
        AgentResult("completed", "weekend-promo is fine", (), None, "weekend-promo"),
        # Lookup failed.
        AgentResult("completed", "x", (lookup_entry(outcome="CAMPAIGN_NOT_FOUND"),), None, "weekend-promo"),
        # Lookup for a different campaign than claimed.
        AgentResult("completed", "x", (lookup_entry("other-promo"),), None, "weekend-promo"),
        # Evidence from the calculator only, not a lookup.
        AgentResult("completed", "x", (TraceEntry(1, "calculate_promotion_scenario", "ok", 0.1, "finance:weekend-promo"),), None, "weekend-promo"),
        # Run not completed, even with a good lookup.
        AgentResult("provider_error", "x", (lookup_entry(),), None, "weekend-promo"),
        AgentResult("budget_exhausted", "x", (lookup_entry(),), None, "weekend-promo"),
        # Malformed ID.
        AgentResult("completed", "x", (TraceEntry(1, "get_campaign_financials", "ok", 0.1, "finance:Bad ID"),), None, "Bad ID"),
        # No campaign (e.g. custom-only run).
        AgentResult("completed", "x", (), None, None),
    ],
)
def test_unverified_results_never_update_state(result):
    s = SessionState()
    s.record_result(run(FakeClient(resp("tool_use", GET), final()), "Repeat weekend-promo?"))
    assert s.record_result(result) is False
    assert s.campaign_id == "weekend-promo"  # unchanged


def test_failed_live_run_does_not_store_campaign():
    s = SessionState()
    r = run(FakeClient(resp("tool_use", GET), resp("max_tokens")), "Repeat weekend-promo?")
    assert r.status == agent.STATUS_INCOMPLETE
    assert s.record_result(r) is False and s.campaign_id is None


def test_custom_run_keeps_previous_campaign():
    s = SessionState()
    s.record_result(run(FakeClient(resp("tool_use", GET), final()), "Repeat weekend-promo?"))
    r = run(FakeClient(resp("tool_use", custom_use()), final()), "Try my numbers", s, simulation_inputs=CUSTOM)
    assert r.status == agent.STATUS_COMPLETED and r.campaign_id is None
    assert s.record_result(r) is False and s.campaign_id == "weekend-promo"


# --------------------------------------------------------------------------- #
# Precedence in controlled prompts (scripted fake model)
# --------------------------------------------------------------------------- #


def test_prompt_orders_explicit_before_retained():
    text = smoke.load_system_prompt()
    explicit = text.index("If the question names a campaign explicitly, use that campaign")
    retained = text.index("if the application context gives a last completed campaign ID")
    ask = text.index("ask which campaign the user means")
    assert explicit < retained < ask


def test_follow_up_without_campaign_receives_retained_id():
    s = SessionState()
    s.record_result(run(FakeClient(resp("tool_use", GET), final()), "Repeat weekend-promo?"))
    # Scripted model follows the prompt: no campaign named, so it uses the retained ID.
    client = FakeClient(resp("tool_use", GET), final())
    r = run(client, "And if we removed free shipping?", s)
    assert "Last completed campaign ID: weekend-promo" in context_text(client)
    assert "only if the question does not name a campaign explicitly" in context_text(client)
    assert s.record_result(r) and s.campaign_id == "weekend-promo"


def test_explicit_campaign_wins_and_unverified_explicit_id_is_not_stored():
    s = SessionState()
    s.record_result(run(FakeClient(resp("tool_use", GET), final()), "Repeat weekend-promo?"))
    # Scripted model follows the prompt: the question names spring-sale, so it looks that up.
    explicit = use("e1", "get_campaign_financials", {"campaign_id": "spring-sale"})
    client = FakeClient(resp("tool_use", explicit), final("No records for spring-sale."))
    r = run(client, "Should we repeat spring-sale?", s)
    assert question_text(client) == "Question: Should we repeat spring-sale?"
    assert "Last completed campaign ID: weekend-promo" in context_text(client)
    assert client.requests[1]["messages"][1]["content"][0].input == {"campaign_id": "spring-sale"}
    assert r.status == agent.STATUS_COMPLETED and r.campaign_id is None
    assert s.record_result(r) is False
    assert s.campaign_id == "weekend-promo"  # explicit but unverified ID never stored


def test_explicit_verified_campaign_replaces_retained(monkeypatch):
    s = SessionState()
    s.record_result(run(FakeClient(resp("tool_use", GET), final()), "Repeat weekend-promo?"))
    fake = AgentResult(
        "completed", "x", (lookup_entry("spring-sale"),), None, "spring-sale"
    )  # what a verified lookup of a second seeded campaign would produce
    assert s.record_result(fake) and s.campaign_id == "spring-sale"


# --------------------------------------------------------------------------- #
# Telemetry: exact fields and redaction
# --------------------------------------------------------------------------- #


def collect(result, **kw):
    lines: list[str] = []
    rid = telemetry.emit_run(result, duration_ms=12.345, sink=lines.append, **kw)
    return rid, [json.loads(line) for line in lines], lines


def test_request_ids_are_generated_and_unique():
    ids = {telemetry.new_request_id() for _ in range(100)}
    assert len(ids) == 100 and all(re.fullmatch(r"[0-9a-f]{32}", i) for i in ids)


def test_exact_fields_for_successful_run():
    r = run(FakeClient(resp("tool_use", GET, SEARCH), resp("tool_use", CALC), final()), "Repeat weekend-promo?")
    rid, records, _ = collect(r)
    assert [rec["event"] for rec in records] == ["tool_call"] * 3 + ["run_end"]
    assert {rec["request_id"] for rec in records} == {rid}
    for rec in records[:-1]:
        assert tuple(rec) == tuple(sorted(telemetry.TOOL_EVENT_FIELDS))
        assert set(rec) == set(telemetry.TOOL_EVENT_FIELDS)
    assert set(records[-1]) == set(telemetry.RUN_EVENT_FIELDS)
    assert [(x["order"], x["tool"], x["outcome"], x["error_code"]) for x in records[:-1]] == [
        (1, "get_campaign_financials", "ok", None),
        (2, "search_promotion_policy", "ok", None),
        (3, "calculate_promotion_scenario", "ok", None),
    ]
    assert records[-1] == {
        "event": "run_end", "request_id": rid, "status": "completed", "error_code": None,
        "model_requests": 3, "tool_calls": 3, "duration_ms": 12.3,
    }


def test_field_allowlists_are_exact():
    assert telemetry.TOOL_EVENT_FIELDS == (
        "event", "request_id", "order", "tool", "outcome", "error_code", "duration_ms"
    )
    assert telemetry.RUN_EVENT_FIELDS == (
        "event", "request_id", "status", "error_code", "model_requests", "tool_calls", "duration_ms"
    )


def test_tool_error_and_run_error_codes():
    missing = use("m1", "get_campaign_financials", {"campaign_id": "spring-sale"})
    r = run(FakeClient(resp("tool_use", missing, use("u1", "run_sql", {"sql": "x"})), resp("max_tokens")), "q")
    _, records, _ = collect(r)
    assert records[0]["outcome"] == "error" and records[0]["error_code"] == "CAMPAIGN_NOT_FOUND"
    assert records[1]["tool"] == "<unknown>" and records[1]["error_code"] == "UNKNOWN_TOOL"
    assert records[-1]["status"] == "incomplete" and records[-1]["error_code"] == "INCOMPLETE_RESPONSE"


def test_unsafe_values_are_sanitized():
    weird = AgentResult(
        "completed; DROP", "answer",
        (TraceEntry(1, "steal_secrets", "error: sk-ant-xyz leaked", -5, "finance:x"),),
        None, None, 1, 1, {"code": "bad code with spaces", "message": "secret detail"},
    )
    _, records, lines = collect(weird)
    assert records[0]["tool"] == "<unknown>" and records[0]["error_code"] == "OTHER"
    assert records[0]["duration_ms"] is None
    assert records[1]["status"] == "unknown" and records[1]["error_code"] == "OTHER"
    joined = "\n".join(lines)
    for forbidden in ("sk-ant", "secret", "DROP", "answer", "finance:x", "steal"):
        assert forbidden not in joined


def test_redaction_end_to_end(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    search = use("t2", "search_promotion_policy", {"query": "ARG-MARKER finance review"})
    client = FakeClient(resp("tool_use", GET, search), resp("tool_use", CALC), final("ANSWER-MARKER"))
    r = run(client, "QUESTION-MARKER repeat weekend-promo?", simulation_inputs=CUSTOM)
    _, _, lines = collect(r)
    joined = "\n".join(lines)
    for forbidden in ("QUESTION-MARKER", "ARG-MARKER", "ANSWER-MARKER", FAKE_KEY, "sk-ant",
                      "weekend-promo", "finance:", "policy:", "120000", "125000", "34000",
                      "contribution", "Repeating a campaign"):
        assert forbidden not in joined, forbidden


def test_emit_defaults_to_logger(caplog):
    caplog.set_level(logging.INFO, logger="promotion_telemetry")
    rid = telemetry.emit_run(AgentResult("completed", "a", (), None, None, 1, 0), duration_ms=1.0)
    records = [json.loads(m) for m in caplog.messages]
    assert records == [{
        "event": "run_end", "request_id": rid, "status": "completed", "error_code": None,
        "model_requests": 1, "tool_calls": 0, "duration_ms": 1.0,
    }]


def test_explicit_request_id_is_used():
    rid, records, _ = collect(AgentResult("completed", "a", (), None, None), request_id="abc123")
    assert rid == "abc123" and records[0]["request_id"] == "abc123"


# --------------------------------------------------------------------------- #
# Smoke integration
# --------------------------------------------------------------------------- #


def cli(argv, *responses):
    client = FakeClient(*responses)
    out, err = io.StringIO(), io.StringIO()
    code = smoke.main(argv, env=ENV, client_factory=lambda s: client, out=out, err=err)
    return code, out.getvalue(), err.getvalue(), client


def test_smoke_prints_verified_follow_up_id_and_no_telemetry_by_default():
    code, out, err, _ = cli(["Repeat weekend-promo?"], resp("tool_use", GET), resp("tool_use", CALC), final())
    assert code == 0 and err == ""
    assert "Follow-up campaign ID: weekend-promo" in out


def test_smoke_previous_id_is_context_only_not_stored():
    code, out, _, client = cli(["What about free shipping?", "--previous-campaign-id", "spring-sale"],
                               final("Which campaign?"))
    assert code == 0
    assert "Last completed campaign ID: spring-sale" in context_text(client)
    assert "Follow-up campaign ID: (none verified in this run)" in out


def test_smoke_telemetry_flag_writes_json_to_stderr_only():
    code, out, err, _ = cli(["QUESTION-MARKER weekend-promo?", "--telemetry"],
                            resp("tool_use", GET), resp("tool_use", CALC), final("ANSWER-MARKER"))
    assert code == 0
    records = [json.loads(line) for line in err.strip().splitlines()]
    assert [r["event"] for r in records] == ["tool_call", "tool_call", "run_end"]
    assert len({r["request_id"] for r in records}) == 1
    assert records[-1]["status"] == "completed"
    assert "QUESTION-MARKER" not in err and "ANSWER-MARKER" not in err and FAKE_KEY not in err
    assert '"event"' not in out


def test_smoke_telemetry_on_failed_run_returns_nonzero():
    code, _, err, _ = cli(["q", "--telemetry"], resp("refusal"))
    assert code == smoke.EXIT_RUN_FAILED
    assert json.loads(err.strip().splitlines()[-1])["status"] == "incomplete"


# --------------------------------------------------------------------------- #
# /review-stage skill: path and frontmatter
# --------------------------------------------------------------------------- #


def parse_frontmatter(text):
    assert text.startswith("---\n")
    head, body = text[4:].split("\n---\n", 1)
    fields = {}
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        assert sep and key.strip() == key and key, line
        fields[key] = value.strip().strip('"')
    return fields, body


def test_skill_path_exists_and_is_tracked_not_ignored():
    assert SKILL.is_file()
    assert SKILL.relative_to(ROOT).as_posix() == ".claude/skills/review-stage/SKILL.md"
    proc = subprocess.run(["git", "check-ignore", "-q", str(SKILL)], cwd=ROOT)
    assert proc.returncode == 1  # 1 = not ignored


def test_skill_frontmatter():
    fields, body = parse_frontmatter(SKILL.read_text(encoding="utf-8"))
    assert set(fields) == {"name", "description", "disable-model-invocation", "argument-hint", "allowed-tools"}
    assert fields["name"] == SKILL.parent.name == "review-stage"
    assert fields["disable-model-invocation"] == "true"
    assert 20 <= len(fields["description"]) <= 1024
    tools_allowed = [t.strip() for t in fields["allowed-tools"].split(", ")]
    for forbidden in ("Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch", "Bash"):
        assert forbidden not in tools_allowed, forbidden
    for t in tools_allowed:
        assert t in {"Read", "Grep", "Glob"} or re.fullmatch(r"Bash\((git (status|diff|ls-files|check-ignore|log)|\.venv/bin/python -m pytest):\*\)", t), t
    assert "$ARGUMENTS" in body


@pytest.mark.parametrize(
    "required",
    ["Do not edit, create, delete, stage or commit anything", "Make no API calls",
     "Allowlist", "Per-file checks", "Unsupported claims", "git diff --check",
     "REVIEW: PASS", "REVIEW: FINDINGS"],
)
def test_skill_body_covers_review_rules(required):
    assert required in SKILL.read_text(encoding="utf-8")
