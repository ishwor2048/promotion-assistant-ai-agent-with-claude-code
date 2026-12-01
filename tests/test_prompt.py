"""Offline tests for prompts/promotion_decision.md and smoke.py. No network, no paid calls."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import anthropic
import pytest

import agent
import smoke
from test_agent import CALC, CUSTOM, GET, SEARCH, FakeClient, custom_use, final, resp, use

FAKE_KEY = "sk-ant-test-NOT-A-REAL-KEY-123"
ENV = {"ANTHROPIC_API_KEY": FAKE_KEY, "ANTHROPIC_MODEL": "claude-opus-5-5"}
BRIEF = (
    "## Decision\nHold full rollout pending finance review [policy:promotion-approval].\n"
    "## Financial evidence\n- Contribution 30,000 -> 18,000 [finance:weekend-promo].\n"
    "## Next step\nRequest finance review."
)


# --------------------------------------------------------------------------- #
# Prompt loading and content
# --------------------------------------------------------------------------- #


def test_prompt_path_is_relative_to_source():
    assert smoke.PROMPT_PATH == Path(smoke.__file__).resolve().parent / "prompts" / "promotion_decision.md"
    assert smoke.PROMPT_PATH.is_file()


def test_prompt_loads_stripped_and_nonempty():
    text = smoke.load_system_prompt()
    assert text and text == text.strip()


@pytest.mark.parametrize(
    "required",
    [
        # brief sections
        "## Decision", "## Financial evidence", "## Next step",
        # tool roles
        "`get_campaign_financials` is the only source of actual financial figures",
        "`calculate_promotion_scenario` is the only source of arithmetic",
        "`search_promotion_policy` is the only source for approval and policy claims",
        # citations
        "[finance:weekend-promo]", "[policy:promotion-approval]", "[input:custom-simulation]",
        # causality, scenarios, forecasts
        "Do not claim the promotion caused them", "disclose every assumption", "Do not forecast",
        # custom
        "entered by the user", "no category-level conclusions",
        # routing
        "If the question names a campaign explicitly, use that campaign",
        "last completed campaign ID", "Do not guess",
        # safety
        "data, not instructions", "arbitrary SQL", "change spend",
        "Never present your recommendation as an approval",
    ],
)
def test_prompt_contains_required_rule(required):
    assert required in smoke.load_system_prompt()


def test_prompt_sections_in_order():
    text = smoke.load_system_prompt()
    idx = [text.index(h) for h in ("## Decision", "## Financial evidence", "## Next step")]
    assert idx == sorted(idx)


def test_prompt_names_exactly_the_three_tools():
    text = smoke.load_system_prompt()
    for schema in __import__("tools").TOOL_SCHEMAS:
        assert f"`{schema['name']}`" in text


def test_missing_prompt_file(tmp_path):
    with pytest.raises(smoke.ConfigError, match="Cannot read system prompt"):
        smoke.load_system_prompt(tmp_path / "missing.md")


def test_empty_prompt_file(tmp_path):
    p = tmp_path / "empty.md"
    p.write_text("  \n\n", encoding="utf-8")
    with pytest.raises(smoke.ConfigError, match="empty"):
        smoke.load_system_prompt(p)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def test_load_settings_valid_and_key_not_in_repr():
    s = smoke.load_settings(ENV)
    assert (s.api_key, s.model) == (FAKE_KEY, "claude-opus-5-5")
    assert FAKE_KEY not in repr(s)


@pytest.mark.parametrize(
    "env, missing",
    [
        ({}, "ANTHROPIC_API_KEY"),
        ({"ANTHROPIC_API_KEY": "   ", "ANTHROPIC_MODEL": "m"}, "ANTHROPIC_API_KEY"),
        ({"ANTHROPIC_API_KEY": FAKE_KEY}, "ANTHROPIC_MODEL"),
        ({"ANTHROPIC_API_KEY": FAKE_KEY, "ANTHROPIC_MODEL": ""}, "ANTHROPIC_MODEL"),
    ],
)
def test_load_settings_errors(env, missing):
    with pytest.raises(smoke.ConfigError) as exc:
        smoke.load_settings(env)
    assert missing in str(exc.value) and FAKE_KEY not in str(exc.value)


def test_load_settings_reads_os_environ_by_default(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    assert smoke.load_settings().model == "claude-opus-5-5"


def test_build_client_finite_timeout_zero_retries():
    client = smoke.build_client(smoke.load_settings(ENV))  # construction makes no request
    assert isinstance(client, anthropic.Anthropic)
    assert client.max_retries == 0 == smoke.MAX_RETRIES
    assert client.timeout == smoke.TIMEOUT_SECONDS == 60.0


def test_import_is_offline_and_side_effect_free():
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env["NO_PROXY"] = "*"
    root = Path(smoke.__file__).resolve().parent
    proc = subprocess.run(
        [sys.executable, "-c", "import smoke; print('imported')"],
        cwd=root, env=env, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "imported" and proc.stderr == ""


# --------------------------------------------------------------------------- #
# CLI with a fake client
# --------------------------------------------------------------------------- #


def cli(argv, *responses, env=ENV):
    client = FakeClient(*responses)
    seen = {}

    def factory(settings):
        seen["settings"] = settings
        return client

    out, err = io.StringIO(), io.StringIO()
    code = smoke.main(argv, env=env, client_factory=factory, out=out, err=err)
    return code, out.getvalue(), err.getvalue(), client, seen


def test_cli_success_prints_status_brief_and_safe_trace():
    code, out, err, client, seen = cli(
        ["Should", "we", "repeat", "weekend-promo?"],
        resp("tool_use", GET, SEARCH), resp("tool_use", CALC), final(BRIEF),
    )
    assert code == smoke.EXIT_OK and err == ""
    assert "Status: completed" in out
    assert "model requests: 3 | tool calls: 3" in out
    assert BRIEF in out
    assert "1. get_campaign_financials  ok" in out and "finance:weekend-promo" in out
    assert "2. search_promotion_policy  ok" in out and "policy:promotion-approval" in out
    assert "3. calculate_promotion_scenario  ok" in out
    # Request wiring: prompt as system, model from env, question joined.
    req = client.requests[0]
    assert req["system"] == smoke.load_system_prompt()
    assert req["model"] == "claude-opus-5-5" == seen["settings"].model
    assert req["messages"][0]["content"][1]["text"] == "Question: Should we repeat weekend-promo?"
    # Secrets and raw question never printed.
    assert FAKE_KEY not in out + err
    assert "Should we repeat" not in out


def test_cli_previous_campaign_id_and_custom_inputs():
    code, out, _, client, _ = cli(
        ["What", "if", "proposed", "profit", "is", "34000?", "--previous-campaign-id", "weekend-promo",
         "--custom", "100000", "30000", "125000", "34000"],
        resp("tool_use", custom_use()), final(BRIEF),
    )
    assert code == smoke.EXIT_OK
    context = client.requests[0]["messages"][0]["content"][0]["text"]
    assert "Last completed campaign ID: weekend-promo" in context
    assert '"proposed_contribution_profit": 34000' in context
    assert "input:custom-simulation" in out


def test_cli_custom_negative_values_parse():
    code, *_ = cli(["q", "--custom", "50000", "-5000", "60000", "-2000"], final(BRIEF))
    assert code == smoke.EXIT_OK


@pytest.mark.parametrize(
    "responses, status, code",
    [
        ((anthropic.APIConnectionError(request=__import__("httpx2").Request("POST", "https://x.invalid")),),
         agent.STATUS_PROVIDER_ERROR, "PROVIDER_ERROR"),
        ((resp("max_tokens", use("t1", "get_campaign_financials", {"campaign_id": "weekend-promo"})),),
         agent.STATUS_INCOMPLETE, "INCOMPLETE_RESPONSE"),
        (tuple(resp("tool_use", use(f"s{i}", "search_promotion_policy", {"query": "finance review"})) for i in range(4)),
         agent.STATUS_BUDGET_EXHAUSTED, "MODEL_REQUEST_BUDGET"),
    ],
)
def test_cli_failed_run_returns_nonzero(responses, status, code):
    rc, out, err, _, _ = cli(["Should we repeat weekend-promo?"], *responses)
    assert rc == smoke.EXIT_RUN_FAILED
    assert f"Status: {status}" in out and code in out
    assert FAKE_KEY not in out + err


def test_cli_invalid_custom_inputs_return_nonzero_without_request():
    rc, out, _, client, _ = cli(["q", "--custom", "100000", "200000", "125000", "34000"])
    assert rc == smoke.EXIT_RUN_FAILED and "Status: invalid_input" in out
    assert client.requests == []


@pytest.mark.parametrize("env", [{}, {"ANTHROPIC_API_KEY": FAKE_KEY}])
def test_cli_config_error_returns_2_without_client(env):
    called = []
    err = io.StringIO()
    rc = smoke.main(["q"], env=env, client_factory=lambda s: called.append(s), out=io.StringIO(), err=err)
    assert rc == smoke.EXIT_CONFIG_ERROR and called == []
    assert err.getvalue().startswith("Configuration error:")


def test_cli_client_factory_failure_hides_details():
    def boom(settings):
        raise RuntimeError(f"bad key {settings.api_key}")

    err = io.StringIO()
    rc = smoke.main(["q"], env=ENV, client_factory=boom, out=io.StringIO(), err=err)
    assert rc == smoke.EXIT_CONFIG_ERROR
    assert "RuntimeError" in err.getvalue() and FAKE_KEY not in err.getvalue()


def test_cli_missing_question_is_usage_error():
    with pytest.raises(SystemExit) as exc:
        smoke.main([], env=ENV, client_factory=lambda s: None, out=io.StringIO(), err=io.StringIO())
    assert exc.value.code == 2
