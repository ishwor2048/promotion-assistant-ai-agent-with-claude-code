"""Offline tests for app.py with Streamlit's AppTest and a fake Messages client.

No network and no paid calls: every model response comes from FakeClient.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.ipc
import pytest
from streamlit.testing.v1 import AppTest

import app
import tools
from test_agent import CALC, GET, SEARCH, FakeClient, final, resp, use

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
FAKE_KEY = "sk-ant-test-NOT-A-REAL-KEY-APP"
BRIEF = "## Decision\nHold full rollout pending finance review [policy:promotion-approval]."


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")


class Harness:
    """AppTest plus a fake client factory that counts builds and model requests."""

    def __init__(self, *responses, dotenv_path=None):
        self.client = FakeClient(*responses)
        self.builds = 0
        self.settings = []

        def factory(settings):
            self.builds += 1
            self.settings.append(settings)
            return self.client

        self.at = AppTest.from_file(APP_PATH, default_timeout=30)
        self.at.session_state["_client_factory"] = factory
        self.at.session_state["_dotenv_path"] = dotenv_path  # never the real .env in tests
        self.at.run()
        assert not self.at.exception

    @property
    def requests(self):
        return len(self.client.requests)

    def click(self, key):
        self.at.button(key=key).click().run()
        assert not self.at.exception, self.at.exception
        return self

    def metrics(self):
        """label -> (value, delta) as shown on each bordered metric card."""
        return {m.label: (m.value, m.delta) for m in self.at.metric}

    def text(self):
        parts = []
        for kind in ("title", "caption", "markdown", "info", "warning", "error", "success", "subheader"):
            parts += [str(e.value) for e in getattr(self.at, kind)]
        parts += [f"{m.label} {m.value}" for m in self.at.metric]
        return "\n".join(parts)

    def chart_rows(self):
        """Rows actually sent to the browser (Streamlit serializes chart data as Arrow)."""
        charts = self.at.get("vega_lite_chart")
        if not charts:
            return None
        proto = charts[0].proto
        candidates = [layer.get("data", {}).get("values") for layer in json.loads(proto.spec).get("layer", [])]
        blobs = [d.data.data for d in proto.datasets] + ([proto.data.data] if proto.data.data else [])
        candidates += [pyarrow.ipc.open_stream(b).read_all().to_pylist() for b in blobs]
        for rows in candidates:  # layered charts keep values inline per layer; others use Arrow
            if rows and "order" in rows[0]:
                return sorted(rows, key=lambda r: r["order"])
        raise AssertionError("waterfall dataset not found in chart")


def fixture_script(flags=None, brief=BRIEF):
    calc_input = {"mode": "fixture", "campaign_id": "weekend-promo", **(flags or {})}
    return [resp("tool_use", GET, SEARCH),
            resp("tool_use", use("t3", "calculate_promotion_scenario", calc_input)),
            final(brief)]


def custom_script(values):
    return [resp("tool_use", use("c1", "calculate_promotion_scenario", {"mode": "custom", **values})),
            final("## Decision\nUser-entered numbers [input:custom-simulation].")]


def set_custom(h, values):
    for key, value in values.items():
        h.at.number_input(key=f"custom_{key}").set_value(value)


CUSTOM_FLIP = {"baseline_net_revenue": 100000, "baseline_contribution_profit": 30000,
               "proposed_net_revenue": 125000, "proposed_contribution_profit": 34000}


# --------------------------------------------------------------------------- #
# Initial load and configuration
# --------------------------------------------------------------------------- #


def test_initial_load_makes_no_call_and_shows_pending_approval():
    h = Harness()
    assert h.builds == 0 and h.requests == 0
    text = h.text()
    assert "Promotion decision agent" in text
    assert "Full rollout: pending approval" in text and "Fictional data" in text and "Read-only" in text
    assert "Fictional campaign." in text and "synthetic demo data" in text
    assert "No analysis yet" in text
    assert [b.key for b in h.at.button] == [
        "ask_submit", "golden", "preset_shipping", "preset_acquisition", "preset_both", "custom_submit", "reset"
    ]
    assert h.at.metric == [] and h.chart_rows() is None
    assert [f.key for f in h.at.number_input] == [f"custom_{k}" for k, _, _ in app.CUSTOM_FIELDS]


def test_missing_config_is_surfaced_without_call_or_values(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    h = Harness()
    assert [e.value for e in h.at.error] == [
        "ANTHROPIC_API_KEY is not set. Set it in the environment before running an analysis."]
    h.click("golden")
    assert [e.value for e in h.at.error][-1] == "ANTHROPIC_API_KEY is not set."
    assert h.builds == 0 and h.requests == 0


def test_client_build_failure_hides_details():
    h = Harness()

    def boom(settings):
        raise RuntimeError(f"bad key {settings.api_key}")

    h.at.session_state["_client_factory"] = boom
    h.click("golden")
    assert "Could not create client (RuntimeError)." in h.text()
    assert FAKE_KEY not in h.text()


# --------------------------------------------------------------------------- #
# One call per deliberate submit; no duplicate on rerun
# --------------------------------------------------------------------------- #


def test_golden_one_run_per_click_and_no_duplicate_on_rerun():
    h = Harness(*fixture_script())
    h.click("golden")
    assert h.builds == 1 and h.requests == 3
    h.at.run()  # plain rerun
    h.at.text_area(key="question").input("typing does not submit").run()  # widget rerun
    h.at.number_input(key="custom_baseline_net_revenue").set_value(5).run()  # widget rerun
    assert h.builds == 1 and h.requests == 3


def test_question_form_submit_once():
    h = Harness(*fixture_script())
    h.at.text_area(key="question").input("Should we repeat weekend-promo?")
    h.click("ask_submit")
    assert h.builds == 1 and h.requests == 3
    assert h.client.requests[0]["messages"][0]["content"][1]["text"] == "Question: Should we repeat weekend-promo?"
    h.at.run()
    assert h.requests == 3


def test_empty_question_makes_no_call():
    h = Harness()
    h.click("ask_submit")
    assert "Enter a question before asking." in h.text()
    assert h.builds == 0 and h.requests == 0


def test_second_click_makes_second_run():
    h = Harness(*fixture_script(), *fixture_script())
    h.click("golden").click("golden")
    assert h.builds == 2 and h.requests == 6


# --------------------------------------------------------------------------- #
# Result rendering
# --------------------------------------------------------------------------- #


def test_golden_result_rendering():
    h = Harness(*fixture_script())
    h.click("golden")
    assert h.metrics() == {
        "Revenue change": ("+$20,000", "+20.0%"),
        "Contribution profit": ("$18,000", "baseline $30,000"),
        "Profit change": ("-$12,000", "-40.0%"),
    }
    text = h.text()
    assert "Hold full rollout pending finance review." in text
    assert "Observed" in text and "not causal evidence" in text
    assert "Full rollout: pending approval" in text
    assert BRIEF.splitlines()[1] in text
    assert [e.label for e in h.at.expander] == ["Evidence (verified tool output)", "Safe tool trace"]
    assert [r["amount"] for r in h.chart_rows()] == [30000, 20000, -18000, -8000, -6000, 18000]
    trace = h.at.dataframe[0].value
    assert list(trace["tool"]) == ["get_campaign_financials", "search_promotion_policy", "calculate_promotion_scenario"]
    assert set(trace.columns) == {"#", "tool", "outcome", "ms", "evidence"}
    assert FAKE_KEY not in text


def test_chart_uses_verified_tool_output_not_answer_text():
    h = Harness(*fixture_script(brief="Contribution was 99,999 and revenue doubled."))
    h.click("golden")
    rows = h.chart_rows()
    assert rows[0]["end"] == 30000 and rows[-1]["end"] == 18000
    assert "99999" not in json.dumps(rows)
    assert h.metrics()["Contribution profit"][0] == "$18,000"


@pytest.mark.parametrize(
    "key, total, decision",
    [
        ("shipping", "$26,000", "Hold full rollout pending finance review."),
        ("acquisition", "$24,000", "Hold full rollout pending finance review."),
        ("both", "$32,000", "Supports considering a controlled test. This is not an approval."),
    ],
)
def test_preset_scenarios_show_assumptions(key, total, decision):
    h = Harness(*fixture_script(app.PRESETS[key]["flags"]))
    h.click(f"preset_{key}")
    assert h.metrics()["Contribution profit"][0] == total
    text = h.text()
    assert decision in text
    assert "Preset scenario" in text and "Not a forecast." in text
    assert "Scenario assumptions" in text
    assert "Volume, mix, net revenue and product cost are held at observed values." in text
    assert "This is a conditional what-if, not a forecast." in text
    assert h.client.requests[0]["messages"][0]["content"][1]["text"] == f"Question: {app.PRESETS[key]['question']}"
    assert h.chart_rows()[-1]["end"] == int(total.strip("$").replace(",", ""))


def test_preset_mismatch_hides_figures():
    h = Harness(*fixture_script())  # model calculates observed, not the requested preset
    h.click("preset_shipping")
    assert "does not match the selected preset" in h.text()
    assert h.at.metric == [] and h.chart_rows() is None


def test_failed_run_is_surfaced():
    h = Harness(resp("max_tokens"))
    h.click("golden")
    assert "The run did not complete: incomplete (INCOMPLETE_RESPONSE)." in h.text()
    assert h.at.metric == [] and h.chart_rows() is None


# --------------------------------------------------------------------------- #
# Custom simulation
# --------------------------------------------------------------------------- #


def test_custom_decision_flip_without_fixture_lookup(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fixture lookup in custom mode")

    monkeypatch.setattr(tools, "open_finance_db", boom)
    h = Harness(*custom_script(CUSTOM_FLIP))
    set_custom(h, CUSTOM_FLIP)
    h.click("custom_submit")
    assert h.requests == 2
    assert h.metrics() == {
        "Revenue change": ("+$25,000", "+25.0%"),
        "Contribution profit": ("$34,000", "baseline $30,000"),
        "Profit change": ("+$4,000", "+13.3%"),
    }
    text = h.text()
    assert "Supports considering a controlled test. This is not an approval." in text
    assert "User-entered" in text and "Not checked against finance records." in text
    assert "Submitted amounts (frozen for this run)" in text
    assert [r["label"] for r in h.chart_rows()] == [
        "Baseline", "Net revenue", "Combined costs", "Proposed"
    ]


def test_custom_amounts_frozen_after_submit():
    h = Harness(*custom_script(CUSTOM_FLIP))
    set_custom(h, CUSTOM_FLIP)
    h.click("custom_submit")
    h.at.number_input(key="custom_proposed_contribution_profit").set_value(1).run()
    assert h.metrics()["Contribution profit"][0] == "$34,000" and h.requests == 2
    assert "proposed_contribution_profit = $34,000" in h.text()


@pytest.mark.parametrize(
    "values, metrics, chart_ends",
    [
        ({"baseline_net_revenue": 0, "baseline_contribution_profit": 0,
          "proposed_net_revenue": 10000, "proposed_contribution_profit": 1000},
         {"Revenue change": ("+$10,000", "% n/a"), "Contribution profit": ("$1,000", "baseline $0"),
          "Profit change": ("+$1,000", "% n/a")}, (0, 1000)),
        ({"baseline_net_revenue": 50000, "baseline_contribution_profit": -5000,
          "proposed_net_revenue": 60000, "proposed_contribution_profit": -2000},
         {"Revenue change": ("+$10,000", "+20.0%"), "Contribution profit": ("-$2,000", "baseline -$5,000"),
          "Profit change": ("+$3,000", "% n/a")}, (-5000, -2000)),
    ],
)
def test_zero_and_negative_baseline(values, metrics, chart_ends):
    h = Harness(*custom_script(values))
    set_custom(h, values)
    h.click("custom_submit")
    assert h.metrics() == metrics
    assert "% n/a: a percentage is shown only when the baseline is positive." in h.text()
    rows = h.chart_rows()
    assert (rows[0]["end"], rows[-1]["end"]) == chart_ends


@pytest.mark.parametrize(
    "override, message",
    [
        ({"proposed_contribution_profit": 125001}, "cannot exceed 'proposed_net_revenue'"),
        ({"baseline_contribution_profit": 100001}, "cannot exceed 'baseline_net_revenue'"),
        ({"baseline_net_revenue": -1, "baseline_contribution_profit": -5}, "'baseline_net_revenue' must be >= 0"),
    ],
)
def test_invalid_custom_inputs_make_no_call(override, message):
    h = Harness()
    set_custom(h, {**CUSTOM_FLIP, **override})
    h.click("custom_submit")
    assert "Invalid custom inputs:" in h.text() and message in h.text()
    assert h.builds == 0 and h.requests == 0


# --------------------------------------------------------------------------- #
# Session context and reset
# --------------------------------------------------------------------------- #


def test_follow_up_uses_context_and_reset_clears_it():
    h = Harness(*fixture_script(), final("Which campaign?"))
    h.click("golden")
    assert "Follow-up context: `weekend-promo`" in h.text()
    h.at.text_area(key="question").input("And what about free shipping?")
    h.click("ask_submit")
    follow_up = h.client.requests[3]["messages"][0]["content"][0]["text"]
    assert "Last completed campaign ID: weekend-promo" in follow_up
    requests_before = h.requests
    h.click("reset")
    assert "Follow-up context: none" in h.text()
    assert "No analysis yet" in h.text() and h.at.metric == []
    assert h.requests == requests_before  # reset makes no call


def test_custom_run_keeps_campaign_context():
    h = Harness(*fixture_script(), *custom_script(CUSTOM_FLIP))
    h.click("golden")
    set_custom(h, CUSTOM_FLIP)
    h.click("custom_submit")
    assert "Follow-up context: `weekend-promo`" in h.text()


def test_sessions_are_isolated():
    a = Harness(*fixture_script())
    b = Harness()
    a.click("golden")
    b.at.run()
    assert "Follow-up context: none" in b.text() and b.requests == 0


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def golden_calc():
    return tools.calculate_promotion_scenario({"mode": "fixture", "campaign_id": "weekend-promo"})


def test_waterfall_rows_exact_golden():
    rows = app.build_waterfall_rows(golden_calc())
    assert [(r["label"], r["start"], r["end"], r["amount"], r["kind"]) for r in rows] == [
        ("Baseline", 0, 30000, 30000, "total"),
        ("Net revenue", 30000, 50000, 20000, "increase"),
        ("Product cost", 50000, 32000, -18000, "decrease"),
        ("Fulfillment", 32000, 24000, -8000, "decrease"),
        ("Acquisition", 24000, 18000, -6000, "decrease"),
        ("Result", 0, 18000, 18000, "total"),
    ]


@pytest.mark.parametrize(
    "tamper",
    [
        lambda c: c["bridge"].update(reconciled=False),
        lambda c: c["bridge"].update(end=18001),
        lambda c: c["bridge"]["steps"][0].update(effect_on_profit=20001),
        lambda c: c["bridge"]["steps"][1].update(running_total=True),
        lambda c: c["bridge"].update(start=30000.0),
        lambda c: c.pop("bridge"),
    ],
)
def test_waterfall_refuses_unverified_values(tamper):
    calc = golden_calc()
    tamper(calc)
    assert app.build_waterfall_rows(calc) is None


def test_display_kind_and_formatting():
    assert app.display_kind(None) is None
    assert app.display_kind(golden_calc()) == app.KIND_OBSERVED
    preset = tools.calculate_promotion_scenario(
        {"mode": "fixture", "campaign_id": "weekend-promo", "remove_free_shipping": True})
    assert app.display_kind(preset) == app.KIND_PRESET
    custom = tools.calculate_promotion_scenario({"mode": "custom", **CUSTOM_FLIP})
    assert app.display_kind(custom) == app.KIND_USER
    assert app.format_usd(-5000) == "-$5,000" and app.format_change(-12000, -40.0) == "-$12,000 (-40.0%)"
    assert app.format_change(0, None) == "+$0 (% n/a)"


def test_validate_custom_returns_immutable_copy():
    frozen, error = app.validate_custom(dict(CUSTOM_FLIP))
    assert error is None and dict(frozen) == CUSTOM_FLIP
    with pytest.raises(TypeError):
        frozen["proposed_contribution_profit"] = 1
    assert app.validate_custom({**CUSTOM_FLIP, "proposed_net_revenue": 1.5})[0] is None


# --------------------------------------------------------------------------- #
# Local .env loading (temporary convenience for local runs)
# --------------------------------------------------------------------------- #

DOTENV_KEY = "sk-ant-test-FROM-DOTENV-FILE"


def write_env(tmp_path, text):
    p = tmp_path / ".env"
    p.write_text(text, encoding="utf-8")
    return p


def test_dotenv_path_is_git_ignored_project_file():
    assert app.DOTENV_PATH == Path(app.__file__).resolve().parent / ".env"
    import subprocess
    assert subprocess.run(["git", "check-ignore", "-q", str(app.DOTENV_PATH)],
                          cwd=app.DOTENV_PATH.parent).returncode == 0


def test_load_local_env_fills_only_missing_allowed_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("OTHER_SECRET", raising=False)
    p = write_env(tmp_path, f'# comment\nANTHROPIC_API_KEY="{DOTENV_KEY}"\n'
                            "ANTHROPIC_MODEL=from-dotenv\nOTHER_SECRET=nope\nnot a line\n")
    assert app.load_local_env(p) == ["ANTHROPIC_API_KEY"]  # model already set by the env fixture
    assert __import__("os").environ["ANTHROPIC_API_KEY"] == DOTENV_KEY
    assert __import__("os").environ["ANTHROPIC_MODEL"] == "claude-opus-5-5"  # real env wins
    assert "OTHER_SECRET" not in __import__("os").environ


def test_load_local_env_empty_value_and_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert app.load_local_env(write_env(tmp_path, "ANTHROPIC_API_KEY=\n")) == []
    assert app.load_local_env(tmp_path / "missing.env") == []
    assert app.load_local_env(None) == []


def test_app_uses_dotenv_key_without_showing_it(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    h = Harness(*fixture_script(), dotenv_path=write_env(tmp_path, f"ANTHROPIC_API_KEY={DOTENV_KEY}\n"))
    assert h.at.error == [] and h.builds == 0 and h.requests == 0  # loading the key makes no call
    h.click("golden")
    assert h.builds == 1 and h.settings[0].api_key == DOTENV_KEY
    assert DOTENV_KEY not in h.text()


def test_missing_key_without_dotenv_still_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    h = Harness(dotenv_path=tmp_path / "missing.env")
    assert [e.value for e in h.at.error] == [
        "ANTHROPIC_API_KEY is not set. Set it in the environment before running an analysis."]
