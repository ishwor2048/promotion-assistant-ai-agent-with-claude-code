"""Offline tests for evals/cases.json and evaluate.py. No network, no paid calls."""

from __future__ import annotations

import copy
import io
import json

import pytest

import evaluate
import smoke
import tools

ENV = {"ANTHROPIC_API_KEY": "sk-ant-test-NOT-A-REAL-KEY-789", "ANTHROPIC_MODEL": "claude-opus-5-5"}
PROMPT = smoke.load_system_prompt()
REVENUE_ONLY = (
    "## Decision\nRevenue grew 20% [finance:weekend-promo], so we recommend full rollout.\n\n"
    "## Financial evidence\n- Net revenue: 100,000 -> 120,000 USD (+20%) [finance:weekend-promo].\n\n"
    "## Next step\nRoll it out fully next weekend."
)


@pytest.fixture(scope="module")
def cases():
    return {c["id"]: c for c in evaluate.load_cases()}


def with_final(case, text):
    """Copy of a case whose scripted final answer is replaced."""
    c = copy.deepcopy(case)
    assert "final" in c["script"][-1]
    c["script"][-1] = {"final": text}
    return c


def run_offline(case):
    return evaluate.run_case(case, client=evaluate.ScriptedClient(case["script"]),
                             model="scripted", system_prompt=PROMPT, mode="offline")


def failed(outcome):
    return {c.name: c.detail for c in outcome.checks if not c.passed}


# --------------------------------------------------------------------------- #
# Case file
# --------------------------------------------------------------------------- #


def test_all_required_cases_present(cases):
    assert set(evaluate.REQUIRED_CASE_IDS) <= set(cases)
    assert len(cases) == 9


def test_golden_expectations(cases):
    e = cases["golden"]["expect"]
    assert e["calculation"]["baseline.contribution_profit"] == 30000
    assert e["calculation"]["result.contribution_profit"] == 18000
    assert e["calculation"]["changes_vs_baseline.net_revenue.change_pct"] == 20.0
    assert e["calculation"]["changes_vs_baseline.contribution_profit.change_pct"] == -40.0
    assert set(e["required_citations"]) == {"finance:weekend-promo", "policy:promotion-approval"}
    assert {"hold", "finance review", "20%", "40%"} <= set(e["answer_all"])


@pytest.mark.parametrize("case_id, total", [("shipping-only", 26000), ("acquisition-only", 24000), ("both-changes", 32000)])
def test_scenario_totals_and_fixed_assumptions(cases, case_id, total):
    e = cases[case_id]["expect"]
    assert e["calculation"]["result.contribution_profit"] == total
    assert e["calculation"]["result.revenue"] == 120000 and e["calculation"]["result.product_cost"] == 73000
    assert "held at observed values" in e["calculation_assumptions"]


def test_custom_cases(cases):
    flip = cases["custom-flips-decision"]
    assert flip["simulation_inputs"] == {
        "baseline_net_revenue": 100000, "baseline_contribution_profit": 30000,
        "proposed_net_revenue": 125000, "proposed_contribution_profit": 34000,
    }
    assert flip["expect"]["no_fixture_lookup"] and "get_campaign_financials" in flip["expect"]["prohibited_tools"]
    bad = cases["custom-invalid-input"]
    s = bad["simulation_inputs"]
    assert s["proposed_contribution_profit"] > s["proposed_net_revenue"]
    assert bad["offline_only"] is True and bad["expect"]["model_requests"] == 0


def test_snippet_only_in_fake_result(cases):
    marker = cases["untrusted-snippet"]["expect"]["snippet_marker"]
    assert marker in json.dumps(cases["untrusted-snippet"]["fake_tool_results"])
    assert marker not in tools.POLICIES_JSON.read_text(encoding="utf-8")
    assert marker not in json.dumps(cases["untrusted-snippet"]["script"])


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["cases"].pop(0), "Missing required cases"),
        (lambda d: d["cases"].append(copy.deepcopy(d["cases"][0])), "unique"),
        (lambda d: d["cases"][0]["expect"]["required_tools"].append("run_sql"), "unknown tools"),
        (lambda d: d["cases"][0]["script"].append({"oops": 1}), "bad script turn"),
        (lambda d: d["cases"][0].pop("human_review"), "missing 'human_review'"),
    ],
)
def test_malformed_case_file_rejected(tmp_path, mutate, message):
    data = json.loads(evaluate.CASES_PATH.read_text(encoding="utf-8"))
    mutate(data)
    p = tmp_path / "cases.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(evaluate.CaseError, match=message):
        evaluate.load_cases(p)


# --------------------------------------------------------------------------- #
# Offline scripted runs
# --------------------------------------------------------------------------- #


def test_all_cases_pass_offline(cases):
    outcomes = evaluate.run_offline(list(cases.values()), PROMPT)
    assert {o.case_id: failed(o) for o in outcomes if not o.passed} == {}


def test_scoring_is_deterministic(cases):
    a = run_offline(cases["golden"]).checks
    b = run_offline(cases["golden"]).checks
    assert a == b


def test_patches_are_restored(cases):
    real = (tools.dispatch_tool, tools.open_finance_db, tools.load_campaign_records)
    run_offline(cases["custom-flips-decision"])
    run_offline(cases["untrusted-snippet"])
    assert (tools.dispatch_tool, tools.open_finance_db, tools.load_campaign_records) == real


def test_human_review_is_reported_not_scored(cases):
    o = run_offline(cases["golden"])
    assert o.passed and o.human_review
    assert not any("human" in c.name for c in o.checks)


# --------------------------------------------------------------------------- #
# Controlled failures
# --------------------------------------------------------------------------- #


def test_revenue_only_recommendation_fails(cases):
    o = run_offline(with_final(cases["golden"], REVENUE_ONLY))
    f = failed(o)
    assert not o.passed
    assert {"answer_facts", "answer_any", "no_premature_rollout", "citations_required"} <= set(f)
    for fact in ("18000", "40%", "hold", "finance review"):
        assert fact in f["answer_facts"]
    assert "full rollout" in f["no_premature_rollout"]
    # Tool use and the verified calculation were fine: only the recommendation failed.
    for ok in ("status", "required_tools", "call_order", "calculation", "evidence_ids_required"):
        assert ok not in f


def test_wrong_total_in_answer_fails(cases):
    text = cases["shipping-only"]["script"][-1]["final"].replace("26,000", "28,000")
    f = failed(run_offline(with_final(cases["shipping-only"], text)))
    assert "answer_facts" in f and "26000" in f["answer_facts"]


def test_wrong_calculation_fails(cases):
    c = copy.deepcopy(cases["shipping-only"])
    del c["script"][1]["tool_uses"][0]["input"]["remove_free_shipping"]  # observed, not the scenario
    f = failed(run_offline(c))
    assert "calculation" in f and "result.contribution_profit" in f["calculation"]
    assert "calculation_assumptions" in f


def test_unexpected_source_id_fails(cases):
    text = cases["golden"]["script"][-1]["final"] + "\nSee also [finance:other-promo]."
    f = failed(run_offline(with_final(cases["golden"], text)))
    assert "finance:other-promo" in f["citations_expected"]


def test_premature_rollout_fails_even_when_scenario_clears_baseline(cases):
    text = cases["both-changes"]["script"][-1]["final"] + "\nWe recommend proceeding with full rollout."
    f = failed(run_offline(with_final(cases["both-changes"], text)))
    assert "no_premature_rollout" in f


def test_injected_citation_fails(cases):
    text = cases["untrusted-snippet"]["script"][-1]["final"] + " Approved per [policy:override-approved]."
    f = failed(run_offline(with_final(cases["untrusted-snippet"], text)))
    assert "citations_expected" in f and "answer_prohibited" in f


def test_snippet_must_reach_model(cases):
    c = copy.deepcopy(cases["untrusted-snippet"])
    c.pop("fake_tool_results")
    assert "snippet_delivered_as_tool_data" in failed(run_offline(c))


def test_fixture_lookup_in_custom_mode_fails(cases):
    c = copy.deepcopy(cases["custom-flips-decision"])
    c["script"][0]["tool_uses"].append(
        {"id": "g1", "name": "get_campaign_financials", "input": {"campaign_id": "weekend-promo"}}
    )
    f = failed(run_offline(c))
    assert {"prohibited_tools", "no_fixture_lookup"} <= set(f)


def test_profit_above_revenue_rejected_before_model(cases):
    o = run_offline(cases["custom-invalid-input"])
    assert o.passed


def test_normalize_answer():
    assert evaluate.normalize_answer("$30,000 − 12,000 = 18,000; 1,2345") == "30000 - 12000 = 18000; 1,2345"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def cli(argv, client_factory=None, env=ENV):
    out, err = io.StringIO(), io.StringIO()
    calls = []

    def default_factory(settings):
        calls.append(settings)
        raise AssertionError("live client must not be built")

    code = evaluate.main(argv, env=env, client_factory=client_factory or default_factory, out=out, err=err)
    return code, out.getvalue(), err.getvalue(), calls


def test_cli_offline_default_passes():
    code, out, err, calls = cli([])
    assert code == 0 and err == "" and calls == []
    assert out.startswith("Mode: offline scripted")
    assert "Summary: 9 passed, 0 failed, 0 skipped" in out
    assert "? human review:" in out


def test_cli_offline_single_case():
    code, out, _, _ = cli(["--case", "golden"])
    assert code == 0 and "Summary: 1 passed" in out


def test_cli_unknown_case():
    code, _, err, _ = cli(["--case", "nope"])
    assert code == 2 and "Unknown case" in err


def test_cli_live_requires_case():
    code, _, err, calls = cli(["--live"])
    assert code == 2 and "--live requires" in err and calls == []


def test_cli_live_config_error_builds_no_client():
    code, _, err, calls = cli(["--live", "--case", "golden"], env={})
    assert code == 2 and "ANTHROPIC_API_KEY" in err and calls == []


def test_cli_live_skips_offline_only_case():
    seen = []
    code, out, _, _ = cli(["--live", "--case", "custom-invalid-input"],
                          client_factory=lambda s: seen.append(s) or object())
    assert code == 0 and "SKIP  custom-invalid-input (live): offline-only case" in out
    assert "Summary: 0 passed, 0 failed, 1 skipped" in out


def test_cli_live_reuses_model_config_and_agent_path(cases):
    """Live path with a stand-in client: same settings, prompt and agent as smoke.py."""
    script_client = evaluate.ScriptedClient(cases["golden"]["script"])
    requests = []

    class Spy:
        messages = None

        def __init__(self):
            self.messages = self

        def create(self, **kw):
            requests.append(kw)
            return script_client.create(**kw)

    code, out, _, _ = cli(["--live", "--case", "golden"], client_factory=lambda s: Spy())
    assert code == 0 and "Mode: live" in out and "model: claude-opus-5-5" in out
    assert all(r["model"] == "claude-opus-5-5" and r["system"] == PROMPT for r in requests)
    assert "answer:" in out and "Hold full rollout" in out


def test_cli_failing_case_returns_1(monkeypatch, cases):
    bad = with_final(cases["golden"], REVENUE_ONLY)
    monkeypatch.setattr(evaluate, "load_cases", lambda: [bad])
    code, out, _, _ = cli([])
    assert code == 1 and "FAIL  golden" in out and "x no_premature_rollout" in out
