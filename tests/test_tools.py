"""Offline tests for tools.py (SCOPE.md §5–§9). No network, no model calls."""

from __future__ import annotations

import json
import sqlite3

import pytest

import tools
from tools import ErrorCode, dispatch_tool

BASELINE = {"revenue": 100000, "product_cost": 55000, "fulfillment": 10000, "acquisition": 5000}
OBSERVED = {"revenue": 120000, "product_cost": 73000, "fulfillment": 18000, "acquisition": 11000}


def ok(name, args):
    out = dispatch_tool(name, args)
    assert out["ok"] is True, out
    return out["result"]


def err(name, args):
    out = dispatch_tool(name, args)
    assert out["ok"] is False, out
    return out["error"]


def fixture(**switches):
    return ok("calculate_promotion_scenario", {"mode": "fixture", "campaign_id": "weekend-promo", **switches})


def custom(b_rev, b_profit, p_rev, p_profit, **extra):
    return dispatch_tool(
        "calculate_promotion_scenario",
        {
            "mode": "custom",
            "baseline_net_revenue": b_rev,
            "baseline_contribution_profit": b_profit,
            "proposed_net_revenue": p_rev,
            "proposed_contribution_profit": p_profit,
            **extra,
        },
    )


# --------------------------------------------------------------------------- #
# Fixtures, paths and stable IDs
# --------------------------------------------------------------------------- #


def test_data_paths_resolve_relative_to_source():
    assert tools.CAMPAIGNS_SQL == tools.BASE_DIR / "data" / "campaigns.sql"
    assert tools.CAMPAIGNS_SQL.is_file() and tools.POLICIES_JSON.is_file()


def test_seeded_rows_are_exact():
    conn = tools.open_finance_db()
    rows = conn.execute(
        "SELECT campaign_id, period, revenue, product_cost, fulfillment, acquisition, source_id "
        "FROM campaign_financials ORDER BY period"
    ).fetchall()
    conn.close()
    assert rows == [
        ("weekend-promo", "baseline", 100000, 55000, 10000, 5000, "finance:weekend-promo"),
        ("weekend-promo", "observed", 120000, 73000, 18000, 11000, "finance:weekend-promo"),
    ]


def test_db_is_in_memory_and_query_only_after_seed():
    conn = tools.open_finance_db()
    assert conn.execute("PRAGMA query_only").fetchone() == (1,)
    assert conn.execute("PRAGMA database_list").fetchone()[2] == ""  # in-memory has no file
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM campaign_financials")
    conn.close()


def test_policy_fixture_has_exact_id_and_rule():
    data = json.loads(tools.POLICIES_JSON.read_text(encoding="utf-8"))
    assert [p["source_id"] for p in data["policies"]] == ["policy:promotion-approval"]
    assert "below baseline contribution profit requires finance review" in data["policies"][0]["text"]


def test_get_campaign_financials_exact():
    r = ok("get_campaign_financials", {"campaign_id": "weekend-promo"})
    assert r["campaign_id"] == "weekend-promo"
    assert r["source_id"] == "finance:weekend-promo"
    assert r["baseline"] == {**BASELINE, "contribution_profit": 30000}
    assert r["observed"] == {**OBSERVED, "contribution_profit": 18000}


# --------------------------------------------------------------------------- #
# Golden result, bridge and scenarios
# --------------------------------------------------------------------------- #


def test_golden_result():
    r = fixture()
    assert r["sources"] == ["finance:weekend-promo", "policy:promotion-approval"]
    assert r["scenario"]["label"] == "observed"
    assert r["baseline"]["contribution_profit"] == 30000
    assert r["result"]["contribution_profit"] == 18000
    ch = r["changes_vs_baseline"]
    assert ch["net_revenue"]["change"] == 20000 and ch["net_revenue"]["change_pct"] == 20.0
    assert ch["contribution_profit"]["change"] == -12000
    assert ch["contribution_profit"]["change_pct"] == -40.0
    assert r["policy_outcome"]["status"] == tools.STATUS_FINANCE_REVIEW
    assert r["policy_outcome"]["recommendation"] == "Hold full rollout pending finance review."
    assert r["policy_outcome"]["source_id"] == "policy:promotion-approval"
    assert r["assumptions"] == []


def test_bridge_reconciles():
    b = fixture()["bridge"]
    assert [(s["item"], s["effect_on_profit"]) for s in b["steps"]] == [
        ("net_revenue_change", 20000),
        ("product_cost_change", -18000),
        ("fulfillment_cost_change", -8000),
        ("acquisition_cost_change", -6000),
    ]
    assert [s["running_total"] for s in b["steps"]] == [50000, 32000, 24000, 18000]
    assert b["start"] == 30000 and b["end"] == 18000 and b["reconciled"] is True
    assert b["start"] + sum(s["effect_on_profit"] for s in b["steps"]) == b["end"]


@pytest.mark.parametrize(
    "switches, expected, status",
    [
        ({}, 18000, tools.STATUS_FINANCE_REVIEW),
        ({"remove_free_shipping": True}, 26000, tools.STATUS_FINANCE_REVIEW),
        ({"reset_acquisition_to_baseline": True}, 24000, tools.STATUS_FINANCE_REVIEW),
        (
            {"remove_free_shipping": True, "reset_acquisition_to_baseline": True},
            32000,
            tools.STATUS_CONTROLLED_TEST,
        ),
    ],
)
def test_scenarios(switches, expected, status):
    r = fixture(**switches)
    assert r["result"]["contribution_profit"] == expected
    assert r["bridge"]["end"] == expected and r["bridge"]["reconciled"]
    assert r["policy_outcome"]["status"] == status
    # Volume, mix, net revenue and product cost held fixed.
    assert r["result"]["revenue"] == 120000 and r["result"]["product_cost"] == 73000
    assert r["observed"]["contribution_profit"] == 18000
    assert r["scenario"]["is_modeled"] is bool(switches)
    if switches:
        assert any("conditional" in a for a in r["assumptions"])


def test_remove_free_shipping_recovers_full_8000():
    r = fixture(remove_free_shipping=True)
    assert r["result"]["fulfillment"] == 10000
    assert "8000" in r["assumptions"][0]


def test_explicit_false_switches_equal_observed():
    assert fixture(remove_free_shipping=False, reset_acquisition_to_baseline=False) == fixture()


def test_zero_baseline_has_no_percentages():
    zero = {"revenue": 0, "product_cost": 0, "fulfillment": 0, "acquisition": 0}
    r = tools.compute_fixture_scenario(zero, OBSERVED)
    ch = r["changes_vs_baseline"]
    assert ch["net_revenue"]["change_pct"] is None
    assert ch["contribution_profit"]["change_pct"] is None
    assert "not positive" in ch["contribution_profit"]["change_pct_note"]
    assert ch["contribution_profit"]["change"] == 18000
    assert r["bridge"]["reconciled"] is True


def test_pct_change_requires_positive_denominator():
    assert tools.pct_change(0, 5) is None
    assert tools.pct_change(-100, 50) is None
    assert tools.pct_change(30000, 18000) == -40.0


# --------------------------------------------------------------------------- #
# Missing campaign and policy
# --------------------------------------------------------------------------- #


def test_missing_campaign_stable_error():
    e = err("get_campaign_financials", {"campaign_id": "spring-sale"})
    assert e == {
        "code": ErrorCode.CAMPAIGN_NOT_FOUND,
        "message": "No financial records for campaign 'spring-sale'.",
        "field": "campaign_id",
    }
    e2 = err("calculate_promotion_scenario", {"mode": "fixture", "campaign_id": "spring-sale"})
    assert e2 == e


@pytest.mark.parametrize("bad", ["Weekend-Promo", "weekend promo", "weekend--promo", "", "-x", "a" * 65, "x'; DROP TABLE x;--"])
def test_invalid_campaign_ids(bad):
    assert err("get_campaign_financials", {"campaign_id": bad})["code"] == ErrorCode.INVALID_CAMPAIGN_ID


def test_policy_search_match():
    r = ok("search_promotion_policy", {"query": "repeat campaign below baseline profit"})
    m = r["matches"][0]
    assert m["source_id"] == "policy:promotion-approval"
    assert m["excerpt"] == (
        "Repeating a campaign below baseline contribution profit requires finance review."
    )
    assert {"campaign", "baseline", "below", "profit"} <= set(m["matched_terms"])


def test_policy_search_is_deterministic():
    q = {"query": "controlled test"}
    assert dispatch_tool("search_promotion_policy", q) == dispatch_tool("search_promotion_policy", q)
    assert ok("search_promotion_policy", q)["matches"][0]["excerpt"].startswith("A result at or above")


@pytest.mark.parametrize("query", ["shipping carriers", "the of and"])
def test_policy_search_no_match(query):
    e = err("search_promotion_policy", {"query": query})
    assert e["code"] == ErrorCode.POLICY_NOT_FOUND


# --------------------------------------------------------------------------- #
# Dispatcher: malformed args, unknown tool
# --------------------------------------------------------------------------- #


def test_unknown_tool():
    assert err("run_sql", {"sql": "SELECT 1"})["code"] == ErrorCode.UNKNOWN_TOOL
    assert dispatch_tool(None, {})["error"]["code"] == ErrorCode.UNKNOWN_TOOL


@pytest.mark.parametrize(
    "name, args, code",
    [
        ("get_campaign_financials", None, ErrorCode.INVALID_ARGUMENTS),
        ("get_campaign_financials", ["weekend-promo"], ErrorCode.INVALID_ARGUMENTS),
        ("get_campaign_financials", {}, ErrorCode.MISSING_FIELD),
        ("get_campaign_financials", {"campaign_id": 7}, ErrorCode.INVALID_TYPE),
        ("get_campaign_financials", {"campaign_id": "weekend-promo", "x": 1}, ErrorCode.UNKNOWN_FIELD),
        ("search_promotion_policy", {"query": 5}, ErrorCode.INVALID_TYPE),
        ("search_promotion_policy", {"query": "   "}, ErrorCode.INVALID_VALUE),
        ("search_promotion_policy", {"query": "x" * 201}, ErrorCode.INVALID_VALUE),
        ("calculate_promotion_scenario", {}, ErrorCode.MISSING_FIELD),
        ("calculate_promotion_scenario", {"mode": 1}, ErrorCode.INVALID_TYPE),
        ("calculate_promotion_scenario", {"mode": "forecast"}, ErrorCode.INVALID_VALUE),
        ("calculate_promotion_scenario", {"mode": "fixture"}, ErrorCode.MISSING_FIELD),
        ("calculate_promotion_scenario", {"mode": "fixture", "campaign_id": "weekend-promo", "remove_free_shipping": "true"}, ErrorCode.INVALID_TYPE),
        ("calculate_promotion_scenario", {"mode": "fixture", "campaign_id": "weekend-promo", "remove_free_shipping": 1}, ErrorCode.INVALID_TYPE),
        ("calculate_promotion_scenario", {"mode": "fixture", "campaign_id": "weekend-promo", "discount_rate": 0.1}, ErrorCode.UNKNOWN_FIELD),
    ],
)
def test_malformed_args(name, args, code):
    assert err(name, args)["code"] == code


def test_dispatcher_never_raises_on_garbage():
    for args in (None, 1, "x", [], {"mode": None}):
        out = dispatch_tool("calculate_promotion_scenario", args)
        assert out["ok"] is False and "code" in out["error"]


# --------------------------------------------------------------------------- #
# Finance record validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "record, code",
    [
        ({**BASELINE, "revenue": True}, ErrorCode.INVALID_TYPE),
        ({**BASELINE, "revenue": 100000.0}, ErrorCode.INVALID_TYPE),
        ({**BASELINE, "fulfillment": "10000"}, ErrorCode.INVALID_TYPE),
        ({**BASELINE, "acquisition": -1}, ErrorCode.INVALID_VALUE),
        ({k: v for k, v in BASELINE.items() if k != "product_cost"}, ErrorCode.MISSING_FIELD),
        ({**BASELINE, "discount": 500}, ErrorCode.UNKNOWN_FIELD),
        ("not a record", ErrorCode.INVALID_TYPE),
    ],
)
def test_finance_record_validation(record, code):
    with pytest.raises(tools.ToolError) as exc:
        tools.validate_finance_record(record)
    assert exc.value.code == code


def test_fixture_switches_must_be_bool_in_pure_function():
    with pytest.raises(tools.ToolError) as exc:
        tools.compute_fixture_scenario(BASELINE, OBSERVED, remove_free_shipping=1)
    assert exc.value.code == ErrorCode.INVALID_TYPE


# --------------------------------------------------------------------------- #
# Custom mode
# --------------------------------------------------------------------------- #


def test_custom_scoped_example_flips_above_baseline():
    out = custom(100000, 30000, 125000, 34000)
    assert out["ok"], out
    r = out["result"]
    assert r["sources"] == ["input:custom-simulation", "policy:promotion-approval"]
    assert "campaign_id" not in r
    ch = r["changes_vs_baseline"]
    assert ch["net_revenue"]["change"] == 25000 and ch["net_revenue"]["change_pct"] == 25.0
    assert ch["contribution_profit"]["change"] == 4000
    assert ch["contribution_profit"]["change_pct"] == 13.3
    assert r["baseline"]["combined_costs"] == 70000 and r["proposed"]["combined_costs"] == 91000
    assert [(s["item"], s["effect_on_profit"]) for s in r["bridge"]["steps"]] == [
        ("net_revenue_change", 25000),
        ("combined_cost_change", -21000),
    ]
    assert r["bridge"]["reconciled"] and r["bridge"]["end"] == 34000
    assert r["policy_outcome"]["status"] == tools.STATUS_CONTROLLED_TEST


def test_custom_tie_permits_controlled_test():
    r = custom(100000, 30000, 110000, 30000)["result"]
    assert r["changes_vs_baseline"]["contribution_profit"]["change"] == 0
    assert r["policy_outcome"]["status"] == tools.STATUS_CONTROLLED_TEST


def test_custom_drop_below_requires_finance_review():
    r = custom(100000, 30000, 120000, 29999)["result"]
    assert r["changes_vs_baseline"]["contribution_profit"]["change"] == -1
    assert r["policy_outcome"]["status"] == tools.STATUS_FINANCE_REVIEW
    assert r["policy_outcome"]["recommendation"] == "Hold full rollout pending finance review."


def test_custom_negative_contribution_allowed():
    r = custom(50000, -5000, 60000, -2000)["result"]
    assert r["baseline"]["combined_costs"] == 55000 and r["proposed"]["combined_costs"] == 62000
    cp = r["changes_vs_baseline"]["contribution_profit"]
    assert cp["change"] == 3000 and cp["change_pct"] is None  # negative denominator
    assert r["changes_vs_baseline"]["net_revenue"]["change_pct"] == 20.0
    assert r["policy_outcome"]["status"] == tools.STATUS_CONTROLLED_TEST
    assert r["bridge"]["reconciled"]


def test_custom_zero_baseline():
    r = custom(0, 0, 10000, 1000)["result"]
    assert r["changes_vs_baseline"]["net_revenue"]["change_pct"] is None
    assert r["changes_vs_baseline"]["contribution_profit"]["change_pct"] is None


def test_custom_profit_equal_to_revenue_is_valid():
    assert custom(1000, 1000, 0, 0)["ok"]


@pytest.mark.parametrize(
    "values, code, field",
    [
        ((100000, 100001, 125000, 34000), ErrorCode.INVALID_VALUE, "baseline_contribution_profit"),
        ((100000, 30000, 125000, 125001), ErrorCode.INVALID_VALUE, "proposed_contribution_profit"),
        ((-1, -10, 125000, 34000), ErrorCode.INVALID_VALUE, "baseline_net_revenue"),
        ((100000, 30000, -5, -10), ErrorCode.INVALID_VALUE, "proposed_net_revenue"),
        ((100000.0, 30000, 125000, 34000), ErrorCode.INVALID_TYPE, "baseline_net_revenue"),
        ((100000, 30000.5, 125000, 34000), ErrorCode.INVALID_TYPE, "baseline_contribution_profit"),
        ((100000, 30000, "125000", 34000), ErrorCode.INVALID_TYPE, "proposed_net_revenue"),
        ((100000, 30000, 125000, True), ErrorCode.INVALID_TYPE, "proposed_contribution_profit"),
        ((100000, 30000, 125000, None), ErrorCode.INVALID_TYPE, "proposed_contribution_profit"),
    ],
)
def test_custom_invalid_entries(values, code, field):
    e = custom(*values)["error"]
    assert (e["code"], e["field"]) == (code, field)


@pytest.mark.parametrize("switch", tools.PRESET_SWITCHES)
@pytest.mark.parametrize("value", [True, False])
def test_custom_rejects_preset_switches(switch, value):
    e = custom(100000, 30000, 125000, 34000, **{switch: value})["error"]
    assert e["code"] == ErrorCode.PRESET_NOT_ALLOWED and e["field"] == switch


def test_custom_exact_fields():
    assert custom(100000, 30000, 125000, 34000, campaign_id="weekend-promo")["error"]["code"] == ErrorCode.UNKNOWN_FIELD
    args = {"mode": "custom", "baseline_net_revenue": 100000, "baseline_contribution_profit": 30000, "proposed_net_revenue": 125000}
    e = err("calculate_promotion_scenario", args)
    assert (e["code"], e["field"]) == (ErrorCode.MISSING_FIELD, "proposed_contribution_profit")


def test_custom_mode_does_not_touch_fixture(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fixture lookup in custom mode")

    monkeypatch.setattr(tools, "load_campaign_records", boom)
    monkeypatch.setattr(tools, "open_finance_db", boom)
    assert custom(100000, 30000, 125000, 34000)["ok"]


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


def test_tool_schemas_shape():
    names = [t["name"] for t in tools.TOOL_SCHEMAS]
    assert names == ["get_campaign_financials", "search_promotion_policy", "calculate_promotion_scenario"]
    assert set(names) == set(tools._HANDLERS)
    for t in tools.TOOL_SCHEMAS:
        s = t["input_schema"]
        assert s["type"] == "object" and s["additionalProperties"] is False
        assert set(s["required"]) <= set(s["properties"])
        assert t["description"]
    calc = tools.TOOL_SCHEMAS[2]["input_schema"]["properties"]
    assert calc["mode"]["enum"] == ["fixture", "custom"]
    for sw in tools.PRESET_SWITCHES:
        assert calc[sw]["type"] == "boolean"
    for f in tools.CUSTOM_FIELDS:
        assert calc[f]["type"] == "integer"
    json.dumps(tools.TOOL_SCHEMAS)  # serializable for the Messages API
