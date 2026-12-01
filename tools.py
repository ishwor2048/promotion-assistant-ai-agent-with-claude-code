"""Read-only, deterministic tools for the Promotion Decision Agent.

Contract: SCOPE.md §5–§9. Every amount is a whole-USD integer. ``revenue`` is
net revenue and is already net of discounts; nothing here subtracts discounts.

Public surface
--------------
- ``TOOL_SCHEMAS``: tool definitions for the Anthropic Messages API ``tools=``.
- ``dispatch_tool(name, args)``: validated dispatcher returning
  ``{"ok": True, "tool", "result"}`` or ``{"ok": False, "tool", "error": {code, message, field}}``.
- ``get_campaign_financials``, ``search_promotion_policy``,
  ``calculate_promotion_scenario``: the three tools.
- ``compute_fixture_scenario``, ``compute_custom_scenario``: pure arithmetic.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Paths and stable identifiers
# --------------------------------------------------------------------------- #

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CAMPAIGNS_SQL = DATA_DIR / "campaigns.sql"
POLICIES_JSON = DATA_DIR / "policies.json"

POLICY_SOURCE_ID = "policy:promotion-approval"
CUSTOM_SOURCE_ID = "input:custom-simulation"
CURRENCY = "USD"

FINANCE_FIELDS = ("revenue", "product_cost", "fulfillment", "acquisition")
PRESET_SWITCHES = ("remove_free_shipping", "reset_acquisition_to_baseline")
CUSTOM_FIELDS = (
    "baseline_net_revenue",
    "baseline_contribution_profit",
    "proposed_net_revenue",
    "proposed_contribution_profit",
)

CAMPAIGN_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MAX_CAMPAIGN_ID_LEN = 64
MAX_QUERY_LEN = 200

STATUS_FINANCE_REVIEW = "finance_review_required"
STATUS_CONTROLLED_TEST = "controlled_test_may_be_considered"


class ErrorCode:
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    INVALID_ARGUMENTS = "INVALID_ARGUMENTS"
    MISSING_FIELD = "MISSING_FIELD"
    UNKNOWN_FIELD = "UNKNOWN_FIELD"
    INVALID_TYPE = "INVALID_TYPE"
    INVALID_VALUE = "INVALID_VALUE"
    INVALID_CAMPAIGN_ID = "INVALID_CAMPAIGN_ID"
    CAMPAIGN_NOT_FOUND = "CAMPAIGN_NOT_FOUND"
    POLICY_NOT_FOUND = "POLICY_NOT_FOUND"
    PRESET_NOT_ALLOWED = "PRESET_NOT_ALLOWED"
    DATA_INTEGRITY = "DATA_INTEGRITY"


class ToolError(Exception):
    """A structured, model-safe tool failure."""

    def __init__(self, code: str, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "field": self.field}


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def _is_int(value: Any) -> bool:
    """True for real integers only; bool is a subclass of int and is rejected."""
    return isinstance(value, int) and not isinstance(value, bool)


def _require_exact_fields(
    args: dict[str, Any], required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> None:
    unknown = sorted(set(args) - set(required) - set(optional))
    if unknown:
        raise ToolError(
            ErrorCode.UNKNOWN_FIELD, f"Unknown field(s): {', '.join(unknown)}.", unknown[0]
        )
    for name in required:
        if name not in args:
            raise ToolError(ErrorCode.MISSING_FIELD, f"Missing required field '{name}'.", name)


def _require_int(value: Any, field: str) -> int:
    if not _is_int(value):
        raise ToolError(
            ErrorCode.INVALID_TYPE, f"'{field}' must be a whole-USD integer.", field
        )
    return value


def _require_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ToolError(ErrorCode.INVALID_TYPE, f"'{field}' must be a boolean.", field)
    return value


def validate_finance_record(record: Any, label: str = "record") -> dict[str, int]:
    """Exact fields revenue, product_cost, fulfillment, acquisition; nonnegative ints."""
    if not isinstance(record, dict):
        raise ToolError(ErrorCode.INVALID_TYPE, f"{label} must be an object.", label)
    _require_exact_fields(record, FINANCE_FIELDS)
    clean: dict[str, int] = {}
    for name in FINANCE_FIELDS:
        value = _require_int(record[name], name)
        if value < 0:
            raise ToolError(ErrorCode.INVALID_VALUE, f"'{name}' must be >= 0.", name)
        clean[name] = value
    return clean


def _validate_campaign_id(value: Any) -> str:
    if not isinstance(value, str):
        raise ToolError(ErrorCode.INVALID_TYPE, "'campaign_id' must be a string.", "campaign_id")
    if len(value) > MAX_CAMPAIGN_ID_LEN or not CAMPAIGN_ID_PATTERN.fullmatch(value):
        raise ToolError(
            ErrorCode.INVALID_CAMPAIGN_ID,
            "'campaign_id' must be lowercase letters/digits separated by single hyphens "
            f"(max {MAX_CAMPAIGN_ID_LEN} chars).",
            "campaign_id",
        )
    return value


# --------------------------------------------------------------------------- #
# Arithmetic
# --------------------------------------------------------------------------- #


def contribution_profit(record: dict[str, int]) -> int:
    """Net revenue less product, fulfillment and acquisition cost."""
    return (
        record["revenue"] - record["product_cost"] - record["fulfillment"] - record["acquisition"]
    )


def pct_change(old: int, new: int) -> float | None:
    """Percent change rounded to 0.1; None unless the denominator is positive."""
    if old <= 0:
        return None
    return round((new - old) * 100 / old, 1)


def _change(old: int, new: int) -> dict[str, Any]:
    pct = pct_change(old, new)
    out: dict[str, Any] = {"baseline": old, "result": new, "change": new - old, "change_pct": pct}
    if pct is None:
        out["change_pct_note"] = "not shown: baseline is not positive"
    return out


def _bridge(start: int, steps: list[tuple[str, int]], end: int) -> dict[str, Any]:
    running = start
    rows = []
    for item, effect in steps:
        running += effect
        rows.append({"item": item, "effect_on_profit": effect, "running_total": running})
    if running != end:  # cannot happen with consistent inputs; guards future edits
        raise ToolError(ErrorCode.DATA_INTEGRITY, "Profit bridge does not reconcile.")
    return {"start": start, "steps": rows, "end": end, "reconciled": True}


def _policy_outcome(baseline_profit: int, result_profit: int) -> dict[str, Any]:
    if result_profit < baseline_profit:
        status = STATUS_FINANCE_REVIEW
        recommendation = "Hold full rollout pending finance review."
    else:
        status = STATUS_CONTROLLED_TEST
        recommendation = "Supports considering a controlled test. This is not an approval."
    return {
        "status": status,
        "recommendation": recommendation,
        "basis": (
            f"Result contribution profit {result_profit} vs baseline {baseline_profit} {CURRENCY}."
        ),
        "source_id": POLICY_SOURCE_ID,
    }


def _with_profit(record: dict[str, int]) -> dict[str, int]:
    return {**record, "contribution_profit": contribution_profit(record)}


def compute_fixture_scenario(
    baseline: dict[str, Any],
    observed: dict[str, Any],
    *,
    remove_free_shipping: bool = False,
    reset_acquisition_to_baseline: bool = False,
) -> dict[str, Any]:
    """Pure fixture-mode arithmetic over itemized records and preset switches."""
    base = validate_finance_record(baseline, "baseline")
    obs = validate_finance_record(observed, "observed")
    _require_bool(remove_free_shipping, "remove_free_shipping")
    _require_bool(reset_acquisition_to_baseline, "reset_acquisition_to_baseline")

    result = dict(obs)
    assumptions: list[str] = []
    if remove_free_shipping:
        result["fulfillment"] = base["fulfillment"]
        assumptions.append(
            "Removing free shipping is modeled as recovering the full fulfillment increase of "
            f"{obs['fulfillment'] - base['fulfillment']} {CURRENCY} "
            f"(fulfillment set to baseline {base['fulfillment']})."
        )
    if reset_acquisition_to_baseline:
        result["acquisition"] = base["acquisition"]
        assumptions.append(
            f"Acquisition cost is reset to baseline {base['acquisition']} {CURRENCY}."
        )
    is_modeled = remove_free_shipping or reset_acquisition_to_baseline
    if is_modeled:
        assumptions.append(
            "Volume, mix, net revenue and product cost are held at observed values."
        )
        assumptions.append("This is a conditional what-if, not a forecast.")

    base_profit = contribution_profit(base)
    result_profit = contribution_profit(result)
    bridge = _bridge(
        base_profit,
        [
            ("net_revenue_change", result["revenue"] - base["revenue"]),
            ("product_cost_change", -(result["product_cost"] - base["product_cost"])),
            ("fulfillment_cost_change", -(result["fulfillment"] - base["fulfillment"])),
            ("acquisition_cost_change", -(result["acquisition"] - base["acquisition"])),
        ],
        result_profit,
    )
    return {
        "mode": "fixture",
        "currency": CURRENCY,
        "scenario": {
            "label": "modeled" if is_modeled else "observed",
            "is_modeled": is_modeled,
            "remove_free_shipping": remove_free_shipping,
            "reset_acquisition_to_baseline": reset_acquisition_to_baseline,
        },
        "baseline": _with_profit(base),
        "observed": _with_profit(obs),
        "result": _with_profit(result),
        "changes_vs_baseline": {
            "net_revenue": _change(base["revenue"], result["revenue"]),
            "contribution_profit": _change(base_profit, result_profit),
        },
        "bridge": bridge,
        "assumptions": assumptions,
        "policy_outcome": _policy_outcome(base_profit, result_profit),
    }


def compute_custom_scenario(
    baseline_net_revenue: Any,
    baseline_contribution_profit: Any,
    proposed_net_revenue: Any,
    proposed_contribution_profit: Any,
) -> dict[str, Any]:
    """Pure custom-mode arithmetic over explicit net revenue and contribution values."""
    values = {
        "baseline_net_revenue": baseline_net_revenue,
        "baseline_contribution_profit": baseline_contribution_profit,
        "proposed_net_revenue": proposed_net_revenue,
        "proposed_contribution_profit": proposed_contribution_profit,
    }
    for name, value in values.items():
        _require_int(value, name)
    for side in ("baseline", "proposed"):
        revenue = values[f"{side}_net_revenue"]
        profit = values[f"{side}_contribution_profit"]
        if revenue < 0:
            raise ToolError(
                ErrorCode.INVALID_VALUE, f"'{side}_net_revenue' must be >= 0.", f"{side}_net_revenue"
            )
        if profit > revenue:
            raise ToolError(
                ErrorCode.INVALID_VALUE,
                f"'{side}_contribution_profit' cannot exceed '{side}_net_revenue'.",
                f"{side}_contribution_profit",
            )

    b_rev, b_profit = baseline_net_revenue, baseline_contribution_profit
    p_rev, p_profit = proposed_net_revenue, proposed_contribution_profit
    b_costs, p_costs = b_rev - b_profit, p_rev - p_profit
    bridge = _bridge(
        b_profit,
        [
            ("net_revenue_change", p_rev - b_rev),
            ("combined_cost_change", -(p_costs - b_costs)),
        ],
        p_profit,
    )
    return {
        "mode": "custom",
        "currency": CURRENCY,
        "sources": [CUSTOM_SOURCE_ID, POLICY_SOURCE_ID],
        "baseline": {
            "net_revenue": b_rev,
            "contribution_profit": b_profit,
            "combined_costs": b_costs,
        },
        "proposed": {
            "net_revenue": p_rev,
            "contribution_profit": p_profit,
            "combined_costs": p_costs,
        },
        "changes_vs_baseline": {
            "net_revenue": _change(b_rev, p_rev),
            "contribution_profit": _change(b_profit, p_profit),
            "combined_costs": _change(b_costs, p_costs),
        },
        "bridge": bridge,
        "assumptions": [
            "Values are user-supplied; no fixture lookup was made.",
            "Combined costs are derived as net revenue minus contribution profit; "
            "no cost itemization is implied.",
        ],
        "policy_outcome": _policy_outcome(b_profit, p_profit),
    }


# --------------------------------------------------------------------------- #
# Data access (read-only)
# --------------------------------------------------------------------------- #

_FINANCE_QUERY = (
    "SELECT period, revenue, product_cost, fulfillment, acquisition, source_id "
    "FROM campaign_financials WHERE campaign_id = ? ORDER BY period"
)


def open_finance_db() -> sqlite3.Connection:
    """Seed an in-memory database from campaigns.sql, then lock it to query-only."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(CAMPAIGNS_SQL.read_text(encoding="utf-8"))
    conn.execute("PRAGMA query_only = ON")
    return conn


def load_campaign_records(campaign_id: str) -> tuple[dict[str, int], dict[str, int], str]:
    campaign_id = _validate_campaign_id(campaign_id)
    conn = open_finance_db()
    try:
        rows = conn.execute(_FINANCE_QUERY, (campaign_id,)).fetchall()
    finally:
        conn.close()
    if not rows:
        raise ToolError(
            ErrorCode.CAMPAIGN_NOT_FOUND,
            f"No financial records for campaign '{campaign_id}'.",
            "campaign_id",
        )
    by_period = {row[0]: row for row in rows}
    sources = {row[5] for row in rows}
    if set(by_period) != {"baseline", "observed"} or len(rows) != 2 or len(sources) != 1:
        raise ToolError(
            ErrorCode.DATA_INTEGRITY, f"Incomplete records for campaign '{campaign_id}'."
        )
    try:
        records = {
            period: validate_finance_record(dict(zip(FINANCE_FIELDS, row[1:5])), period)
            for period, row in by_period.items()
        }
    except ToolError as exc:
        raise ToolError(ErrorCode.DATA_INTEGRITY, f"Stored record invalid: {exc.message}") from exc
    return records["baseline"], records["observed"], sources.pop()


def _load_policies() -> list[dict[str, str]]:
    data = json.loads(POLICIES_JSON.read_text(encoding="utf-8"))
    policies = data.get("policies") if isinstance(data, dict) else None
    if not isinstance(policies, list):
        raise ToolError(ErrorCode.DATA_INTEGRITY, "policies.json is malformed.")
    for p in policies:
        if not (isinstance(p, dict) and all(isinstance(p.get(k), str) for k in ("source_id", "title", "text"))):
            raise ToolError(ErrorCode.DATA_INTEGRITY, "policies.json entry is malformed.")
    return policies


# --------------------------------------------------------------------------- #
# Policy search
# --------------------------------------------------------------------------- #

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for how if in is it of on or our should "
    "that the this to was we what when which will with".split()
)


def _tokens(text: str) -> set[str]:
    out = set()
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]  # light plural folding: campaigns -> campaign
        if tok not in _STOPWORDS:
            out.add(tok)
    return out


def _best_excerpt(text: str, terms: set[str]) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.;])\s+", text) if s.strip()]
    best = max(sentences, key=lambda s: len(_tokens(s) & terms))  # max keeps first on ties
    return best


# --------------------------------------------------------------------------- #
# The three tools
# --------------------------------------------------------------------------- #


def get_campaign_financials(campaign_id: Any) -> dict[str, Any]:
    baseline, observed, source_id = load_campaign_records(campaign_id)
    return {
        "campaign_id": campaign_id,
        "source_id": source_id,
        "currency": CURRENCY,
        "revenue_basis": "net revenue, already net of discounts",
        "baseline": _with_profit(baseline),
        "observed": _with_profit(observed),
    }


def search_promotion_policy(query: Any) -> dict[str, Any]:
    if not isinstance(query, str):
        raise ToolError(ErrorCode.INVALID_TYPE, "'query' must be a string.", "query")
    stripped = query.strip()
    if not stripped or len(stripped) > MAX_QUERY_LEN:
        raise ToolError(
            ErrorCode.INVALID_VALUE, f"'query' must be 1-{MAX_QUERY_LEN} characters.", "query"
        )
    terms = _tokens(stripped)
    matches = []
    for policy in _load_policies():
        hit = terms & _tokens(f"{policy['title']} {policy['text']}")
        if hit:
            matches.append(
                {
                    "source_id": policy["source_id"],
                    "title": policy["title"],
                    "excerpt": _best_excerpt(policy["text"], hit),
                    "matched_terms": sorted(hit),
                    "score": len(hit),
                }
            )
    if not matches:
        raise ToolError(
            ErrorCode.POLICY_NOT_FOUND, f"No policy matched the query '{stripped}'.", "query"
        )
    matches.sort(key=lambda m: (-m["score"], m["source_id"]))
    return {"query": stripped, "matches": matches}


def calculate_promotion_scenario(args: dict[str, Any]) -> dict[str, Any]:
    if "mode" not in args:
        raise ToolError(ErrorCode.MISSING_FIELD, "Missing required field 'mode'.", "mode")
    mode = args["mode"]
    if not isinstance(mode, str):
        raise ToolError(ErrorCode.INVALID_TYPE, "'mode' must be a string.", "mode")

    if mode == "fixture":
        _require_exact_fields(args, ("mode", "campaign_id"), PRESET_SWITCHES)
        switches = {name: _require_bool(args.get(name, False), name) for name in PRESET_SWITCHES}
        baseline, observed, source_id = load_campaign_records(args["campaign_id"])
        result = compute_fixture_scenario(baseline, observed, **switches)
        return {"campaign_id": args["campaign_id"], "sources": [source_id, POLICY_SOURCE_ID], **result}

    if mode == "custom":
        presets = [name for name in PRESET_SWITCHES if name in args]
        if presets:
            raise ToolError(
                ErrorCode.PRESET_NOT_ALLOWED,
                f"Preset switch '{presets[0]}' is not allowed in custom mode.",
                presets[0],
            )
        _require_exact_fields(args, ("mode", *CUSTOM_FIELDS))
        return compute_custom_scenario(**{name: args[name] for name in CUSTOM_FIELDS})

    raise ToolError(ErrorCode.INVALID_VALUE, "'mode' must be 'fixture' or 'custom'.", "mode")


# --------------------------------------------------------------------------- #
# Anthropic tool schemas and dispatcher
# --------------------------------------------------------------------------- #

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_campaign_financials",
        "description": (
            "Read the itemized baseline and observed finance records for one campaign, in whole "
            "USD, with contribution profit and the source ID. Revenue is net of discounts. "
            "Read-only."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "campaign_id": {
                    "type": "string",
                    "description": "Campaign ID, lowercase with hyphens, e.g. 'weekend-promo'.",
                }
            },
            "required": ["campaign_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_promotion_policy",
        "description": (
            "Keyword search over the stored promotion approval policy. Returns matching policy "
            "source IDs with an excerpt, or a POLICY_NOT_FOUND error when nothing matches."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords, e.g. 'repeat campaign below baseline profit'.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "calculate_promotion_scenario",
        "description": (
            "Deterministic contribution-profit calculator. mode='fixture': pass campaign_id and "
            "optional boolean switches remove_free_shipping and reset_acquisition_to_baseline; "
            "returns baseline, observed or modeled contribution, changes, a reconciled profit "
            "bridge, assumptions and the policy outcome. mode='custom': pass exactly the four "
            "whole-USD fields baseline_net_revenue, baseline_contribution_profit, "
            "proposed_net_revenue, proposed_contribution_profit (no campaign_id, no switches); "
            "returns changes, a net revenue / combined cost bridge and the policy outcome."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["fixture", "custom"]},
                "campaign_id": {"type": "string", "description": "Fixture mode only."},
                "remove_free_shipping": {
                    "type": "boolean",
                    "description": "Fixture mode only. Models recovery of the full fulfillment increase.",
                },
                "reset_acquisition_to_baseline": {
                    "type": "boolean",
                    "description": "Fixture mode only. Sets acquisition cost to baseline.",
                },
                "baseline_net_revenue": {"type": "integer", "minimum": 0, "description": "Custom mode only."},
                "baseline_contribution_profit": {"type": "integer", "description": "Custom mode only. May be negative; <= baseline_net_revenue."},
                "proposed_net_revenue": {"type": "integer", "minimum": 0, "description": "Custom mode only."},
                "proposed_contribution_profit": {"type": "integer", "description": "Custom mode only. May be negative; <= proposed_net_revenue."},
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
    },
]


def _handle_get_campaign_financials(args: dict[str, Any]) -> dict[str, Any]:
    _require_exact_fields(args, ("campaign_id",))
    return get_campaign_financials(args["campaign_id"])


def _handle_search_promotion_policy(args: dict[str, Any]) -> dict[str, Any]:
    _require_exact_fields(args, ("query",))
    return search_promotion_policy(args["query"])


_HANDLERS = {
    "get_campaign_financials": _handle_get_campaign_financials,
    "search_promotion_policy": _handle_search_promotion_policy,
    "calculate_promotion_scenario": calculate_promotion_scenario,
}


def dispatch_tool(name: Any, args: Any) -> dict[str, Any]:
    """Validate and run one tool call. Never raises ToolError; returns a structured envelope."""
    try:
        if not isinstance(name, str) or name not in _HANDLERS:
            raise ToolError(ErrorCode.UNKNOWN_TOOL, f"Unknown tool '{name}'.")
        if not isinstance(args, dict):
            raise ToolError(ErrorCode.INVALID_ARGUMENTS, "Tool arguments must be a JSON object.")
        return {"ok": True, "tool": name, "result": _HANDLERS[name](args)}
    except ToolError as exc:
        return {"ok": False, "tool": name if isinstance(name, str) else None, "error": exc.to_dict()}
