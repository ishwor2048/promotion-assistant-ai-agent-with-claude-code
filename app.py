"""Streamlit UI for the Promotion Decision Agent.

Launch:  .venv/bin/streamlit run app.py --server.address 127.0.0.1

Paid calls happen only inside a deliberate action (a button or form submit) and
exactly once per action; page load and widget reruns never call the model.
Reuses smoke.py configuration and prompt, agent.run_agent, SessionState and
telemetry. Charts and metrics are drawn only from the verified calculator
result (``AgentResult.calculation``), never from model text.

Theme: .streamlit/config.toml.

Test hook: if ``st.session_state["_client_factory"]`` is set (by tests), it is
used instead of ``smoke.build_client``. Browsers cannot set session state.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import altair as alt
import streamlit as st

import agent
import smoke
import telemetry
import tools
from session_state import SessionState

DOTENV_PATH = Path(__file__).resolve().parent / ".env"  # git-ignored; local runs only
DOTENV_KEYS = (smoke.API_KEY_ENV, smoke.MODEL_ENV)

CAMPAIGN = "weekend-promo"
FICTIONAL_LABEL = (
    "`weekend-promo` and its figures are synthetic demo data. "
    "They do not describe a real company, campaign or result."
)
GOLDEN_QUESTION = "Should we repeat the weekend-promo campaign?"
PRESETS: dict[str, dict[str, Any]] = {
    "shipping": {
        "label": "Remove free shipping",
        "icon": ":material/local_shipping:",
        "question": "For weekend-promo, what if we removed free shipping?",
        "flags": {"remove_free_shipping": True, "reset_acquisition_to_baseline": False},
    },
    "acquisition": {
        "label": "Reset acquisition",
        "icon": ":material/ads_click:",
        "question": "For weekend-promo, what if acquisition cost went back to baseline?",
        "flags": {"remove_free_shipping": False, "reset_acquisition_to_baseline": True},
    },
    "both": {
        "label": "Both changes",
        "icon": ":material/stacks:",
        "question": "For weekend-promo, what if we removed free shipping and reset acquisition cost to baseline?",
        "flags": {"remove_free_shipping": True, "reset_acquisition_to_baseline": True},
    },
}
CUSTOM_FIELDS = (
    ("baseline_net_revenue", "Net revenue (USD)", 100000),
    ("baseline_contribution_profit", "Contribution profit (USD)", 30000),
    ("proposed_net_revenue", "Net revenue (USD)", 125000),
    ("proposed_contribution_profit", "Contribution profit (USD)", 34000),
)
CUSTOM_QUESTION = "Evaluate my custom simulation."

KIND_OBSERVED = "observed"
KIND_PRESET = "preset"
KIND_USER = "user-entered"
KIND_BADGE = {
    KIND_OBSERVED: ("Observed", ":material/visibility:", "blue"),
    KIND_PRESET: ("Preset scenario", ":material/science:", "orange"),
    KIND_USER: ("User-entered", ":material/edit_note:", "violet"),
}
KIND_TEXT = {
    KIND_OBSERVED: "Bundled fictional finance records [finance:weekend-promo]. "
                   "These are period differences, not causal evidence.",
    KIND_PRESET: "A conditional what-if on the bundled fictional figures. Not a forecast.",
    KIND_USER: "Amounts you submitted [input:custom-simulation]. Not checked against finance records.",
}
STEP_LABELS = {
    "net_revenue_change": "Net revenue",
    "product_cost_change": "Product cost",
    "fulfillment_cost_change": "Fulfillment",
    "acquisition_cost_change": "Acquisition",
    "combined_cost_change": "Combined costs",
}
CHART_COLORS = {"total": "#6366F1", "increase": "#16A34A", "decrease": "#DC2626"}


# --------------------------------------------------------------------------- #
# Pure helpers (tested directly)
# --------------------------------------------------------------------------- #


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def format_usd(value: int) -> str:
    return f"-${abs(value):,}" if value < 0 else f"${value:,}"


def format_signed_usd(value: int) -> str:
    return ("+" if value >= 0 else "-") + f"${abs(value):,}"


def format_pct(pct: float | None) -> str:
    return f"{pct:+.1f}%" if pct is not None else "% n/a"


def format_change(change: int, pct: float | None) -> str:
    return f"{format_signed_usd(change)} ({format_pct(pct)})"


def demote_headings(markdown: str) -> str:
    """Render the brief's own headings one level below the page's section headings."""
    return re.sub(r"^#{1,3}(?=\s)", "####", markdown, flags=re.MULTILINE)


def display_kind(calculation: Mapping[str, Any] | None) -> str | None:
    if not calculation:
        return None
    if calculation.get("mode") == "custom":
        return KIND_USER
    return KIND_PRESET if calculation.get("scenario", {}).get("is_modeled") else KIND_OBSERVED


def summary(calculation: Mapping[str, Any]) -> dict[str, Any]:
    changes = calculation["changes_vs_baseline"]
    side = "proposed" if calculation.get("mode") == "custom" else "result"
    return {
        "revenue_change": changes["net_revenue"]["change"],
        "revenue_pct": changes["net_revenue"]["change_pct"],
        "baseline_contribution": calculation["baseline"]["contribution_profit"],
        "contribution": calculation[side]["contribution_profit"],
        "profit_change": changes["contribution_profit"]["change"],
        "profit_pct": changes["contribution_profit"]["change_pct"],
        "status": calculation["policy_outcome"]["status"],
        "recommendation": calculation["policy_outcome"]["recommendation"],
    }


def build_waterfall_rows(calculation: Mapping[str, Any] | None) -> list[dict[str, Any]] | None:
    """Waterfall rows from the verified bridge, or None if any value fails to verify."""
    bridge = (calculation or {}).get("bridge")
    if not isinstance(bridge, Mapping) or bridge.get("reconciled") is not True:
        return None
    start, end, steps = bridge.get("start"), bridge.get("end"), bridge.get("steps")
    if not (_is_int(start) and _is_int(end) and isinstance(steps, list) and steps):
        return None
    final_label = "Proposed" if calculation.get("mode") == "custom" else "Result"
    rows = [{"order": 0, "label": "Baseline", "start": 0, "end": start, "amount": start,
             "kind": "total", "text": format_usd(start)}]
    running = start
    for i, step in enumerate(steps, start=1):
        effect, total = step.get("effect_on_profit"), step.get("running_total")
        if not (_is_int(effect) and _is_int(total)) or running + effect != total:
            return None
        rows.append({
            "order": i, "label": STEP_LABELS.get(step.get("item"), str(step.get("item"))),
            "start": running, "end": total, "amount": effect,
            "kind": "increase" if effect >= 0 else "decrease", "text": format_signed_usd(effect),
        })
        running = total
    if running != end:
        return None
    rows.append({"order": len(rows), "label": final_label, "start": 0, "end": end, "amount": end,
                 "kind": "total", "text": format_usd(end)})
    return rows


def waterfall_chart(rows: list[dict[str, Any]]) -> alt.LayerChart:
    labels = [r["label"] for r in rows]
    base = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X("label:N", sort=labels, title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=12, labelLimit=120, ticks=False, domain=False)),
    )
    bars = base.mark_bar(cornerRadius=4, size=46).encode(
        y=alt.Y("start:Q", title=None, axis=alt.Axis(format="$,.0f", grid=True, tickCount=5, domain=False)),
        y2="end:Q",
        color=alt.Color(
            "kind:N",
            scale=alt.Scale(domain=list(CHART_COLORS), range=list(CHART_COLORS.values())),
            legend=None,
        ),
        tooltip=[alt.Tooltip("label:N", title="Step"), alt.Tooltip("text:N", title="Amount")],
    )
    labels_layer = base.mark_text(dy=-8, fontSize=12, fontWeight=600).encode(
        y=alt.Y("top:Q"), text="text:N",
    ).transform_calculate(top="max(datum.start, datum.end)")
    zero = alt.Chart(alt.Data(values=[{"y": 0}])).mark_rule(strokeDash=[4, 4], opacity=0.5).encode(y="y:Q")
    return alt.layer(bars, labels_layer, zero).properties(height=340)


def load_local_env(path: Path | None) -> list[str]:
    """Copy ANTHROPIC_API_KEY / ANTHROPIC_MODEL from a local .env into os.environ.

    Only fills variables that are unset or empty, so real environment variables and
    host secrets always win. Returns the names it set (never the values). A missing
    or unreadable file is ignored.
    """
    if path is None:
        return []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    loaded = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = (part.strip() for part in line.split("=", 1))
        value = value.strip('"').strip("'")
        if name in DOTENV_KEYS and value and not os.environ.get(name, "").strip():
            os.environ[name] = value
            loaded.append(name)
    return loaded


def validate_custom(values: Mapping[str, Any]) -> tuple[Mapping[str, int] | None, str | None]:
    """Validate before any paid call; returns an immutable copy or an error message."""
    try:
        tools.compute_custom_scenario(**{k: values.get(k) for k, _, _ in CUSTOM_FIELDS})
    except tools.ToolError as exc:
        return None, exc.message
    return MappingProxyType({k: values[k] for k, _, _ in CUSTOM_FIELDS}), None


# --------------------------------------------------------------------------- #
# Logging (stderr, resolved at emit time)
# --------------------------------------------------------------------------- #


class _StderrHandler(logging.Handler):
    _promotion_app = True

    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stderr.write(self.format(record) + "\n")
        except Exception:
            self.handleError(record)


def _configure_logging() -> None:
    for name in ("promotion_telemetry", "promotion_agent"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        if not any(getattr(h, "_promotion_app", False) for h in lg.handlers):
            handler = _StderrHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            lg.addHandler(handler)


# --------------------------------------------------------------------------- #
# Actions (one paid run per deliberate action)
# --------------------------------------------------------------------------- #


def _init_state() -> None:
    st.session_state.setdefault("agent_session", SessionState())
    st.session_state.setdefault("last_run", None)


def _execute(question: str, *, requested: str, preset: str | None = None,
             simulation_inputs: Mapping[str, int] | None = None) -> None:
    factory = st.session_state.get("_client_factory") or smoke.build_client
    try:
        settings = smoke.load_settings()
        system_prompt = smoke.load_system_prompt()
        client = factory(settings)
    except smoke.ConfigError as exc:
        st.session_state["last_run"] = {"config_error": str(exc)}
        return
    except Exception as exc:  # never echo details that may contain secrets
        st.session_state["last_run"] = {"config_error": f"Could not create client ({type(exc).__name__})."}
        return

    session: SessionState = st.session_state["agent_session"]
    started = time.perf_counter()
    with st.spinner("Analyzing with the agent...", show_time=True):
        result = agent.run_agent(
            question,
            client=client,
            model=settings.model,
            system_prompt=system_prompt,
            previous_campaign_id=session.campaign_id,
            simulation_inputs=simulation_inputs,
        )
    session.record_result(result)
    telemetry.emit_run(result, duration_ms=(time.perf_counter() - started) * 1000)
    st.session_state["last_run"] = {
        "result": result,
        "requested": requested,
        "preset": preset,
        "submitted": dict(simulation_inputs) if simulation_inputs is not None else None,
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _render_header() -> None:
    st.title("Promotion decision agent", icon=":material/campaign:")
    st.caption("Read-only decision support for repeating a promotion. "
               "It recommends a next step; it never approves, launches or changes spend.")
    with st.container(horizontal=True, gap="small"):
        st.badge("Fictional data", icon=":material/science:", color="violet")
        st.badge("Read-only", icon=":material/lock:", color="gray")
        st.badge("Full rollout: pending approval", icon=":material/pending:", color="orange")
    st.caption(f":material/info: **Fictional campaign.** {FICTIONAL_LABEL}")
    try:
        smoke.load_settings()
    except smoke.ConfigError as exc:
        st.error(f"{exc} Set it in the environment before running an analysis.",
                 title="Configuration missing", icon=":material/key_off:")


def _render_actions() -> None:
    session: SessionState = st.session_state["agent_session"]
    with st.container(border=True):
        ask_tab, custom_tab = st.tabs([":material/forum: Ask", ":material/calculate: Custom simulation"])

        with ask_tab:
            with st.form("question_form", border=False):
                question = st.text_area("Your question", key="question", placeholder=GOLDEN_QUESTION, height=96)
                asked = st.form_submit_button("Ask the agent", key="ask_submit", type="primary",
                                              icon=":material/send:", width="stretch")
            if asked:
                if not question.strip():
                    st.session_state["last_run"] = {"input_error": "Enter a question before asking."}
                else:
                    _execute(question.strip(), requested=KIND_OBSERVED)

            st.caption("Golden example")
            if st.button(GOLDEN_QUESTION, key="golden", icon=":material/star:", width="stretch"):
                _execute(GOLDEN_QUESTION, requested=KIND_OBSERVED)

            st.caption("Preset scenarios on the bundled fictional figures")
            with st.container(horizontal=True, gap="small"):
                for key, preset in PRESETS.items():
                    if st.button(preset["label"], key=f"preset_{key}", icon=preset["icon"], width="stretch"):
                        _execute(preset["question"], requested=KIND_PRESET, preset=key)

        with custom_tab:
            st.caption("Whole USD. Net revenue must be 0 or more; contribution profit may be negative "
                       "but cannot exceed net revenue. Values are checked before any model call.")
            with st.form("custom_form", border=False):
                base_col, prop_col = st.columns(2, gap="medium")
                values: dict[str, Any] = {}
                base_col.markdown("**Baseline**")
                prop_col.markdown("**Proposed**")
                for i, (key, label, default) in enumerate(CUSTOM_FIELDS):
                    col = base_col if i < 2 else prop_col
                    values[key] = col.number_input(label, value=default, step=1000, format="%d",
                                                   key=f"custom_{key}")
                custom_question = st.text_input("Question", value=CUSTOM_QUESTION, key="custom_question")
                simulate = st.form_submit_button("Run custom simulation", key="custom_submit", type="primary",
                                                 icon=":material/play_arrow:", width="stretch")
            if simulate:
                frozen, error = validate_custom(values)
                if error:
                    st.session_state["last_run"] = {"input_error": f"Invalid custom inputs: {error}"}
                else:
                    _execute(custom_question.strip() or CUSTOM_QUESTION, requested=KIND_USER,
                             simulation_inputs=frozen)

    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        context_slot = st.empty()  # filled after the reset button so it never shows a stale value
        if st.button("Reset context", key="reset", icon=":material/restart_alt:", type="tertiary"):
            session.clear()
            st.session_state["last_run"] = None
            st.toast("Session context cleared.", icon=":material/check_circle:")
        context = session.campaign_id
        context_slot.caption(f":material/history: Follow-up context: `{context}`" if context
                             else ":material/history: Follow-up context: none")


def _render_result() -> None:
    run = st.session_state.get("last_run")
    if not run:
        with st.container(border=True):
            st.subheader("Decision brief", icon=":material/insights:")
            st.caption("No analysis yet. Ask a question, run the golden example or a preset, or submit a "
                       "custom simulation. Nothing is sent to the model until you do.")
        return
    if "config_error" in run:
        st.error(run["config_error"], title="Configuration error", icon=":material/key_off:")
        return
    if "input_error" in run:
        st.error(run["input_error"], title="Check your input", icon=":material/error:")
        return

    result: agent.AgentResult = run["result"]
    if result.status != agent.STATUS_COMPLETED:
        err = result.error or {}
        detail = ", ".join(str(err[k]) for k in ("code", "type") if err.get(k))
        st.error(f"The run did not complete: {result.status}" + (f" ({detail})." if detail else "."),
                 title="Run failed", icon=":material/error:")
        _render_details(result, None)
        return

    calc = result.calculation
    kind = display_kind(calc)
    if run["requested"] == KIND_PRESET:
        want = PRESETS[run["preset"]]["flags"]
        got = {k: (calc or {}).get("scenario", {}).get(k) for k in want}
        if calc is None or calc.get("mode") != "fixture" or got != want:
            st.warning("The verified calculation does not match the selected preset. "
                       "Only the agent's brief is shown below.", icon=":material/warning:")
            calc, kind = None, None

    if calc is None:
        with st.container(border=True):
            st.subheader("Decision", icon=":material/gavel:")
            st.caption("No verified calculation in this run, so no figures or chart are shown.")
    else:
        s = summary(calc)
        with st.container(border=True):
            st.subheader("Decision", icon=":material/gavel:")
            if s["status"] == tools.STATUS_FINANCE_REVIEW:
                st.warning(s["recommendation"], title="Finance review required", icon=":material/pan_tool:")
            else:
                st.info(s["recommendation"], title="Controlled test may be considered", icon=":material/science:")
            label, icon, color = KIND_BADGE[kind]
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                st.badge(label, icon=icon, color=color)
                st.caption(KIND_TEXT[kind])

        m1, m2, m3 = st.columns(3)
        pct_off = {"delta_color": "off", "delta_arrow": "off"}
        m1.metric("Revenue change", format_signed_usd(s["revenue_change"]), format_pct(s["revenue_pct"]),
                  border=True, delta_description="vs baseline",
                  **(pct_off if s["revenue_pct"] is None else {}))
        m2.metric("Contribution profit", format_usd(s["contribution"]),
                  f"baseline {format_usd(s['baseline_contribution'])}", border=True, **pct_off)
        m3.metric("Profit change", format_signed_usd(s["profit_change"]), format_pct(s["profit_pct"]),
                  border=True, delta_description="vs baseline",
                  **(pct_off if s["profit_pct"] is None else {}))
        if s["revenue_pct"] is None or s["profit_pct"] is None:
            st.caption("% n/a: a percentage is shown only when the baseline is positive.")

        if kind == KIND_PRESET:
            with st.container(border=True):
                st.markdown("**:material/rule: Scenario assumptions**")
                st.markdown("\n".join(f"- {item}" for item in calc.get("assumptions", [])))
        if kind == KIND_USER and run.get("submitted"):
            st.caption("Submitted amounts (frozen for this run): "
                       + ", ".join(f"{k} = {format_usd(v)}" for k, v in run["submitted"].items()))

        with st.container(border=True):
            st.subheader("Contribution bridge", icon=":material/waterfall_chart:")
            rows = build_waterfall_rows(calc)
            if rows is None:
                st.caption("Chart unavailable: the bridge values could not be verified.")
            else:
                st.altair_chart(waterfall_chart(rows), width="stretch",
                                alt="Waterfall from baseline to result contribution profit")

    with st.container(border=True):
        st.subheader("Agent brief", icon=":material/article:")
        st.markdown(demote_headings(result.answer))
    _render_details(result, calc)


def _render_details(result: agent.AgentResult, calc: Mapping[str, Any] | None) -> None:
    if calc is not None:
        with st.expander("Evidence (verified tool output)", icon=":material/fact_check:"):
            with st.container(horizontal=True, gap="small"):
                for source in calc.get("sources", []):
                    st.badge(source, icon=":material/link:", color="gray")
            st.json(calc, expanded=False)
    with st.expander("Safe tool trace", icon=":material/route:"):
        if not result.trace:
            st.caption("No tool calls.")
        else:
            st.dataframe(
                [{"#": e.order, "tool": e.tool, "outcome": e.outcome, "ms": e.duration_ms,
                  "evidence": e.evidence_id or "-"} for e in result.trace],
                hide_index=True, width="stretch", alt="Tool calls made in this run",
            )
        st.caption(f"Model requests: {result.model_requests} | tool calls: {result.tool_calls}")


def main() -> None:
    st.set_page_config(page_title="Promotion decision agent", page_icon=":material/campaign:", layout="wide")
    _configure_logging()
    # Temporary local convenience: read the key from the git-ignored .env. Tests point
    # "_dotenv_path" at None or a temp file so the real .env is never used in tests.
    load_local_env(st.session_state.get("_dotenv_path", DOTENV_PATH))
    _init_state()
    _render_header()
    left, right = st.columns([5, 7], gap="large")
    with left:
        _render_actions()
    with right:
        _render_result()


if __name__ == "__main__":  # streamlit run and AppTest execute the script as __main__
    main()
