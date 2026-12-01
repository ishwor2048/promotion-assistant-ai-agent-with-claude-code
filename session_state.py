"""Explicit per-session state: only the last verified campaign ID (SCOPE.md §11).

Create one ``SessionState`` per user session (for example, one per Streamlit
session) and pass ``state.campaign_id`` as ``previous_campaign_id`` to
``agent.run_agent``. The module holds no global mutable state and never writes
to disk; the value lives only as long as the object.

An ID is stored only from a completed run whose trace shows a successful
``get_campaign_financials`` call with matching finance evidence. IDs that a
user typed, or that appear in model text, are never stored.
"""

from __future__ import annotations

from agent import FINANCIALS, STATUS_COMPLETED, AgentResult
import tools

FINANCE_EVIDENCE_PREFIX = "finance:"


def verified_campaign_id(result: AgentResult) -> str | None:
    """The campaign ID a completed run verified by lookup, or None."""
    if result.status != STATUS_COMPLETED:
        return None
    campaign_id = result.campaign_id
    if not isinstance(campaign_id, str):
        return None
    try:
        tools._validate_campaign_id(campaign_id)
    except tools.ToolError:
        return None
    evidence = FINANCE_EVIDENCE_PREFIX + campaign_id
    looked_up = any(
        e.tool == FINANCIALS and e.outcome == "ok" and e.evidence_id == evidence
        for e in result.trace
    )
    return campaign_id if looked_up else None


class SessionState:
    """Holds one value: the last verified campaign ID for follow-up questions."""

    __slots__ = ("_campaign_id",)

    def __init__(self) -> None:
        self._campaign_id: str | None = None

    @property
    def campaign_id(self) -> str | None:
        """Pass this as ``previous_campaign_id``; the prompt makes an explicit ID win."""
        return self._campaign_id

    def record_result(self, result: AgentResult) -> bool:
        """Store the run's verified campaign ID. Returns True only if the value was updated.

        Runs that did not complete, custom-only runs and runs without a verified lookup
        leave the stored value unchanged.
        """
        campaign_id = verified_campaign_id(result)
        if campaign_id is None:
            return False
        self._campaign_id = campaign_id
        return True

    def clear(self) -> None:
        self._campaign_id = None

    def __repr__(self) -> str:
        return f"SessionState(campaign_id={self._campaign_id!r})"
