"""Prompt loading, Claude client configuration and a command-line smoke run.

Importing this module is offline and side-effect free: it reads no environment
variables, files or network. Configuration is read only when a function is called.

Usage (live, paid; requires explicit authorization per CLAUDE.md):
    .venv/bin/python smoke.py "Should we repeat weekend-promo?"

Exit codes: 0 completed, 1 run did not complete, 2 configuration or usage error.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, TextIO

import anthropic

import agent
import telemetry
from session_state import SessionState

BASE_DIR = Path(__file__).resolve().parent
PROMPT_PATH = BASE_DIR / "prompts" / "promotion_decision.md"

API_KEY_ENV = "ANTHROPIC_API_KEY"
MODEL_ENV = "ANTHROPIC_MODEL"
TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 0

EXIT_OK = 0
EXIT_RUN_FAILED = 1
EXIT_CONFIG_ERROR = 2


class ConfigError(Exception):
    """Missing or invalid configuration. Messages never contain secret values."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    model: str


def load_system_prompt(path: Path = PROMPT_PATH) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"Cannot read system prompt at {path}: {type(exc).__name__}.") from None
    if not text:
        raise ConfigError(f"System prompt at {path} is empty.")
    return text


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    api_key = (env.get(API_KEY_ENV) or "").strip()
    model = (env.get(MODEL_ENV) or "").strip()
    if not api_key:
        raise ConfigError(f"{API_KEY_ENV} is not set.")
    if not model:
        raise ConfigError(f"{MODEL_ENV} is not set.")
    return Settings(api_key=api_key, model=model)


def build_client(settings: Settings, *, timeout: float = TIMEOUT_SECONDS) -> anthropic.Anthropic:
    """Anthropic client with a finite timeout and no SDK retries (one request = one attempt)."""
    return anthropic.Anthropic(api_key=settings.api_key, timeout=timeout, max_retries=MAX_RETRIES)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Promotion Decision Agent question.")
    parser.add_argument("question", nargs="+", help="The question to ask.")
    parser.add_argument(
        "--previous-campaign-id",
        default=None,
        help="Optional. The 'Follow-up campaign ID' printed by an earlier run, used only "
        "for follow-up questions that name no campaign.",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Write structured JSON telemetry lines to stderr.",
    )
    parser.add_argument(
        "--custom",
        nargs=4,
        type=int,
        metavar=("BASE_REV", "BASE_PROFIT", "PROPOSED_REV", "PROPOSED_PROFIT"),
        help="Custom simulation inputs in whole USD.",
    )
    return parser.parse_args(argv)


def _print_result(result: agent.AgentResult, model: str, out: TextIO) -> None:
    print(f"Status: {result.status}", file=out)
    print(f"Model: {model} | model requests: {result.model_requests} | tool calls: {result.tool_calls}", file=out)
    if result.error:
        safe = {k: result.error.get(k) for k in ("code", "type", "status_code", "stop_reason") if result.error.get(k) is not None}
        print(f"Error: {safe}", file=out)
    print("\nBrief:\n" + result.answer, file=out)
    print("\nTrace:", file=out)
    if not result.trace:
        print("  (no tool calls)", file=out)
    for e in result.trace:
        print(f"  {e.order}. {e.tool}  {e.outcome}  {e.duration_ms:.1f} ms  {e.evidence_id or '-'}", file=out)


def main(
    argv: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    client_factory: Callable[[Settings], Any] = build_client,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    args = _parse_args(argv)
    try:
        settings = load_settings(env)
        system_prompt = load_system_prompt()
        client = client_factory(settings)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=err)
        return EXIT_CONFIG_ERROR
    except Exception as exc:  # client construction failure; never echo details that may hold secrets
        print(f"Configuration error: could not create client ({type(exc).__name__}).", file=err)
        return EXIT_CONFIG_ERROR

    simulation_inputs = None
    if args.custom is not None:
        simulation_inputs = dict(zip(
            ("baseline_net_revenue", "baseline_contribution_profit",
             "proposed_net_revenue", "proposed_contribution_profit"),
            args.custom,
        ))

    # The CLI argument is context for this run only; the session stores an ID only
    # after a completed run verifies it by lookup.
    session = SessionState()
    started = time.perf_counter()
    result = agent.run_agent(
        " ".join(args.question),
        client=client,
        model=settings.model,
        system_prompt=system_prompt,
        previous_campaign_id=args.previous_campaign_id,
        simulation_inputs=simulation_inputs,
    )
    duration_ms = (time.perf_counter() - started) * 1000
    session.record_result(result)
    _print_result(result, settings.model, out)
    print(f"\nFollow-up campaign ID: {session.campaign_id or '(none verified in this run)'}", file=out)
    if args.telemetry:
        telemetry.emit_run(result, duration_ms=duration_ms, sink=lambda line: print(line, file=err))
    return EXIT_OK if result.status == agent.STATUS_COMPLETED else EXIT_RUN_FAILED


if __name__ == "__main__":
    sys.exit(main())
