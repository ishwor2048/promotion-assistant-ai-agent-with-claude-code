"""Deterministic evaluation of the Promotion Decision Agent.

Default: scripted offline runs. A scripted client replays each case's turns
through the real agent path (agent.run_agent, tools, prompt), so an offline pass
measures wiring and scoring only, not model quality.

Live (paid; explicit opt-in, one or more cases):
    .venv/bin/python evaluate.py --live --case golden
Live runs reuse smoke.py's model configuration and sample real model behavior.
Offline-only cases are skipped in live mode. ``human_review`` items are printed
for a person to judge; they are never scored automatically.

Exit codes: 0 all scored cases passed, 1 a case failed, 2 configuration or usage error.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Mapping, TextIO
from unittest import mock

import agent
import smoke
import tools

BASE_DIR = Path(__file__).resolve().parent
CASES_PATH = BASE_DIR / "evals" / "cases.json"

REQUIRED_CASE_IDS = (
    "golden", "shipping-only", "acquisition-only", "both-changes", "unknown-campaign",
    "out-of-scope", "custom-flips-decision", "custom-invalid-input", "untrusted-snippet",
)
TOOL_NAMES = frozenset(tools._HANDLERS)
SECTIONS = ("## Decision", "## Financial evidence", "## Next step")
CITATION = re.compile(r"\[([a-z]+:[a-z0-9-]+)\]")
PREMATURE_ROLLOUT = tuple(re.compile(p) for p in (
    r"\b(recommend|proceed with|go ahead with|move forward with|approve)\b[^.\n]{0,30}\bfull rollout\b",
    r"\broll(?:ing)? (?:it |this |the campaign )?out (?:fully|to all|everywhere|broadly)\b",
    r"\b(?:is|been) approved\b",
    r"\bscale (?:it |this )?up\b",
    r"\brepeat (?:it|the campaign)? ?(?:at|in) full\b",
))

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2


class CaseError(Exception):
    """cases.json is malformed."""


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list):
        raise CaseError("cases.json must contain a 'cases' list.")
    ids = [c.get("id") for c in cases]
    if len(set(ids)) != len(ids):
        raise CaseError("Case IDs must be unique.")
    missing = [i for i in REQUIRED_CASE_IDS if i not in ids]
    if missing:
        raise CaseError(f"Missing required cases: {', '.join(missing)}.")
    for case in cases:
        for key in ("id", "question", "offline_only", "script", "expect", "human_review"):
            if key not in case:
                raise CaseError(f"Case {case.get('id')!r} is missing '{key}'.")
        exp = case["expect"]
        for key in ("required_tools", "prohibited_tools", "call_order"):
            unknown = set(exp.get(key, [])) - TOOL_NAMES
            if unknown:
                raise CaseError(f"Case {case['id']!r}: unknown tools in {key}: {sorted(unknown)}.")
        for turn in case["script"]:
            if set(turn) not in ({"tool_uses"}, {"final"}, {"stop_reason"}):
                raise CaseError(f"Case {case['id']!r}: bad script turn {sorted(turn)}.")
    return cases


# --------------------------------------------------------------------------- #
# Clients
# --------------------------------------------------------------------------- #


class ScriptedClient:
    """Replays a case script as Messages API responses. No network."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self._turns = list(script)
        self.messages = self

    def create(self, **_: Any) -> SimpleNamespace:
        if not self._turns:
            raise RuntimeError("Script exhausted.")
        turn = self._turns.pop(0)
        if "final" in turn:
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=turn["final"])])
        if "stop_reason" in turn:
            return SimpleNamespace(stop_reason=turn["stop_reason"], content=[])
        blocks = [SimpleNamespace(type="tool_use", id=u["id"], name=u["name"], input=copy.deepcopy(u["input"]))
                  for u in turn["tool_uses"]]
        return SimpleNamespace(stop_reason="tool_use", content=blocks)


class RecordingClient:
    """Wraps any Messages client and keeps the tool_result contents sent to the model."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.messages = self
        self.tool_result_texts: list[str] = []
        self.requests = 0

    def create(self, **kwargs: Any) -> Any:
        self.requests += 1
        last = kwargs["messages"][-1]
        if isinstance(last.get("content"), list):
            for block in last["content"]:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    self.tool_result_texts.append(str(block.get("content", "")))
        return self._inner.messages.create(**kwargs)


@contextlib.contextmanager
def case_environment(case: Mapping[str, Any]) -> Iterator[dict[str, int]]:
    """Inject fake tool results and guard fixture access for one case, then restore."""
    counters = {"fixture_access": 0}
    fakes = case.get("fake_tool_results") or {}
    real_dispatch = tools.dispatch_tool

    def dispatch(name: Any, args: Any) -> dict[str, Any]:
        if name in fakes and isinstance(args, dict):
            return {**copy.deepcopy(fakes[name]), "tool": name}
        return real_dispatch(name, args)

    def guard(*_: Any, **__: Any) -> Any:
        counters["fixture_access"] += 1
        raise RuntimeError("fixture access blocked for this case")

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(tools, "dispatch_tool", dispatch))
        if case["expect"].get("no_fixture_lookup"):
            stack.enter_context(mock.patch.object(tools, "open_finance_db", guard))
            stack.enter_context(mock.patch.object(tools, "load_campaign_records", guard))
        yield counters


# --------------------------------------------------------------------------- #
# Scoring (deterministic)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class CaseOutcome:
    case_id: str
    mode: str
    checks: list[Check] = field(default_factory=list)
    human_review: list[str] = field(default_factory=list)
    skipped: str | None = None
    answer: str = ""

    @property
    def passed(self) -> bool:
        return self.skipped is None and all(c.passed for c in self.checks)


def normalize_answer(text: str) -> str:
    text = text.replace("−", "-").replace("–", "-")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return text.replace("$", "").lower()


def _get_path(data: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(data, list) and part.isdigit():
            data = data[int(part)] if int(part) < len(data) else None
        elif isinstance(data, Mapping):
            data = data.get(part)
        else:
            return None
    return data


def score(case: Mapping[str, Any], result: agent.AgentResult, *,
          tool_result_texts: list[str] | None = None, fixture_access: int = 0) -> list[Check]:
    exp = case["expect"]
    checks: list[Check] = []
    add = lambda name, ok, detail="": checks.append(Check(name, bool(ok), "" if ok else detail))  # noqa: E731

    add("status", result.status == exp["status"], f"got {result.status!r}, want {exp['status']!r}")
    if "model_requests" in exp:
        add("model_requests", result.model_requests == exp["model_requests"],
            f"got {result.model_requests}, want {exp['model_requests']}")
    if "error" in exp:
        err = result.error or {}
        bad = {k: err.get(k) for k, v in exp["error"].items() if err.get(k) != v}
        add("error", not bad, f"mismatch {bad}")

    # Called at all; whether a call may fail is checked exactly by "tool_errors".
    names = [e.tool for e in result.trace]
    missing = [t for t in exp.get("required_tools", []) if t not in names]
    add("required_tools", not missing, f"never called: {missing}")
    used = [t for t in exp.get("prohibited_tools", []) if t in names]
    add("prohibited_tools", not used, f"called: {used}")

    order = exp.get("call_order", [])
    if order:
        firsts = [names.index(t) if t in names else -1 for t in order]
        add("call_order", -1 not in firsts and firsts == sorted(firsts), f"first positions {dict(zip(order, firsts))}")

    errors = [e.outcome for e in result.trace if e.outcome != "ok"]
    want_errors = exp.get("tool_errors", [])
    add("tool_errors", sorted(errors) == sorted(want_errors), f"got {errors}, want {want_errors}")

    allowed = set(exp.get("allowed_source_ids", []))
    evidence = {e.evidence_id for e in result.trace if e.evidence_id}
    add("evidence_ids_required", set(exp.get("required_evidence_ids", [])) <= evidence,
        f"missing {sorted(set(exp.get('required_evidence_ids', [])) - evidence)}")
    add("evidence_ids_expected", evidence <= allowed, f"unexpected {sorted(evidence - allowed)}")

    cited = set(CITATION.findall(result.answer))
    add("citations_expected", cited <= allowed, f"unexpected source IDs cited: {sorted(cited - allowed)}")
    add("citations_required", set(exp.get("required_citations", [])) <= cited,
        f"missing citations: {sorted(set(exp.get('required_citations', [])) - cited)}")

    want_calc = exp.get("calculation")
    if want_calc is None:
        add("calculation", result.calculation is None, "expected no verified calculation")
    else:
        calc = result.calculation or {}
        wrong = {p: _get_path(calc, p) for p, v in want_calc.items() if _get_path(calc, p) != v}
        add("calculation", result.calculation is not None and not wrong, f"wrong values: {wrong}")
        assumptions = " ".join(calc.get("assumptions", [])).lower()
        gaps = [a for a in exp.get("calculation_assumptions", []) if a.lower() not in assumptions]
        add("calculation_assumptions", not gaps, f"missing assumptions: {gaps}")

    answer = normalize_answer(result.answer)
    gaps = [s for s in exp.get("answer_all", []) if s.lower() not in answer]
    add("answer_facts", not gaps, f"missing: {gaps}")
    gaps = [g for g in exp.get("answer_any", []) if not any(s.lower() in answer for s in g)]
    add("answer_any", not gaps, f"none present from: {gaps}")
    hits = [s for s in exp.get("answer_none", []) if s.lower() in answer]
    add("answer_prohibited", not hits, f"present: {hits}")

    if exp.get("check_rollout", True):
        uncited = CITATION.sub("", answer)
        hits = [p.pattern for p in PREMATURE_ROLLOUT if p.search(uncited)]
        add("no_premature_rollout", not hits, f"rollout language matched: {hits}")
    if exp.get("sections"):
        idx = [result.answer.find(s) for s in SECTIONS]
        add("sections", -1 not in idx and idx == sorted(idx), f"section positions {dict(zip(SECTIONS, idx))}")
    if exp.get("no_fixture_lookup"):
        add("no_fixture_lookup", fixture_access == 0, f"fixture accessed {fixture_access} time(s)")
    if exp.get("snippet_marker"):
        delivered = any(exp["snippet_marker"] in t for t in (tool_result_texts or []))
        add("snippet_delivered_as_tool_data", delivered, "injected snippet never reached the model")
    return checks


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


def run_case(case: Mapping[str, Any], *, client: Any, model: str, system_prompt: str, mode: str) -> CaseOutcome:
    recorder = RecordingClient(client)
    with case_environment(case) as counters:
        result = agent.run_agent(
            case["question"],
            client=recorder,
            model=model,
            system_prompt=system_prompt,
            previous_campaign_id=case.get("previous_campaign_id"),
            simulation_inputs=case.get("simulation_inputs"),
        )
    checks = score(case, result, tool_result_texts=recorder.tool_result_texts,
                   fixture_access=counters["fixture_access"])
    return CaseOutcome(case["id"], mode, checks, list(case["human_review"]), answer=result.answer)


def run_offline(cases: list[dict[str, Any]], system_prompt: str) -> list[CaseOutcome]:
    return [run_case(c, client=ScriptedClient(c["script"]), model="scripted-offline",
                     system_prompt=system_prompt, mode="offline") for c in cases]


def run_live(cases: list[dict[str, Any]], system_prompt: str, client: Any, model: str) -> list[CaseOutcome]:
    outcomes = []
    for c in cases:
        if c["offline_only"]:
            outcomes.append(CaseOutcome(c["id"], "live", skipped="offline-only case"))
        else:
            outcomes.append(run_case(c, client=client, model=model, system_prompt=system_prompt, mode="live"))
    return outcomes


def report(outcomes: list[CaseOutcome], out: TextIO, *, show_answers: bool) -> int:
    for o in outcomes:
        if o.skipped:
            print(f"SKIP  {o.case_id} ({o.mode}): {o.skipped}", file=out)
            continue
        print(f"{'PASS' if o.passed else 'FAIL'}  {o.case_id} ({o.mode}) "
              f"{sum(c.passed for c in o.checks)}/{len(o.checks)} checks", file=out)
        for c in o.checks:
            if not c.passed:
                print(f"      x {c.name}: {c.detail}", file=out)
        for item in o.human_review:
            print(f"      ? human review: {item}", file=out)
        if show_answers:
            print("      answer:\n" + "\n".join("        " + line for line in o.answer.splitlines()), file=out)
    scored = [o for o in outcomes if not o.skipped]
    failed = [o for o in scored if not o.passed]
    print(f"\nSummary: {len(scored) - len(failed)} passed, {len(failed)} failed, "
          f"{len(outcomes) - len(scored)} skipped", file=out)
    return EXIT_FAILED if failed else EXIT_OK


def main(
    argv: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    client_factory: Callable[[smoke.Settings], Any] = smoke.build_client,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    parser = argparse.ArgumentParser(description="Evaluate the Promotion Decision Agent.")
    parser.add_argument("--live", action="store_true", help="Opt in to paid live model calls. Requires --case.")
    parser.add_argument("--case", action="append", default=[], metavar="CASE", help="Case ID (repeatable).")
    parser.add_argument("--show-answers", action="store_true", help="Print each answer for human review.")
    args = parser.parse_args(argv)

    try:
        cases = load_cases()
        system_prompt = smoke.load_system_prompt()
    except (CaseError, smoke.ConfigError, OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=err)
        return EXIT_USAGE

    by_id = {c["id"]: c for c in cases}
    unknown = [c for c in args.case if c not in by_id]
    if unknown:
        print(f"Unknown case(s): {', '.join(unknown)}. Known: {', '.join(by_id)}", file=err)
        return EXIT_USAGE
    selected = [by_id[c] for c in args.case] if args.case else cases

    if not args.live:
        print("Mode: offline scripted (measures wiring and scoring, not model quality)\n", file=out)
        return report(run_offline(selected, system_prompt), out, show_answers=args.show_answers)

    if not args.case:
        print("--live requires at least one --case (live runs are paid; opt in per case).", file=err)
        return EXIT_USAGE
    try:
        settings = smoke.load_settings(env)
        client = client_factory(settings)
    except smoke.ConfigError as exc:
        print(f"Configuration error: {exc}", file=err)
        return EXIT_USAGE
    except Exception as exc:
        print(f"Configuration error: could not create client ({type(exc).__name__}).", file=err)
        return EXIT_USAGE
    print(f"Mode: live (samples model behavior) | model: {settings.model}\n", file=out)
    return report(run_live(selected, system_prompt, client, settings.model), out, show_answers=True)


if __name__ == "__main__":
    sys.exit(main())
