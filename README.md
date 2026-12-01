# promotion-assistant-ai-agent-with-claude-code

A read-only **Promotion Decision Agent** built on the Anthropic Messages API. It answers
"should we repeat this promotion?" with a short decision brief backed by deterministic tools:
finance records (SQLite, in memory), a written approval policy and a contribution-profit
calculator. It recommends a next step; it never approves campaigns, changes spend, runs
arbitrary SQL, uses a shell or browses the web.

> **All data is fictional.** `weekend-promo` and its figures are synthetic demo data
> (see [SCOPE.md](SCOPE.md)). They do not describe a real company, campaign or result.

| File | Role |
| --- | --- |
| [SCOPE.md](SCOPE.md), [CLAUDE.md](CLAUDE.md) | Product contract and working rules |
| [tools.py](tools.py), [data/](data/) | Three read-only tools, seeded data and policy |
| [agent.py](agent.py) | Tool loop: 4 model requests and 6 tool calls per question |
| [prompts/promotion_decision.md](prompts/promotion_decision.md) | System prompt (decision brief) |
| [session_state.py](session_state.py), [telemetry.py](telemetry.py) | Follow-up context and JSON logs |
| [smoke.py](smoke.py) | Configuration and a one-question CLI |
| [evaluate.py](evaluate.py), [evals/cases.json](evals/cases.json) | Scored evaluation cases |
| [app.py](app.py) | Streamlit UI |

## Setup

Requires Python 3.12.

```zsh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env    # then set ANTHROPIC_API_KEY; ANTHROPIC_MODEL defaults to claude-opus-5-5
```

`.env` is git-ignored. For local runs, `app.py` fills `ANTHROPIC_API_KEY` and
`ANTHROPIC_MODEL` from `.env` when they are not already set in the environment (real
environment variables and host secrets always win). `smoke.py` and `evaluate.py` read only
environment variables, so export `.env` into your shell before those live commands:

```zsh
set -a; source .env; set +a
```

## Tests (offline, free)

```zsh
.venv/bin/python -m pytest -q      # unit, agent, prompt, state, telemetry, eval and UI tests
.venv/bin/python evaluate.py       # 9 scripted evaluation cases
```

Both use fake or scripted model clients and make no network calls. A passing offline
evaluation shows that wiring and scoring work; it says nothing about model quality.

## Live runs (paid)

Each question makes up to 4 model requests. Export `.env` first (see Setup).

```zsh
.venv/bin/python smoke.py "Should we repeat the weekend-promo campaign?"
.venv/bin/python smoke.py --telemetry --previous-campaign-id weekend-promo "What if we removed free shipping?"
.venv/bin/python evaluate.py --live --case golden
.venv/bin/python evaluate.py --live --case shipping-only --case acquisition-only --case both-changes
```

`evaluate.py --live` requires at least one `--case` and skips offline-only cases. Live runs
sample model behavior: read the printed answers and the `? human review` prompts, because
wording checks can fail on valid phrasing.

## Run the app

```zsh
set -a; source .env; set +a
.venv/bin/streamlit run app.py --server.address 127.0.0.1
```

- Loading the page or changing a widget never calls the model. Each button or form submit
  makes exactly one agent run.
- **Ask** tab: a free question, the golden example, and three presets (remove free shipping,
  reset acquisition, both) bound to the bundled fictional figures.
- **Custom simulation** tab: baseline and proposed net revenue and contribution profit in
  whole USD. Values are validated before any model call and frozen for the run.
- Results show revenue change, contribution profit, profit change, the policy decision and a
  waterfall bridge, all from the verified calculator output, labeled as observed, preset or
  user-entered. Evidence and a safe tool trace are in expandable sections.
- **Reset session context** clears the remembered campaign used for follow-up questions.

## Private deployment

Keep the app private: it spends your API credits on every question.

- **Local only (recommended):** run with `--server.address 127.0.0.1` as above so only this
  machine can reach it.
- **Hosted:** use a host that supports private, authenticated access, and set
  `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL` as secrets or environment variables in the host,
  never in the repository. On Streamlit Community Cloud, add them as top-level secrets and
  restrict viewers to invited accounts. Set a spend limit on the API key.
- Deploying is an outward-facing action: per [CLAUDE.md](CLAUDE.md), it needs explicit
  authorization.

## Logs

The app, `smoke.py --telemetry` and the agent write to **stderr**:

- `promotion_telemetry`: one JSON line per tool call
  (`event, request_id, order, tool, outcome, error_code, duration_ms`) and one per run
  (`event, request_id, status, error_code, model_requests, tool_calls, duration_ms`).
- `promotion_agent`: a text line per tool call with order, tool, outcome, duration and the
  evidence source ID, plus a run summary.

Logs never contain question or answer text, tool arguments, tool results, figures or
credentials. To keep a local copy:
`mkdir -p logs && .venv/bin/streamlit run app.py --server.address 127.0.0.1 2> logs/app.log`
(`logs/` and `*.log` are git-ignored).
