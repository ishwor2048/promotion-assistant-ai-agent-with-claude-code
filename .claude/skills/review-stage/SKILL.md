---
name: review-stage
description: Read-only review of the current stage's working-tree changes against the stage allowlist, per-file checks and claims made in the stage report. Run manually with /review-stage <stage> <allowlisted paths...>.
disable-model-invocation: true
argument-hint: "<stage-number> <allowlisted-path> [<allowlisted-path> ...]"
allowed-tools: Read, Grep, Glob, Bash(git status:*), Bash(git diff:*), Bash(git ls-files:*), Bash(git check-ignore:*), Bash(git log:*), Bash(.venv/bin/python -m pytest:*)
---

# Review stage (read-only)

Arguments: `$ARGUMENTS` — the stage number followed by the files that stage was authorized
to create or change. If no arguments were given, ask for them and stop.

## Hard rules

- **Do not edit, create, delete, stage or commit anything.** No Write, Edit or NotebookEdit,
  no `git add`, `git commit`, `git stash`, `git checkout`, `git reset` or `git push`.
- **Make no API calls or network requests.** Do not run `smoke.py`, Streamlit, `pip`, `curl`
  or anything that reads `.env`. Never print the contents of `.env` or any secret.
- Report findings only. Fixes happen in a later, separately authorized stage.

## Steps

1. **Inventory.** Run `git status --short --untracked-files=all` and `git diff --stat`.
   List every changed, added and untracked path.
2. **Allowlist.** Compare that list with the allowlisted paths in `$ARGUMENTS`. Flag:
   - any changed or untracked path that is not allowlisted (except paths from earlier stages
     that are unchanged since that stage was reported);
   - any allowlisted path that does not exist;
   - any file that should be ignored (secrets, `.env*` other than `.env.example`, virtual
     environments, caches, logs) but is not: check with `git check-ignore -v <path>`.
3. **Diffs.** Read `git diff` for tracked files and read every untracked allowlisted file in
   full. Run `git diff --check` and look for trailing whitespace in untracked files.
4. **Per-file checks.** For each allowlisted file, record its purpose, key interface,
   validation present, and result. Check it against `SCOPE.md` and `CLAUDE.md`:
   - figures match the scoped fixtures (30000 / 18000 / 26000 / 24000 / 32000, +20% / -40%);
   - read-only scope: no spend changes, approval actions, arbitrary SQL, shell or web access;
   - no secrets, question text, raw tool inputs or tool results in logs or traces;
   - no live or paid call inside tests.
5. **Tests.** Run `.venv/bin/python -m pytest -q` (offline) and record the exact result.
6. **Unsupported claims.** Compare the stage report (if provided in the conversation) with
   what the files and test output actually show. Flag every claim not backed by a file,
   command output or test — for example "tested" with no matching test, a pass count that
   differs from the run, or a check described but not run.

## Output

A table per file (path, purpose, interface, validation, result), then a findings list ranked
most severe first, each with path, line and evidence. End with exactly one line:
`REVIEW: PASS` or `REVIEW: FINDINGS (<count>)`.
