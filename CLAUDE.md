# CLAUDE.md — Working Rules for the Promotion Decision Agent

The product contract lives in [SCOPE.md](SCOPE.md). This file governs *how* work is done.
If the two ever conflict, stop and ask; do not resolve the conflict silently.

## 1. Stage discipline

Work proceeds in numbered stages. Each stage is authorized by an explicit user prompt
that names the stage and the files it may create or change.

1. **Begin every stage** by running and reporting:
   - `git status --short --untracked-files=all`
   - `git log --oneline -5`
   - A read of the existing contracts: `SCOPE.md`, this file, `.gitignore`,
     `.env.example`, and any interface the stage touches (tool schemas, fixtures, tests).
2. **Work only on the authorized stage and only on the listed files.** Do not create,
   rename, delete or reformat any other file, even to "tidy up".
3. **Stop if scope or access must expand.** If the stage cannot be completed without a
   new file, a new dependency, a new tool, network access, credentials, or a change to
   SCOPE.md, report `BLOCKED` with the reason and the smallest expansion needed. Do not
   proceed on an assumption.
4. **Never invent numbers.** All financial figures come from SCOPE.md fixtures or
   validated custom input. If a figure is missing, stop.

## 2. Actions that require explicit authorization

Each of the following needs a fresh, explicit instruction from the user in the current
stage prompt. Approval for one stage does not carry to the next.

- `git commit`
- `git push`
- Opening a pull request
- Merging any branch
- Deploying anything (including Streamlit Cloud or any hosted service)
- **Any paid call**, including any live Anthropic Messages API request. Tests must run
  offline with stubbed/mocked clients unless a live call is explicitly authorized.

Never read, print, or commit the contents of `.env` or any secret.

## 3. Exit gate (mandatory at the end of every stage)

A stage is not done until this gate is reported in full.

1. **Inspect every new or changed file, including untracked files**
   (`git status --short --untracked-files=all`, `git diff`, and a direct read of each
   untracked file).
2. **For each file, list:**
   - Purpose
   - Key interface (functions, schemas, CLI, config keys, or sections it defines)
   - Validation performed
   - Result
3. **Run the checks that apply:**
   - Stage-specific checks named in the stage prompt
   - Existing offline tests: `python -m pytest -q` (once tests exist)
   - `git diff --check` (and `git diff --cached --check` if anything is staged)
4. **Report** the exact commands run, their results, and any checks still pending
   (with the reason they are pending).
5. **Explain one design choice** made in the stage and why.
6. **End with exactly one verdict line:** `PASS` or `BLOCKED`, followed by
   `STOP — awaiting my next prompt.` Do not begin the next stage.
