# Rules for agents in this repo

Read `SPEC.md` before any task. If a task and the spec conflict, stop and ask.

## Commands

```
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

All of these must pass before you open a pull request.

## Scope

- One task, one pull request. Do only what the task lists.
- Aim for under 500 changed lines, not counting lock files, fixtures, and reports.
- Do not add runtime dependencies, change data splits, or change success criteria without asking.
- If you are stuck on the same problem after three attempts, stop and report what you tried.

## Data leakage: the most important rule

A prediction may use only what was known before that snap.

- Every feature is computed from a `GameState`. Nothing else reaches the model.
- Never use a column listed as leaking in SPEC.md section 3. In particular, `total_home_score` is the score **after** the play.
- Split by whole season. Never call `train_test_split` on plays.
- Do not tune, select features, or choose thresholds using 2025 or 2026.
- The leakage tests must never be skipped, weakened, or deleted.

## Honest results

- Every metric in a pull request must come from a command in the repo. Include the command.
- Never edit a metric, a target, or a test to make a result pass.
- If the model fails to beat the baseline, say so in the first line of the pull request.

## Code

- Type hints on public functions. Small, pure functions where practical.
- Fix random seeds. The same data and code must give the same metrics.
- Tests run offline, using small fixtures in `tests/fixtures/`. No network calls in tests.
- Cache downloads in `data/`. Never commit `data/`, `models/`, or secrets.
- Set timeouts on network calls and handle failures with a clear message.

## Pull request description

1. What changed and why
2. How to check it, with exact commands
3. Metrics before and after, if the model or data changed
4. Anything uncertain, skipped, or different from the spec
