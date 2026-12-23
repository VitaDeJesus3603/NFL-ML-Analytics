# Devin Tasks

## Setup (you, about 10 minutes)

1. Create a **private** GitHub repo, for example `nfl-score-predictor`.
2. Add `SPEC.md`, `AGENTS.md`, and this file to the root. Put `blueprint.yaml` at `.devin/blueprint.yaml`. Commit to `main`.
3. Give Devin access to that repo only.
4. In Devin, open Settings > Environment > Blueprints, sync the blueprint, and start a build.
5. Write down your starting credit balance.

## How to run the tasks

- Start a **new session for each task**. Merge its pull request before starting the next.
- Paste the block as written.
- Note the credit balance after each task. The caps are budgeting guesses, not Devin estimates.
- At a cap, pause the session and ask for a summary of what's left before spending more.

| Task | Stage | Stage cap | Actual |
|---|---|---|---|
| 1. Data and baseline | 1 | $100 for 1-2 | |
| 2. Model and evaluation | 1 | | |
| 3. Replay engine | 2 | $100 for 3-4 | |
| 4. Dashboard | 2 | | |
| 5. Live feed research | 3 | $100 for 5-6 | |
| 6. Live mode | 3 | | |
| Reserve | | $100 | |

---

## Task 1: Data pipeline and baseline

```
Read SPEC.md and AGENTS.md first. Build the project skeleton, data pipeline, and baseline. Do not train any model.

Do:
1. Set up the uv project on Python 3.12 with the layout in SPEC section 2, plus a GitHub Actions workflow running ruff and pytest.
2. data.py: download play-by-play and schedules with nflreadpy, cache as Parquet in data/, and fail clearly if a needed column is missing.
3. state.py: the GameState model from SPEC section 4, and a function that turns play-by-play rows into GameStates using pre-play scores.
4. baseline.py: the exact formula in SPEC section 5.
5. evaluate.py: margin MAE, total MAE, team score MAE, and Brier, weighted equally by game.
6. CLI: `uv run nflpred download` and `uv run nflpred evaluate --model baseline --season 2024`.

Tests must include:
- Truncation: for several plays, building the GameState from the full game and from the game cut off right after that play's row gives identical results.
- Label scramble: changing home_score, away_score, result, and total does not change any GameState.
- A scoring play's GameState shows the score before the score.
- Home and away are correct when the away team has the ball.

Done when:
- 2024 and 2025 baseline metrics match the SPEC section 5 table within the stated tolerances. Evaluating the baseline on 2025 is allowed here because nothing is tuned.
- CI is green and one pull request is open, with the metrics table and the commands that produced it.

If the numbers don't match, do not adjust the formula. Report the difference and your best explanation.
```

**Before merging:** run the evaluate command yourself and compare it with the spec's table.

---

## Task 2: Model and evaluation report

```
Read SPEC.md and AGENTS.md first. Train the v1 model and write an honest evaluation report.

Do:
1. features.py: build features from GameState only. Start simple: score margin, time remaining, spread and total scaled by time remaining, possession, down, distance, field position, timeouts, rest difference.
2. model.py: the LightGBM models, weighting, and calibration in SPEC section 4, using the season splits exactly as written.
3. Tune on 2024 only, with at most 30 trials. Fix all seeds.
4. predict.py: predict(GameState) -> Prediction, following the output rules in SPEC section 4.
5. Freeze the model, then evaluate it once on 2025.
6. Generate reports/v1.md with:
   - model vs baseline vs nflverse home_wp and vegas_home_wp
   - every measure in SPEC section 6, with 95% intervals bootstrapped by game
   - results by quarter and by score margin
   - calibration plot and table
   - feature importance
   - how often the winner and the predicted score disagree
   - the 10 worst misses, with a short explanation of each

Tests must include:
- The feature list contains no column flagged as leaking in SPEC section 3.
- Season splits do not overlap.
- Training twice gives the same metrics.
- Predicted scores are never below the current score.

Done when `uv run nflpred train` and `uv run nflpred evaluate --model v1 --season 2025` reproduce the report, CI is green, and one pull request is open.

State clearly which required targets were met and missed. If any were missed, do not keep tuning. Report it and suggest up to three next steps.
```

**Before merging:** this is the go / no-go point. Check the splits, the feature list, and the calibration plot yourself. If it doesn't beat the baseline, decide what to try next before paying for the dashboard.

---

## Task 3: Replay engine

```
Read SPEC.md and AGENTS.md first. Build replay mode with no user interface.

Do:
1. sources/base.py: a small interface that yields GameState updates. Replay and live will both use it.
2. sources/replay.py: step through a past game in order, with speed control and jump to quarter.
3. CLI: `uv run nflpred replay <game_id> --speed 60` prints clock, score, predicted final score, winner, and win probability for each play.
4. Handle rows without a normal state (kickoffs, timeouts, quarter breaks) by keeping the last prediction. In overtime, print "Overtime: not modeled".

Tests must include:
- Replay predictions exactly match batch evaluation for the same plays.
- The replay source never exposes later plays or the final score to the predictor.
- One regulation game and one overtime game run from start to finish.

Done when CI is green and one pull request is open, with sample output from one 2025 game.
```

---

## Task 4: Dashboard

```
Read SPEC.md and AGENTS.md first. Build the Streamlit dashboard in SPEC section 7, replay mode only.

Do:
1. app.py, launched with `uv run nflpred app`.
2. Everything in SPEC section 7 except live mode. Show the Live switch as disabled.
3. Charts show only what was known up to the current play. The final score stays hidden until the replay ends.
4. Clear loading, empty, and error states. Readable at laptop width.

Run the app in your browser, replay a full game, and test pause, speed, and jump to quarter. Attach a recording and two screenshots to the pull request.

Done when CI is green, one pull request is open, and the README explains how to install and run everything on a Mac.
```

**Before merging:** replay a game you remember and see whether the predictions feel sensible.

---

## Task 5: Live feed research

```
Read SPEC.md and AGENTS.md first. This is research. Do not build live mode.

Find a source of live NFL game state that can fill GameState: score, clock, quarter, possession, down, distance, field position, timeouts. Pregame spread and total can come from nflverse schedules.

Compare up to four options, including ESPN's public scoreboard endpoint (undocumented; nflverse schedules include an `espn` game id for matching) and at least one documented API with a free or low-cost plan.

For each, report: the fields available and missing, update delay, rate limits, cost, whether its terms allow personal use, and how likely it is to break. Link your sources. Mark anything you could not confirm as unconfirmed.

Do not create accounts, accept terms, or pay for anything.

Done when one pull request adds docs/live-feed.md with a comparison table, a recommendation, and a mapping from the recommended source to every GameState field. Include a small saved sample response if the terms allow it.
```

**Before Task 6:** pick the source yourself. If it needs an API key, add it in Devin's Secrets tab, never in the prompt or repo.

---

## Task 6: Live mode

Replace `<SOURCE>` before pasting.

```
Read SPEC.md, AGENTS.md, and docs/live-feed.md first. Build live mode using <SOURCE>.

Do:
1. sources/live.py using the existing source interface. Poll no faster than every 15 seconds, and slower if the source requires it.
2. Validate every response. On missing or impossible values, keep the last good state and mark it stale.
3. Back off on errors and rate limits. Never crash the dashboard.
4. Handle halftime, reviews that reverse a score, delays, overtime, and final.
5. Turn on the Live switch, with last-update time and the Stale label from SPEC section 7.
6. Log each live prediction to a local file so it can be scored after the game.
7. CLI: `uv run nflpred score-live <game_id>` compares logged predictions with the final result and the baseline.

Tests must use saved sample responses and cover: a normal play, a score reversed by review, missing fields, a timeout, halftime, overtime, and final.

Done when CI is green and one pull request is open. State whether you tested against a real live game or only saved samples.
```

**Afterwards:** run it during a real game, then run `score-live`.

---

## Is Devin worth keeping?

After Task 2, and again at the end, score it on:

- Pull requests merged with little or no rework
- Your review time compared with writing it yourself
- Whether it followed the leakage and honesty rules without reminders
- Credits used per merged pull request
