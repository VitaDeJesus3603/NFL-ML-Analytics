# NFL Live Score Predictor: Spec

## 1. Goal

Given the state of an NFL game at any moment, predict:

1. the final score for each team
2. who wins
3. how confident the prediction is (win probability, plus an 80% range for margin and total)

It must work in two modes that share the same code: **replay** (step through a past game) and **live** (a game in progress).

This is a personal project for one user on a Mac. It is not a betting tool.

### Out of scope for v1

- Using which players are on the field. nflverse participation data covers 2016-2025 and has no 2026 file, so it can't feed a live model.
- Deep learning, user accounts, cloud hosting, mobile apps, betting features
- Modeling overtime (see section 4)

## 2. Stack

Python 3.12, `uv`, `polars`, `nflreadpy`, `lightgbm`, `scikit-learn`, `pydantic`, `typer`, `streamlit`, `pytest`, `ruff`.
Ask before adding any other runtime dependency.

```
src/nflpred/
  data.py        download, cache, validate
  state.py       GameState model; the only input the predictor accepts
  features.py    GameState -> feature row
  baseline.py    clock-decay baseline
  model.py       train, calibrate, save, load
  evaluate.py    metrics and report
  predict.py     predict(GameState) -> Prediction
  sources/       replay.py, live.py; both yield GameState
  app.py         Streamlit dashboard
  cli.py
tests/
reports/         generated evaluation reports (committed)
data/, models/   git-ignored
```

## 3. Data

Source: nflverse through `nflreadpy`. Checked on 2026-12-22 with version 0.2.0:

| Call | Result |
|---|---|
| `load_pbp([2025])` | 48,771 rows, 372 columns, 285 games (272 regular season, 13 postseason) |
| `load_pbp([2026])` | in-progress season, through week 15 |
| `load_schedules()` | 1999-2026, includes `spread_line`, `total_line`, rest days, starting QBs, and an `espn` game id |

Credit nflverse in the README and confirm its current data license there.

### Columns that leak or mislead

Read this before writing any feature.

| Column | Problem |
|---|---|
| `home_score`, `away_score`, `result`, `total` | **Final** results. Labels only, never features. |
| `total_home_score`, `total_away_score` | Score **after** the play. Do not use as pre-play state. |
| `posteam_score`, `defteam_score` | Score **before** the play. Use these, mapped to home/away through `posteam`. |
| `*_post`, `epa`, `wpa`, `desc`, `series_result`, `fixed_drive_result` | Describe the outcome of the play or drive. Not features for that play. |
| `wp`, `home_wp`, `vegas_home_wp`, `ep` | nflverse model outputs, unavailable live. Benchmarks only, never features. |
| `spread_line` | Positive means the **home** team is favored. Known before kickoff, so allowed. |
| `down`, `posteam` | Null on kickoffs, timeouts, and quarter breaks. |

## 4. Prediction problem

**One row** = the state just before a snap: regulation only (`qtr <= 4`) with `posteam`, `down`, and `game_seconds_remaining` present.

**`GameState` fields:** game id, season, week, home and away team, quarter, seconds remaining, home and away score, possession, down, distance, `yardline_100`, timeouts remaining for each team, pregame spread and total, neutral site, home and away rest days, postseason flag.

**Targets**

- `remaining_margin` = final home margin - current home margin
- `remaining_total` = final total - current total
- `home_win` = 1, 0, or 0.5 for a tie

Predict what remains, then add the current score. The final result includes overtime points, but no overtime plays are used as rows. In overtime the app shows "Overtime: not modeled" rather than a prediction.

**Models**

- LightGBM regression for `remaining_margin` and `remaining_total`
- LightGBM quantile models (10th and 90th percentile) for each, giving 80% ranges
- LightGBM classifier for home win, calibrated on the calibration season. Drop tied games when fitting it.

**Weighting:** weight each row by 1 / (rows in that game), so every game counts equally in training and in metrics.

**Output rules**

- Home score = (total + margin) / 2; away score = (total - margin) / 2. Round for display only.
- Neither displayed score may be below that team's current score.
- Show "Toss-up" when home win probability is between 45% and 55%.
- If the winner and the predicted score disagree outside that band, show the probability's winner and log a warning. Report how often this happens.

### Splits, by whole season

| Use | Seasons |
|---|---|
| Train | 2010-2022 |
| Calibrate | 2023 |
| Validate and tune | 2024 |
| Test | 2025, evaluated once per release, never tuned on |
| Live check | 2026 |

Never split by random play. Plays from one game are nearly duplicates, so a random split gives falsely good results.

## 5. Baseline to beat

```
f            = game_seconds_remaining / 3600
final_margin = current_home_margin + spread_line * f
final_total  = current_total + total_line * f
home_win_p   = NormalCDF(final_margin / (13.12 * sqrt(max(f, 1/3600))))
```

13.12 is the standard deviation of (result - spread_line) over 2010-2023.

Measured with the row definition above, also requiring `home_wp` to be present, weighted equally by game:

| Season | Rows | Margin MAE | Total MAE | Team score MAE | Brier | nflverse `home_wp` Brier | nflverse `vegas_home_wp` Brier |
|---|---|---|---|---|---|---|---|
| 2024 | 41,283 | 7.02 | 7.34 | 5.14 | 0.1447 | 0.1565 | 0.1361 |
| 2025 | 40,516 | 6.91 | 7.61 | 5.24 | 0.1639 | 0.1688 | 0.1549 |

MAE is average error in points. Brier is squared error of the win probability. Lower is better for both.

Reproduce these to within 0.02 (MAE) and 0.0005 (Brier) **before** training anything. If they don't match, stop and find out why: either the pipeline differs or nflverse revised its data.

## 6. Success criteria

On the 2025 test season:

| Measure | Required | Stretch |
|---|---|---|
| Margin MAE | below 6.91 | 6.7 or lower |
| Total MAE | below 7.61 | 7.3 or lower |
| Brier | below 0.1639 | 0.1549 or lower |
| Calibration | mean gap of 4 points or less across 10 probability bins, weighted by bin size | 2.5 points or less |
| 80% ranges | contain the truth 76-84% of the time | 78-82% |

Report a 95% confidence interval on each improvement over the baseline, bootstrapped by **game**, not by play. One season is only 285 games, so small gains may be noise. Say so when an interval includes zero.

**Missing a target is an acceptable result. Hiding it is not.** Report the real numbers and stop.

Be suspicious of a Brier score below 0.14 or a margin MAE below 6.0 on 2025. Look for leakage before reporting it.

## 7. App

One Streamlit page:

- Game picker and a Replay / Live switch
- Current state: score, clock, possession, down and distance
- Prediction: final score, winner, win probability, 80% ranges
- Chart of home win probability over the game
- Chart of predicted margin with its 80% range
- Replay controls: play, pause, speed, jump to quarter
- Live mode: time of last update, with a clear "Stale" label after 90 seconds without new data

## 8. Later ideas

Starting QB and injury features, team strength ratings built from earlier weeks, and on-field player features if a live source is ever found.
