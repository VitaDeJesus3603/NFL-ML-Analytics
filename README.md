# NFL-ML-Analytics

Live NFL final-score and win-probability predictor. See `SPEC.md` and `AGENTS.md`.

## Usage

```
uv sync
uv run nflpred download                                   # 2010-2026 into data/
uv run nflpred download --season 2024 --season 2025       # selected seasons
uv run nflpred evaluate --model baseline --season 2024
```

## Checks

```
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

## Data credit and license

Play-by-play and schedule data come from [nflverse](https://github.com/nflverse) via
[nflreadpy](https://github.com/nflverse/nflreadpy). As stated in the nflreadpy README
(checked 2026-12-22), most nflverse data, including play-by-play and schedules, is licensed
[CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/); FTN charting data (not used here)
is CC-BY-SA 4.0. nflreadpy itself is MIT licensed.
