# NFL-ML-Analytics

Live NFL final-score and win-probability predictor. See `SPEC.md` and `AGENTS.md`.

## Install on a Mac

```sh
brew install uv libomp
git clone https://github.com/VitaDeJesus3603/NFL-ML-Analytics.git
cd NFL-ML-Analytics
uv sync
```

`libomp` is required by LightGBM. If you don't use Homebrew for `uv`, see the
[uv installer instructions](https://docs.astral.sh/uv/getting-started/installation/).

## Replay a game

```sh
uv run nflpred download --season 2025
uv run nflpred app
```

Open <http://localhost:8501> if the browser doesn't open automatically. Pick a game
and click **Play**. Use **Pause**, **Speed**, or the quarter buttons to navigate.
The dashboard defaults to v1 if it's saved locally; otherwise it uses the baseline.
Live mode is not yet available.

To replay in your terminal instead:

```sh
uv run nflpred replay 2025_01_ARI_NO --model baseline --speed 60
```

## Train and evaluate

```sh
uv run nflpred download                                   # 2010–2026 into data/
uv run nflpred evaluate --model baseline --season 2024
uv run nflpred train                                      # saves models/v1/
uv run nflpred evaluate --model v1 --season 2025           # release evaluation only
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
