"""Train, calibrate, save, and load the v1 LightGBM models (SPEC section 4)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

from nflpred import data
from nflpred.evaluate import labels, weighted_metrics
from nflpred.features import FEATURES, feature_frame
from nflpred.state import state_frame

SPLITS: dict[str, tuple[int, ...]] = {
    "train": tuple(range(2010, 2023)),
    "calibrate": (2023,),
    "validate": (2024,),
    "test": (2025,),
}
SEED = 42
NUM_THREADS = 4
MAX_TRIALS = 30
QUANTILES = {"q10": 0.1, "q90": 0.9}
MODEL_DIR = Path("models") / "v1"

SEARCH_SPACE: dict[str, list[Any]] = {
    "objective": ["regression", "regression_l1", "huber"],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "num_boost_round": [200, 400, 800],
    "num_leaves": [15, 31, 63, 127],
    "min_data_in_leaf": [100, 300, 1000, 3000],
    "feature_fraction": [0.7, 0.85, 1.0],
    "lambda_l2": [0.0, 1.0, 10.0],
}


def add_targets(states: pl.DataFrame, game_labels: pl.DataFrame) -> pl.DataFrame:
    """Attach targets and per-row weights of 1 / rows in game, so every game sums to 1."""
    final_margin = pl.col("final_home") - pl.col("final_away")
    return states.join(game_labels, on="game_id", how="left", maintain_order="left").with_columns(
        remaining_margin=final_margin - (pl.col("home_score") - pl.col("away_score")),
        remaining_total=pl.col("final_home")
        + pl.col("final_away")
        - (pl.col("home_score") + pl.col("away_score")),
        home_win=pl.when(final_margin > 0)
        .then(1.0)
        .when(final_margin < 0)
        .then(0.0)
        .otherwise(0.5),
        weight=1 / pl.len().over("game_id"),
    )


def load_frame(seasons: Iterable[int], data_dir: Path = data.DATA_DIR) -> pl.DataFrame:
    schedules = data.load_schedules(data_dir)
    frames = []
    for season in seasons:
        pbp = data.load_pbp(season, data_dir)
        frames.append(add_targets(state_frame(pbp, schedules), labels(pbp)))
    return pl.concat(frames)


def lgb_params(config: dict[str, Any], objective: str, **extra: Any) -> dict[str, Any]:
    keys = ("learning_rate", "num_leaves", "min_data_in_leaf", "feature_fraction", "lambda_l2")
    return {
        **{k: config[k] for k in keys},
        "objective": objective,
        "seed": SEED,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": NUM_THREADS,
        "verbosity": -1,
        **extra,
    }


def fit_booster(
    df: pl.DataFrame, target: str, config: dict[str, Any], objective: str, **extra: Any
) -> lgb.Booster:
    """Weights are rescaled to mean 1 (same ratio for every row) to keep LightGBM's
    hessian-based leaf limits on their usual scale."""
    weight = df["weight"].to_numpy()
    dataset = lgb.Dataset(
        feature_frame(df).to_numpy(),
        label=df[target].to_numpy(),
        weight=weight / weight.mean(),
        feature_name=list(FEATURES),
    )
    params = lgb_params(config, objective, **extra)
    return lgb.train(params, dataset, num_boost_round=config["num_boost_round"])


@dataclass(frozen=True)
class Calibrator:
    """Isotonic map from raw to calibrated probability, stored as interpolation points."""

    x: tuple[float, ...]
    y: tuple[float, ...]

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return np.interp(p, self.x, self.y)


def fit_calibrator(raw: np.ndarray, outcome: np.ndarray, weight: np.ndarray) -> Calibrator:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(raw, outcome, sample_weight=weight)
    return Calibrator(tuple(map(float, iso.X_thresholds_)), tuple(map(float, iso.y_thresholds_)))


@dataclass
class V1Model:
    boosters: dict[str, lgb.Booster]
    calibrator: Calibrator
    meta: dict[str, Any] = field(default_factory=dict)

    def raw_predict(self, states: pl.DataFrame) -> pl.DataFrame:
        """Remaining margin/total, their 10th/90th percentiles, and calibrated home win p."""
        x = feature_frame(states).to_numpy()
        out = {name: booster.predict(x) for name, booster in self.boosters.items()}
        cols = {
            "rem_margin": out["margin"],
            "rem_total": out["total"],
            "home_win_p": self.calibrator(out["win"]),
        }
        for name in ("margin_q10", "margin_q90", "total_q10", "total_q90"):
            cols[name] = out.get(name, np.full(len(x), np.nan))
        return pl.DataFrame(cols)

    def save(self, path: Path = MODEL_DIR) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for name, booster in self.boosters.items():
            booster.save_model(path / f"{name}.txt")
        calib = {"x": self.calibrator.x, "y": self.calibrator.y}
        (path / "calibration.json").write_text(json.dumps(calib))
        (path / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, path: Path = MODEL_DIR) -> V1Model:
        if not (path / "meta.json").exists():
            raise FileNotFoundError(f"No model in {path}. Run `uv run nflpred train` first.")
        meta = json.loads((path / "meta.json").read_text())
        boosters = {n: lgb.Booster(model_file=path / f"{n}.txt") for n in meta["boosters"]}
        calib = json.loads((path / "calibration.json").read_text())
        return cls(boosters, Calibrator(tuple(calib["x"]), tuple(calib["y"])), meta)


def gain_share(booster: lgb.Booster) -> dict[str, float]:
    gain = booster.feature_importance("gain")
    return dict(zip(booster.feature_name(), 100 * gain / gain.sum(), strict=True))


def fit_v1(
    train: pl.DataFrame,
    calibrate: pl.DataFrame,
    configs: dict[str, dict[str, Any]],
    quantiles: bool = True,
) -> V1Model:
    """Fit point, quantile, and win models on `train`; calibrate the win model on `calibrate`.

    Tied games are dropped when fitting and calibrating the win model.
    """
    boosters = {}
    for target in ("margin", "total"):
        cfg = configs[target]
        boosters[target] = fit_booster(train, f"remaining_{target}", cfg, cfg["objective"])
        if quantiles:
            for name, alpha in QUANTILES.items():
                boosters[f"{target}_{name}"] = fit_booster(
                    train, f"remaining_{target}", cfg, "quantile", alpha=alpha
                )
    decided = pl.col("home_win") != 0.5
    boosters["win"] = fit_booster(train.filter(decided), "home_win", configs["win"], "binary")
    cal = calibrate.filter(decided)
    raw = boosters["win"].predict(feature_frame(cal).to_numpy())
    calibrator = fit_calibrator(raw, cal["home_win"].to_numpy(), cal["weight"].to_numpy())
    return V1Model(boosters, calibrator, {"boosters": list(boosters)})


def sample_configs(n: int, seed: int = SEED) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return [{k: v[int(rng.integers(len(v)))] for k, v in SEARCH_SPACE.items()} for _ in range(n)]


def validation_metrics(model: V1Model, valid: pl.DataFrame) -> dict[str, float]:
    """Unclipped point predictions scored with the game-weighted metrics."""
    raw = model.raw_predict(valid)
    df = valid.select(
        "game_id",
        "final_home",
        "final_away",
        pred_margin=pl.col("home_score") - pl.col("away_score") + raw["rem_margin"],
        pred_total=pl.col("home_score") + pl.col("away_score") + raw["rem_total"],
        home_win_p=raw["home_win_p"],
    )
    return weighted_metrics(df)


def tune(
    train: pl.DataFrame, calibrate: pl.DataFrame, valid: pl.DataFrame, trials: int = MAX_TRIALS
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Random search. Each trial fits margin, total, and win models with one config.

    The best config for each target is chosen separately by its validation metric.
    """
    if not 1 <= trials <= MAX_TRIALS:
        raise ValueError(f"trials must be between 1 and {MAX_TRIALS}")
    log = []
    for i, cfg in enumerate(sample_configs(trials)):
        model = fit_v1(train, calibrate, {"margin": cfg, "total": cfg, "win": cfg}, False)
        log.append({"trial": i, **cfg, **validation_metrics(model, valid)})
    pick = {"margin": "margin_mae", "total": "total_mae", "win": "brier"}
    best = {t: min(log, key=lambda r, m=m: r[m]) for t, m in pick.items()}
    configs = {t: {k: r[k] for k in SEARCH_SPACE} for t, r in best.items()}
    return configs, log


def train(
    data_dir: Path = data.DATA_DIR, model_dir: Path = MODEL_DIR, trials: int = MAX_TRIALS
) -> V1Model:
    train_df = load_frame(SPLITS["train"], data_dir)
    calib_df = load_frame(SPLITS["calibrate"], data_dir)
    valid_df = load_frame(SPLITS["validate"], data_dir)
    configs, log = tune(train_df, calib_df, valid_df, trials)
    model = fit_v1(train_df, calib_df, configs)
    model.meta.update(
        {
            "splits": SPLITS,
            "seed": SEED,
            "features": list(FEATURES),
            "configs": configs,
            "tuning": log,
            "validation": validation_metrics(model, valid_df),
            "lightgbm": lgb.__version__,
            "train_rows": train_df.height,
            "train_games": train_df["game_id"].n_unique(),
        }
    )
    model.save(model_dir)
    return model
