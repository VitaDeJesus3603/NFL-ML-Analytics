"""Build the v1 evaluation report: metrics, bootstrap intervals, segments, calibration."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 2025
BINS = 10


def with_errors(df: pl.DataFrame, prefix: str = "") -> pl.DataFrame:
    """Per-row errors for predictions named `{prefix}pred_margin` etc."""
    final_margin = pl.col("final_home") - pl.col("final_away")
    final_total = pl.col("final_home") + pl.col("final_away")
    home_win = pl.when(final_margin > 0).then(1.0).when(final_margin < 0).then(0.0).otherwise(0.5)
    pm, pt = pl.col(f"{prefix}pred_margin"), pl.col(f"{prefix}pred_total")
    return df.with_columns(
        home_win=home_win,
        w=1 / pl.len().over("game_id"),
        **{
            f"{prefix}margin_err": (pm - final_margin).abs(),
            f"{prefix}total_err": (pt - final_total).abs(),
            f"{prefix}team_err": (
                ((pt + pm) / 2 - pl.col("final_home")).abs()
                + ((pt - pm) / 2 - pl.col("final_away")).abs()
            )
            / 2,
        },
    )


def game_sums(df: pl.DataFrame, exprs: dict[str, pl.Expr]) -> pl.DataFrame:
    """Per-game sums of weighted quantities; every game's weights sum to 1."""
    return df.group_by("game_id", maintain_order=True).agg(
        **{k: (v * pl.col("w")).sum() for k, v in exprs.items()}
    )


def calibration_parts(df: pl.DataFrame, p: str) -> dict[str, pl.Expr]:
    b = (pl.col(p) * BINS).floor().clip(0, BINS - 1)
    parts = {}
    for i in range(BINS):
        inside = (b == i).cast(pl.Float64)
        parts[f"n{i}"] = inside
        parts[f"p{i}"] = inside * pl.col(p)
        parts[f"y{i}"] = inside * pl.col("home_win")
    return parts


def calibration_gap(sums: np.ndarray) -> np.ndarray:
    """Mean |predicted - actual| in points across bins, weighted by bin size.

    `sums` has shape (..., 3 * BINS) with columns n, p, y per bin.
    """
    n, p, y = sums[..., 0::3], sums[..., 1::3], sums[..., 2::3]
    with np.errstate(invalid="ignore", divide="ignore"):
        gaps = np.where(n > 0, np.abs(p - y) / np.where(n > 0, n, 1), 0.0)
    return 100 * (gaps * n).sum(-1) / n.sum(-1)


def bootstrap_counts(n_games: int) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n_games, size=(BOOTSTRAP_SAMPLES, n_games))
    counts = np.zeros((BOOTSTRAP_SAMPLES, n_games))
    np.add.at(counts, (np.arange(BOOTSTRAP_SAMPLES)[:, None], idx), 1)
    return counts


def interval(
    stat: Callable[[np.ndarray], np.ndarray], per_game: np.ndarray, counts: np.ndarray
) -> tuple[float, float, float]:
    """Point estimate and 95% bootstrap interval; `stat` maps game-summed columns to a value."""
    point = float(stat(per_game.sum(0)))
    draws = stat(counts @ per_game)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def fmt_ci(v: tuple[float, float, float], digits: int) -> str:
    return f"{v[0]:.{digits}f} ({v[1]:.{digits}f} to {v[2]:.{digits}f})"


def summary(df: pl.DataFrame) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Each SPEC section 6 measure per model, and v1 minus baseline, with 95% intervals.

    `df` holds v1 columns (pred_*, home_win_p, ranges) and `base_*` baseline columns.
    """
    cal = {f"v1_{k}": v for k, v in calibration_parts(df, "home_win_p").items()}
    cal |= {f"base_{k}": v for k, v in calibration_parts(df, "base_home_win_p").items()}
    for name in ("home_wp", "vegas_home_wp"):
        cal |= {f"{name}_{k}": v for k, v in calibration_parts(df, name).items()}
    final_margin = pl.col("final_home") - pl.col("final_away")
    final_total = pl.col("final_home") + pl.col("final_away")
    exprs = {
        "v1_margin": pl.col("margin_err"),
        "v1_total": pl.col("total_err"),
        "v1_team": pl.col("team_err"),
        "base_margin": pl.col("base_margin_err"),
        "base_total": pl.col("base_total_err"),
        "base_team": pl.col("base_team_err"),
        "cover_margin": final_margin.is_between("margin_low", "margin_high").cast(pl.Float64),
        "cover_total": final_total.is_between("total_low", "total_high").cast(pl.Float64),
        **{
            f"{m}_brier": (pl.col(p) - pl.col("home_win")) ** 2
            for m, p in (
                ("v1", "home_win_p"),
                ("base", "base_home_win_p"),
                ("home_wp", "home_wp"),
                ("vegas_home_wp", "vegas_home_wp"),
            )
        },
        **cal,
    }
    sums = game_sums(df, exprs)
    cols = sums.columns[1:]
    per_game = sums.select(cols).to_numpy()
    counts = bootstrap_counts(per_game.shape[0])
    n_games = per_game.shape[0]

    def col(name: str) -> Callable[[np.ndarray], np.ndarray]:
        i = cols.index(name)
        return lambda s: s[..., i] / n_games

    def gap(model: str) -> Callable[[np.ndarray], np.ndarray]:
        idx = [cols.index(f"{model}_{c}{b}") for b in range(BINS) for c in "npy"]
        return lambda s: calibration_gap(s[..., idx])

    def diff(
        a: Callable[[np.ndarray], np.ndarray], b: Callable[[np.ndarray], np.ndarray]
    ) -> Callable[[np.ndarray], np.ndarray]:
        return lambda s: a(s) - b(s)

    rows: dict[str, dict[str, Callable[[np.ndarray], np.ndarray]]] = {
        "Margin MAE": {"v1": col("v1_margin"), "baseline": col("base_margin")},
        "Total MAE": {"v1": col("v1_total"), "baseline": col("base_total")},
        "Team score MAE": {"v1": col("v1_team"), "baseline": col("base_team")},
        "Brier": {
            "v1": col("v1_brier"),
            "baseline": col("base_brier"),
            "home_wp": col("home_wp_brier"),
            "vegas_home_wp": col("vegas_home_wp_brier"),
        },
        "Calibration gap (points)": {
            "v1": gap("v1"),
            "baseline": gap("base"),
            "home_wp": gap("home_wp"),
            "vegas_home_wp": gap("vegas_home_wp"),
        },
        "80% margin range coverage": {"v1": lambda s: 100 * col("cover_margin")(s)},
        "80% total range coverage": {"v1": lambda s: 100 * col("cover_total")(s)},
    }
    out = {}
    for measure, fns in rows.items():
        out[measure] = {m: interval(f, per_game, counts) for m, f in fns.items()}
        if "baseline" in fns:
            out[measure]["v1 - baseline"] = interval(
                diff(fns["v1"], fns["baseline"]), per_game, counts
            )
    return out


def segment_table(df: pl.DataFrame, by: pl.Expr, label: str) -> str:
    seg = (
        df.with_columns(seg=by)
        .group_by("seg")
        .agg(
            rows=pl.len(),
            games=pl.col("game_id").n_unique(),
            share=pl.col("w").sum(),
            **{
                k: (pl.col(c) * pl.col("w")).sum() / pl.col("w").sum()
                for k, c in (
                    ("v1_margin", "margin_err"),
                    ("base_margin", "base_margin_err"),
                    ("v1_total", "total_err"),
                    ("base_total", "base_total_err"),
                )
            },
            v1_brier=((pl.col("home_win_p") - pl.col("home_win")) ** 2 * pl.col("w")).sum()
            / pl.col("w").sum(),
            base_brier=((pl.col("base_home_win_p") - pl.col("home_win")) ** 2 * pl.col("w")).sum()
            / pl.col("w").sum(),
        )
        .sort("seg")
    )
    lines = [
        f"| {label} | Rows | Games | Margin MAE v1 / base | Total MAE v1 / base | Brier v1 / base |",
        "|---|---|---|---|---|---|",
    ]
    for r in seg.iter_rows(named=True):
        lines.append(
            f"| {r['seg']} | {r['rows']:,} | {r['games']} "
            f"| {r['v1_margin']:.2f} / {r['base_margin']:.2f} "
            f"| {r['v1_total']:.2f} / {r['base_total']:.2f} "
            f"| {r['v1_brier']:.4f} / {r['base_brier']:.4f} |"
        )
    return "\n".join(lines)


def margin_bucket() -> pl.Expr:
    m = (pl.col("home_score") - pl.col("away_score")).abs()
    expr = pl.lit("5. 17+")
    for cond, name in reversed(
        [(m == 0, "1. tied"), (m <= 3, "2. 1-3"), (m <= 8, "3. 4-8"), (m <= 16, "4. 9-16")]
    ):
        expr = pl.when(cond).then(pl.lit(name)).otherwise(expr)
    return expr


def calibration_bins(df: pl.DataFrame, p: str) -> pl.DataFrame:
    return (
        df.with_columns(bin=(pl.col(p) * BINS).floor().clip(0, BINS - 1).cast(pl.Int64))
        .group_by("bin")
        .agg(
            rows=pl.len(),
            weight=pl.col("w").sum(),
            predicted=(pl.col(p) * pl.col("w")).sum() / pl.col("w").sum(),
            actual=(pl.col("home_win") * pl.col("w")).sum() / pl.col("w").sum(),
        )
        .sort("bin")
    )


def calibration_table(df: pl.DataFrame) -> str:
    v1, base = calibration_bins(df, "home_win_p"), calibration_bins(df, "base_home_win_p")
    lines = [
        "| Bin | v1 rows | v1 predicted | Actual | Gap | Baseline rows | Baseline predicted | Actual |",
        "|---|---|---|---|---|---|---|---|",
    ]
    base_by_bin = {r["bin"]: r for r in base.iter_rows(named=True)}
    for r in v1.iter_rows(named=True):
        b = base_by_bin.get(
            r["bin"], {"rows": 0, "predicted": float("nan"), "actual": float("nan")}
        )
        lines.append(
            f"| {r['bin'] * 10}-{r['bin'] * 10 + 10}% | {r['rows']:,} | {100 * r['predicted']:.1f}% "
            f"| {100 * r['actual']:.1f}% | {100 * (r['actual'] - r['predicted']):+.1f} "
            f"| {b['rows']:,} | {100 * b['predicted']:.1f}% | {100 * b['actual']:.1f}% |"
        )
    return "\n".join(lines)


def calibration_svg(df: pl.DataFrame) -> str:
    """Reliability diagram: predicted vs actual home win rate per bin."""
    size, pad = 400, 40
    span = size - 2 * pad

    def xy(p: float, a: float) -> str:
        return f"{pad + p * span:.1f},{size - pad - a * span:.1f}"

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            'font-family="sans-serif" font-size="11">'
        ),
        f'<rect width="{size}" height="{size}" fill="white"/>',
        f'<polyline points="{xy(0, 0)} {xy(1, 1)}" stroke="#999" stroke-dasharray="4"/>',
        f'<text x="{size / 2}" y="{size - 8}" text-anchor="middle">Predicted home win %</text>',
        (
            f'<text x="12" y="{size / 2}" transform="rotate(-90 12 {size / 2})" '
            'text-anchor="middle">Actual home win %</text>'
        ),
    ]
    for t in range(0, 101, 20):
        x, y = xy(t / 100, 0).split(",")
        parts.append(f'<text x="{x}" y="{float(y) + 14}" text-anchor="middle">{t}</text>')
        x, y = xy(0, t / 100).split(",")
        parts.append(f'<text x="{float(x) - 4}" y="{float(y) + 4}" text-anchor="end">{t}</text>')
    for i, (p, color, name) in enumerate(
        (("home_win_p", "#1f77b4", "v1"), ("base_home_win_p", "#ff7f0e", "baseline"))
    ):
        bins = calibration_bins(df, p)
        pts = " ".join(xy(r["predicted"], r["actual"]) for r in bins.iter_rows(named=True))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        for r in bins.iter_rows(named=True):
            cx, cy = xy(r["predicted"], r["actual"]).split(",")
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="{color}"/>')
        parts.append(f'<text x="{pad + 8}" y="{pad + 14 * i}" fill="{color}">{name}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def importance_table(importance: dict[str, dict[str, float]]) -> str:
    models = list(importance)
    features = sorted(importance[models[0]], key=lambda f: -importance[models[0]][f])
    lines = [
        "| Feature | " + " | ".join(f"{m} (% gain)" for m in models) + " |",
        "|---|" + "---|" * len(models),
    ]
    for f in features:
        lines.append(f"| {f} | " + " | ".join(f"{importance[m][f]:.1f}" for m in models) + " |")
    return "\n".join(lines)


def describe_miss(r: dict) -> str:
    """One-line, data-driven explanation of a large miss."""
    lead = r["home_score"] - r["away_score"]
    rem_home = int(r["final_home"] - r["home_score"])
    rem_away = int(r["final_away"] - r["away_score"])
    exp_home, exp_away = r["pred_home"] - r["home_score"], r["pred_away"] - r["away_score"]
    leader = r["home_team"] if lead > 0 else r["away_team"]
    state = (
        f"tied {r['home_score']}-{r['away_score']}"
        if lead == 0
        else (f"{leader} led by {abs(lead)}")
    )
    fav = r["home_team"] if r["spread_line"] > 0 else r["away_team"]
    text = (
        f"{state}; {fav} favored by {abs(r['spread_line']):g} pregame. "
        f"Model expected {r['home_team']} +{exp_home:.0f}, {r['away_team']} +{exp_away:.0f} "
        f"from here; actual {r['home_team']} +{rem_home}, {r['away_team']} +{rem_away}"
    )
    if r["overtime"]:
        text += " (including overtime)"
    off_spread = r["final_home"] - r["final_away"] - r["spread_line"]
    return text + f". The final margin was {abs(off_spread):g} points off the pregame spread."


def worst_misses(df: pl.DataFrame, n: int = 10) -> str:
    """Largest final-margin error, one play per game."""
    final_margin = pl.col("final_home") - pl.col("final_away")
    worst = (
        df.with_columns(err=pl.col("pred_margin") - final_margin)
        .sort(pl.col("err").abs(), descending=True)
        .unique("game_id", keep="first", maintain_order=True)
        .head(n)
    )
    lines = [
        "| # | Game | When | Score | Predicted final | Actual final | Home win p | Why |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(worst.iter_rows(named=True), 1):
        clock = r["seconds_remaining"] - 900 * (4 - r["quarter"])
        when = f"Q{r['quarter']} {int(clock) // 60}:{int(clock) % 60:02d}"
        lines.append(
            f"| {i} | {r['away_team']} @ {r['home_team']} ({r['game_id']}) | {when} "
            f"| {r['away_score']}-{r['home_score']} "
            f"| {r['pred_away']:.0f}-{r['pred_home']:.0f} "
            f"| {r['final_away']:.0f}-{r['final_home']:.0f} | {100 * r['home_win_p']:.0f}% "
            f"| {describe_miss(r)} |"
        )
    return "\n".join(lines)


TEST_RUN_HISTORY = """2025 has been evaluated twice for this release. The first run weighted each
game by its season's average rows per game divided by its own row count, so games from different
training seasons counted up to about 4% differently. On that run v1 scored margin MAE 6.73, total
MAE 7.34, team score MAE 5.11, Brier 0.1578, calibration gap 3.09 points, and 80% coverage of
81.8% (margin) and 78.4% (total). Review flagged the weighting. The weights were changed to exactly
1 / rows in game, as SPEC section 4 requires, and the model was retrained with the same 30-trial
tuning on 2024. This report is the second run. Nothing was chosen using 2025."""

TARGETS = {
    "Margin MAE": ("below 6.91", lambda v: v < 6.91, "6.7 or lower", lambda v: v <= 6.7),
    "Total MAE": ("below 7.61", lambda v: v < 7.61, "7.3 or lower", lambda v: v <= 7.3),
    "Brier": ("below 0.1639", lambda v: v < 0.1639, "0.1549 or lower", lambda v: v <= 0.1549),
    "Calibration gap (points)": ("4 or less", lambda v: v <= 4, "2.5 or less", lambda v: v <= 2.5),
    "80% margin range coverage": (
        "76-84%",
        lambda v: 76 <= v <= 84,
        "78-82%",
        lambda v: 78 <= v <= 82,
    ),
    "80% total range coverage": (
        "76-84%",
        lambda v: 76 <= v <= 84,
        "78-82%",
        lambda v: 78 <= v <= 82,
    ),
}
DIGITS = {"Brier": 4}


def targets_table(stats: dict[str, dict[str, tuple[float, float, float]]]) -> str:
    lines = [
        "| Measure | v1 (95% CI) | Required | Met? | Stretch | Met? |",
        "|---|---|---|---|---|---|",
    ]
    for measure, (req, req_ok, stretch, stretch_ok) in TARGETS.items():
        v = stats[measure]["v1"]
        d = DIGITS.get(measure, 2)
        lines.append(
            f"| {measure} | {fmt_ci(v, d)} | {req} | {'met' if req_ok(v[0]) else '**missed**'} "
            f"| {stretch} | {'met' if stretch_ok(v[0]) else 'missed'} |"
        )
    return "\n".join(lines)


def comparison_table(stats: dict[str, dict[str, tuple[float, float, float]]]) -> str:
    models = ("v1", "baseline", "home_wp", "vegas_home_wp", "v1 - baseline")
    lines = ["| Measure | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for measure, by_model in stats.items():
        d = DIGITS.get(measure, 2)
        cells = [fmt_ci(by_model[m], d) if m in by_model else "-" for m in models]
        lines.append(f"| {measure} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def zero_notes(stats: dict[str, dict[str, tuple[float, float, float]]]) -> str:
    notes = []
    for measure, by_model in stats.items():
        if "v1 - baseline" not in by_model:
            continue
        _, lo, hi = by_model["v1 - baseline"]
        verdict = (
            "the interval includes zero, so the difference may be noise"
            if lo <= 0 <= hi
            else ("v1 is better; the interval excludes zero" if hi < 0 else "v1 is worse")
        )
        notes.append(f"- {measure}: {verdict}.")
    return "\n".join(notes)


def report_frame(eval_df: pl.DataFrame, pbp: pl.DataFrame) -> pl.DataFrame:
    """Add errors, weights, outcome, and an overtime flag (for explanations only)."""
    ot_games = pbp.filter(pl.col("qtr") > 4)["game_id"].unique()
    return with_errors(with_errors(eval_df), "base_").with_columns(
        overtime=pl.col("game_id").is_in(ot_games.implode())
    )


def render(df: pl.DataFrame, season: int, meta: dict, importance: dict) -> str:
    stats = summary(df)
    disagree = (df["score_disagrees"].cast(pl.Float64) * df["w"]).sum() / df["w"].sum()
    shown_tie = (df["pred_home"] + 0.5).floor() == (df["pred_away"] + 0.5).floor()
    n_tie = int((df["score_disagrees"] & shown_tie).sum())
    n_flip = int(df["score_disagrees"].sum()) - n_tie
    toss = ((df["winner"] == "Toss-up").cast(pl.Float64) * df["w"]).sum() / df["w"].sum()
    missed = [m for m, t in TARGETS.items() if not t[1](stats[m]["v1"][0])]
    verdict = (
        f"v1 misses {len(missed)} of {len(TARGETS)} required targets on {season}: "
        + ", ".join(missed)
        + "."
        if missed
        else f"v1 meets every required target on {season}."
    )
    quarter = pl.concat_str(pl.lit("Q"), pl.col("quarter"))
    val = meta.get("validation", {})
    configs = meta.get("configs", {})
    sp = meta["splits"]
    history = f"## Test-season runs\n\n{TEST_RUN_HISTORY}\n\n" if season in sp["test"] else ""
    config_lines = "\n".join(
        f"  - {t}: " + ", ".join(f"{k}={v}" for k, v in c.items() if t != "win" or k != "objective")
        for t, c in configs.items()
    )
    return f"""# v1 model evaluation, {season} season

**{verdict}**

Generated by `uv run nflpred train` then `uv run nflpred evaluate --model v1 --season {season}`.
{df.height:,} plays from {df["game_id"].n_unique()} games: regulation snaps with nflverse
`home_wp` present. Every metric weights each game equally (each row gets 1 / rows in game).
95% intervals come from {BOOTSTRAP_SAMPLES:,} bootstrap resamples of whole games
(seed {BOOTSTRAP_SEED}).

{history}## Targets (SPEC section 6)

{targets_table(stats)}

## v1 vs baseline vs nflverse

{comparison_table(stats)}

`home_wp` and `vegas_home_wp` are nflverse model outputs, used only as benchmarks. They give
win probabilities only, so they have no score or range measures. Point measures for v1 use the
final scores after the output rules (scores floored at the current score). The calibration gap
is an average of absolute values, so its bootstrap resamples are biased upward and the point
estimate can sit at or below the lower end of its interval.

{zero_notes(stats)}

## By quarter

{segment_table(df, quarter, "Quarter")}

## By current score margin (absolute)

{segment_table(df, margin_bucket(), "Margin")}

## Calibration

![Calibration plot](v1_calibration.svg)

{calibration_table(df)}

Gap = actual - predicted, in percentage points. Bins with no rows are omitted.

## Feature importance

Share of total split gain in each LightGBM model.

{importance_table(importance)}

## Winner vs predicted score

Outside the 45-55% toss-up band, the displayed predicted score does not show the probability's
winner ahead on {100 * disagree:.2f}% of plays (game-weighted). Of those
{int(df["score_disagrees"].sum()):,} plays, {n_flip:,} show the other team ahead and {n_tie:,}
show a tie after rounding. The app shows the probability's winner and logs a warning in both
cases. {100 * toss:.1f}% of plays show "Toss-up".

## 10 worst misses

Largest error in predicted final margin, one play per game. Scores are away-home.

{worst_misses(df)}

## Training and tuning

- Seasons: train {sp["train"][0]}-{sp["train"][-1]}, calibrate {sp["calibrate"][0]},
  tune {sp["validate"][0]}, test {sp["test"][0]}.
- {len(meta.get("tuning", []))} random-search trials on {sp["validate"][0]} (seed {meta["seed"]}).
  Each trial fits all three models with one setting; each model keeps its best trial's setting.
- {sp["validate"][0]} validation of the frozen model: margin MAE
  {val.get("margin_mae", float("nan")):.2f}, total MAE {val.get("total_mae", float("nan")):.2f},
  Brier {val.get("brier", float("nan")):.4f}.
- Win model: LightGBM binary classifier fit without tied games, then isotonic calibration on
  {sp["calibrate"][0]}.
- Chosen settings:
{config_lines}
"""
