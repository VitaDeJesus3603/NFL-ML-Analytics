import polars as pl
import pytest

from nflpred.data import MissingColumnsError
from nflpred.state import game_states

GAME = "2024_01_BAL_KC"  # BAL at KC
OT_GAME = "2024_17_DEN_CIN"
CHALLENGE_GAME = "2024_02_CHI_HOU"


def test_rows_are_regulation_snaps_only(pbp, schedules):
    states = game_states(pbp, schedules)
    assert states
    assert all(s.quarter <= 4 for s in states)
    assert {s.game_id for s in states} == {GAME, OT_GAME, CHALLENGE_GAME}
    assert pbp.filter(pl.col("qtr") == 5).height > 0


def test_truncation_gives_identical_states(pbp, schedules):
    full = {(s.game_id, s.play_id): s for s in game_states(pbp, schedules)}
    for game_id in (GAME, OT_GAME):
        game = pbp.filter(pl.col("game_id") == game_id).with_row_index("row")
        keys = [k for k in full if k[0] == game_id]
        checked = keys[:: max(1, len(keys) // 12)] + [keys[-1]]
        for _, play_id in checked:
            row = game.filter(pl.col("play_id") == play_id)["row"].item()
            truncated = game.filter(pl.col("row") <= row).drop("row")
            last = game_states(truncated, schedules)[-1]
            assert last.play_id == play_id
            assert last == full[(game_id, play_id)]


def test_label_scramble_does_not_change_states(pbp, schedules):
    before = game_states(pbp, schedules)
    scrambled = pbp.with_columns(
        home_score=pl.col("home_score") + 17,
        away_score=pl.col("away_score") * 3 + 1,
        result=-pl.col("result") + 5,
        total=pl.col("total") * 2,
        total_home_score=pl.col("total_home_score") + 99,
        total_away_score=pl.col("total_away_score") - 42,
        home_wp=1 - pl.col("home_wp"),
        vegas_home_wp=1 - pl.col("vegas_home_wp"),
    )
    schedules_with_labels = schedules.with_columns(
        home_score=pl.lit(70), away_score=pl.lit(0), result=pl.lit(70), total=pl.lit(70)
    )
    assert game_states(scrambled, schedules_with_labels) == before


def test_scoring_play_shows_score_before_the_score(pbp, schedules):
    # Play 391: BAL (away) touchdown, first score of the game.
    play = pbp.filter((pl.col("game_id") == GAME) & (pl.col("play_id") == 391)).row(0, named=True)
    assert play["total_away_score"] == 6
    state = next(s for s in game_states(pbp, schedules) if s.play_id == 391 and s.game_id == GAME)
    assert (state.home_score, state.away_score) == (0, 0)

    scoring = pbp.filter(
        (pl.col("total_home_score") + pl.col("total_away_score"))
        > (pl.col("posteam_score") + pl.col("defteam_score"))
    )
    states = {(s.game_id, s.play_id): s for s in game_states(pbp, schedules)}
    for row in scoring.iter_rows(named=True):
        s = states.get((row["game_id"], int(row["play_id"])))
        if s is not None:
            assert s.score_total == row["posteam_score"] + row["defteam_score"]
            assert (s.home_score, s.away_score) != (
                row["total_home_score"],
                row["total_away_score"],
            )


def test_home_and_away_when_away_team_has_ball(pbp, schedules):
    states = [s for s in game_states(pbp, schedules) if s.game_id == GAME]
    assert all((s.home_team, s.away_team) == ("KC", "BAL") for s in states)
    away_ball = [s for s in states if s.posteam == "BAL"]
    assert away_ball
    rows = pbp.filter(pl.col("game_id") == GAME)
    for s in away_ball:
        row = rows.filter(pl.col("play_id") == s.play_id).row(0, named=True)
        assert s.away_score == row["posteam_score"]
        assert s.home_score == row["defteam_score"]
        assert s.home_margin == row["defteam_score"] - row["posteam_score"]
    # Make sure the check covers states where the two scores differ.
    assert any(s.home_score != s.away_score for s in away_ball)


def test_pregame_fields_come_from_schedule(pbp, schedules):
    s = game_states(pbp, schedules)[0]
    sched = schedules.filter(pl.col("game_id") == s.game_id).row(0, named=True)
    assert s.spread_line == sched["spread_line"]
    assert s.total_line == sched["total_line"]
    assert s.home_rest == sched["home_rest"]
    assert s.neutral_site is False
    assert s.postseason is False


def test_missing_column_fails_clearly(pbp, schedules):
    with pytest.raises(MissingColumnsError, match="posteam_score"):
        game_states(pbp.drop("posteam_score"), schedules)


def test_timeouts_are_pre_play(pbp, schedules):
    # Each snap's timeouts equal the previous row's (post-play) counts, except at the 2nd-half reset.
    ordered = pbp.with_row_index("row").with_columns(
        prev_home=pl.col("home_timeouts_remaining").shift(1).over("game_id"),
        prev_away=pl.col("away_timeouts_remaining").shift(1).over("game_id"),
        prev_qtr=pl.col("qtr").shift(1).over("game_id"),
    )
    prev = {
        (r["game_id"], int(r["play_id"])): r
        for r in ordered.filter(~((pl.col("qtr") == 3) & (pl.col("prev_qtr") == 2))).iter_rows(
            named=True
        )
    }
    states = game_states(pbp, schedules)
    checked = [
        s
        for s in states
        if (s.game_id, s.play_id) in prev and prev[(s.game_id, s.play_id)]["prev_home"] is not None
    ]
    assert len(checked) > 100
    for s in checked:
        r = prev[(s.game_id, s.play_id)]
        assert (s.home_timeouts, s.away_timeouts) == (r["prev_home"], r["prev_away"])
    charged = pbp.filter(
        (pl.col("game_id") == CHALLENGE_GAME)
        & (pl.col("timeout") == 1)
        & pl.col("down").is_not_null()
    )
    assert charged.height > 0
