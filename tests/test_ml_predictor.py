"""
Tests for Week 4: the ML visibility-duration predictor and the
prediction-driven scheduler.

The tests build real training data from the dense test constellation
(real orbit propagation over Aberdeen), so they exercise the genuine
pipeline: propagate -> group into passes -> extract features -> train
-> predict -> schedule. A fixed random_state keeps results stable.
"""

from skyfield.api import EarthSatellite, load

from satpredict.multi_visibility import build_visibility_timeline
from satpredict.grouping import group_by_satellite_pass
from satpredict.features import build_training_rows, FEATURE_NAMES
from satpredict.model import train_model, predict_remaining_seconds
from satpredict.ml_scheduler import run_ml_scheduler, count_handovers
from satpredict.greedy_scheduler import run_scheduler, find_handover_events
from satpredict.link_margin import STARLINK_KU_DOWNLINK
from tests.sample_dense_tle import DENSE_CONSTELLATION

STEP = 30
LAT, LON, ELEV = 57.1497, -2.0943, 65


def _build_rows_and_timeline(hours=12.0, min_elev=10.0):
    ts = load.timescale()
    sat0 = EarthSatellite(
        DENSE_CONSTELLATION[0][1], DENSE_CONSTELLATION[0][2],
        DENSE_CONSTELLATION[0][0], ts,
    )
    timeline = build_visibility_timeline(
        DENSE_CONSTELLATION, LAT, LON, ELEV,
        min_elevation_deg=min_elev, duration_hours=hours, step_seconds=STEP,
        start_time=sat0.epoch,
    )
    passes = group_by_satellite_pass(timeline, step_seconds=STEP)
    rows = build_training_rows(passes, STARLINK_KU_DOWNLINK, step_seconds=STEP)
    return rows, timeline


def test_pass_grouping_splits_on_time_gaps():
    _, timeline = _build_rows_and_timeline()
    passes = group_by_satellite_pass(timeline, step_seconds=STEP)
    # A single satellite should produce several separate passes over 12h,
    # so there should be more passes than distinct satellites.
    distinct_sats = {name.split("#")[0] for name in passes}
    assert len(passes) > len(distinct_sats)


def test_training_labels_are_bounded_to_pass_length():
    rows, _ = _build_rows_and_timeline()
    # No pass over Aberdeen lasts more than ~15 min; remaining-seconds
    # must never exceed that. (Catches the pass-boundary bug that made
    # an early version predict hours of remaining visibility.)
    assert max(r.remaining_seconds for r in rows) <= 20 * 60


def test_model_beats_naive_baseline():
    rows, _ = _build_rows_and_timeline()
    model = train_model(rows)
    # The whole point: the model must predict remaining visibility more
    # accurately than always guessing the mean.
    assert model.mae_seconds < model.baseline_mae_seconds


def test_elevation_rate_is_most_important_feature():
    rows, _ = _build_rows_and_timeline()
    model = train_model(rows)
    # Physically, whether a satellite is rising or setting should be the
    # strongest predictor of how long it stays visible.
    top_feature = max(model.feature_importances, key=model.feature_importances.get)
    assert top_feature == "elevation_rate"


def test_prediction_is_non_negative():
    rows, _ = _build_rows_and_timeline()
    model = train_model(rows)
    sample = rows[0]
    predicted = predict_remaining_seconds(model, sample)
    assert predicted >= 0


def test_plain_ml_policy_does_not_reduce_handovers():
    # Honest negative result, locked in as a test: the plain
    # "longest remaining wins" policy does NOT beat greedy on hand-offs.
    rows, timeline = _build_rows_and_timeline()
    model = train_model(rows)
    greedy = len(find_handover_events(run_scheduler(timeline, STARLINK_KU_DOWNLINK)))
    ml_plain = count_handovers(
        run_ml_scheduler(timeline, model, STARLINK_KU_DOWNLINK, stick_bonus_s=0.0)
    )
    assert ml_plain >= greedy


def test_hysteresis_reduces_handovers_below_greedy():
    # And the recovery: adding enough hysteresis DOES reduce hand-offs.
    rows, timeline = _build_rows_and_timeline()
    model = train_model(rows)
    greedy = len(find_handover_events(run_scheduler(timeline, STARLINK_KU_DOWNLINK)))
    ml_hyst = count_handovers(
        run_ml_scheduler(timeline, model, STARLINK_KU_DOWNLINK, stick_bonus_s=180.0)
    )
    assert ml_hyst < greedy
