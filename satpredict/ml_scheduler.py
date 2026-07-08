"""
The ML-driven scheduler.

Week 3's scheduler picked the satellite with the best link margin RIGHT
NOW. This one uses the trained model to pick the satellite predicted to
stay usable LONGEST from this moment, so long as its margin clears a
minimum usable threshold - the "smart" choice that avoids picking a
satellite that's about to set.

This directly contrasts the two strategies so the value of the model
can be measured, not just asserted: we can count how many fewer
hand-offs the ML scheduler causes compared to the greedy one.
"""

from dataclasses import dataclass

from satpredict.features import TrainingRow
from satpredict.link_margin import link_margin_db, LinkScenario
from satpredict.model import TrainedModel, predict_remaining_seconds


@dataclass
class MLDecision:
    time_utc: str
    chosen_satellite: str | None
    predicted_remaining_s: float | None
    margin_db: float | None


def _row_from_visible(vsat, prev_elevation, scenario) -> TrainingRow:
    elevation_rate = 0.0 if prev_elevation is None else vsat.elevation_deg - prev_elevation
    margin = link_margin_db(vsat.slant_range_km, scenario)
    return TrainingRow(
        elevation_deg=vsat.elevation_deg,
        margin_db=margin,
        elevation_rate=elevation_rate,
        slant_range_km=vsat.slant_range_km,
        abs_doppler_hz=abs(vsat.doppler_shift_hz),
        remaining_seconds=0.0,  # unused at prediction time
    )


def run_ml_scheduler(
    timeline: list[tuple],
    model: TrainedModel,
    scenario: LinkScenario,
    min_usable_margin_db: float = 3.0,
    stick_bonus_s: float = 0.0,
) -> list[MLDecision]:
    """
    At each moment, among satellites whose margin clears
    min_usable_margin_db, pick the one the model predicts will stay
    visible longest.

    stick_bonus_s adds hysteresis: the currently-chosen satellite is
    kept unless a rival's predicted remaining visibility beats it by
    more than stick_bonus_s. With stick_bonus_s=0 this is the plain
    "longest remaining wins" policy. A larger value makes the scheduler
    "stickier" and reduces unnecessary hand-offs - testing showed the
    plain policy alone does NOT reduce hand-offs versus a greedy
    best-margin scheduler, but adding enough hysteresis does.

    Needs each satellite's previous elevation to compute elevation_rate,
    so it tracks that across steps.
    """
    prev_elevation = {}  # satellite name -> last elevation seen
    current_choice = None
    decisions = []

    for time_iso, visible_sats in timeline:
        usable = []
        for vsat in visible_sats:
            margin = link_margin_db(vsat.slant_range_km, scenario)
            if margin < min_usable_margin_db:
                prev_elevation[vsat.name] = vsat.elevation_deg
                continue
            row = _row_from_visible(vsat, prev_elevation.get(vsat.name), scenario)
            predicted = predict_remaining_seconds(model, row)
            usable.append((vsat, predicted, margin))
            prev_elevation[vsat.name] = vsat.elevation_deg

        if not usable:
            decisions.append(MLDecision(time_iso, None, None, None))
            continue

        best_vsat, best_pred, best_margin = max(usable, key=lambda u: (u[1], u[2]))

        # Hysteresis: keep the current satellite if it is still usable and
        # the best rival doesn't beat it by more than stick_bonus_s.
        current_entry = next((u for u in usable if u[0].name == current_choice), None)
        if current_entry is not None and best_pred - current_entry[1] < stick_bonus_s:
            chosen_vsat, chosen_pred, chosen_margin = current_entry
        else:
            chosen_vsat, chosen_pred, chosen_margin = best_vsat, best_pred, best_margin

        current_choice = chosen_vsat.name
        decisions.append(
            MLDecision(
                time_utc=time_iso,
                chosen_satellite=chosen_vsat.name,
                predicted_remaining_s=round(chosen_pred, 1),
                margin_db=round(chosen_margin, 2),
            )
        )

    return decisions


def count_handovers(decisions) -> int:
    """Count how many times the chosen satellite changes (ignoring gaps)."""
    events = 0
    previous = None
    for d in decisions:
        chosen = d.chosen_satellite
        if chosen is None:
            continue
        if previous is not None and chosen != previous:
            events += 1
        previous = chosen
    return events
