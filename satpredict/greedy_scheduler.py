"""
Simple rule-based satellite scheduler.

At each moment in the visibility timeline (from multi_visibility.py),
this picks the satellite with the BEST link margin to serve the link,
and detects when that choice changes from one time step to the next -
a hand-off event.

This is deliberately simple: the rule is "always pick the highest
margin". A more advanced version could add hysteresis (don't switch
for a tiny, momentary improvement) or minimum dwell time (don't switch
more than once every N seconds). Both are natural extensions, noted
here rather than implemented, to keep this version easy to verify.
"""

from dataclasses import dataclass

from satpredict.link_margin import link_margin_db, LinkScenario


@dataclass
class ScheduleDecision:
    time_utc: str
    chosen_satellite: str | None
    margin_db: float | None
    num_visible: int


def run_scheduler(
    timeline: list[tuple],
    scenario: LinkScenario,
) -> list[ScheduleDecision]:
    """
    timeline: output of multi_visibility.build_visibility_timeline().

    Returns one ScheduleDecision per time step. chosen_satellite is
    None if nothing was visible at that moment.
    """
    decisions = []
    for time_iso, visible_sats in timeline:
        if not visible_sats:
            decisions.append(ScheduleDecision(time_iso, None, None, 0))
            continue

        best = max(
            visible_sats,
            key=lambda v: link_margin_db(v.slant_range_km, scenario),
        )
        best_margin = link_margin_db(best.slant_range_km, scenario)

        decisions.append(
            ScheduleDecision(
                time_utc=time_iso,
                chosen_satellite=best.name,
                margin_db=round(best_margin, 2),
                num_visible=len(visible_sats),
            )
        )

    return decisions


def find_handover_events(decisions: list[ScheduleDecision]) -> list[tuple]:
    """
    Scan the schedule and return a list of (time_utc, from_satellite,
    to_satellite) for every point the chosen satellite changes.
    """
    events = []
    previous = None
    for decision in decisions:
        if decision.chosen_satellite is None:
            continue
        if previous is not None and decision.chosen_satellite != previous:
            events.append((decision.time_utc, previous, decision.chosen_satellite))
        previous = decision.chosen_satellite
    return events
