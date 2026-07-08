"""
Turn a flat visibility timeline (from multi_visibility.build_visibility_timeline)
into per-satellite PASS tracks suitable for building training data.

The multi_visibility timeline is a list of (time, [visible sats]) at each
step. For training we want the opposite view: for each satellite, the
ordered list of its samples DURING A SINGLE PASS. A satellite is visible
for a few minutes, sets, then rises again hours later - those are separate
passes and must not be joined, or the "remaining visibility time" label
would be computed across a multi-hour gap and be completely wrong.
"""

from collections import defaultdict
from datetime import datetime


def _parse_iso(t: str) -> datetime:
    # Skyfield's utc_iso() returns e.g. '2024-04-09T00:55:11Z'
    return datetime.fromisoformat(t.replace("Z", "+00:00"))


def group_by_satellite_pass(timeline: list[tuple], step_seconds: int) -> dict:
    """
    timeline: output of build_visibility_timeline -
              list of (time_iso, [VisibleSatellite, ...]).

    Returns {pass_id: [VisibleSatellite, ...]} in time order, where each
    pass_id is unique per (satellite, contiguous appearance). A gap longer
    than 3x the sample step is treated as the boundary between two passes.
    """
    # First collect each satellite's (time, sample) pairs in order
    per_sat = defaultdict(list)
    for time_iso, visible_sats in timeline:
        for vsat in visible_sats:
            per_sat[vsat.name].append((_parse_iso(time_iso), vsat))

    # Then split each satellite's stream into separate passes on time gaps
    gap_threshold_s = step_seconds * 3
    passes = {}
    for name, entries in per_sat.items():
        entries.sort(key=lambda e: e[0])
        pass_index = 0
        current = [entries[0][1]]
        for prev, curr in zip(entries, entries[1:]):
            gap = (curr[0] - prev[0]).total_seconds()
            if gap > gap_threshold_s:
                passes[f"{name}#pass{pass_index}"] = current
                pass_index += 1
                current = [curr[1]]
            else:
                current.append(curr[1])
        passes[f"{name}#pass{pass_index}"] = current

    return passes

