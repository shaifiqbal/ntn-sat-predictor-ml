"""
Turn real satellite pass geometry into machine-learning training data.

The problem we're solving: Week 3's scheduler picked the satellite with
the best link margin RIGHT NOW. But the best satellite right now might
be about to set, forcing an immediate hand-off. We'd rather pick the
satellite that gives the best SUSTAINED link.

So we set up a supervised learning problem:

  FEATURES (what the model can see at decision time, for one satellite
  at one moment):
    - elevation_deg        : how high it is now
    - margin_db            : its link margin now
    - elevation_rate       : is it rising (+) or setting (-)?  deg/step
    - slant_range_km       : how far away now
    - abs_doppler_hz       : magnitude of Doppler shift now

  LABEL (what we want to predict):
    - remaining_seconds    : how much longer this satellite stays above
                             the horizon from this moment

Every feature is something you genuinely know at decision time - the
model is never shown the future. The label is computed from the full
pass afterwards, which is exactly how supervised training data is
meant to be built: known outcomes used to learn a predictor that only
sees present information.
"""

from dataclasses import dataclass


@dataclass
class TrainingRow:
    elevation_deg: float
    margin_db: float
    elevation_rate: float
    slant_range_km: float
    abs_doppler_hz: float
    remaining_seconds: float  # the label

    def features(self) -> list[float]:
        return [
            self.elevation_deg,
            self.margin_db,
            self.elevation_rate,
            self.slant_range_km,
            self.abs_doppler_hz,
        ]


FEATURE_NAMES = [
    "elevation_deg",
    "margin_db",
    "elevation_rate",
    "slant_range_km",
    "abs_doppler_hz",
]


def build_training_rows(
    per_sat_timeline: dict,
    scenario,
    step_seconds: int,
) -> list[TrainingRow]:
    """
    per_sat_timeline: dict of {satellite_name: [VisibleSatellite, ...]}
        where each list is that satellite's samples through one pass,
        in time order. (A satellite only appears while it is visible.)

    scenario: LinkScenario used to compute link margin.

    Returns a flat list of TrainingRow, one per (satellite, timestep).
    """
    from satpredict.link_margin import link_margin_db

    rows = []
    for name, samples in per_sat_timeline.items():
        n = len(samples)
        for i, sample in enumerate(samples):
            # elevation rate: change since previous sample (0 at first sample)
            if i == 0:
                elevation_rate = 0.0
            else:
                elevation_rate = sample.elevation_deg - samples[i - 1].elevation_deg

            # label: how many seconds of visibility remain from here
            remaining_seconds = (n - 1 - i) * step_seconds

            margin = link_margin_db(sample.slant_range_km, scenario)

            rows.append(
                TrainingRow(
                    elevation_deg=sample.elevation_deg,
                    margin_db=round(margin, 3),
                    elevation_rate=round(elevation_rate, 3),
                    slant_range_km=sample.slant_range_km,
                    abs_doppler_hz=abs(sample.doppler_shift_hz),
                    remaining_seconds=float(remaining_seconds),
                )
            )

    return rows
