"""
Compute which satellites are visible over a ground station across a
time window, sampled at regular intervals.

This extends Week 2's single-pass geometry (passpredict.pass_geometry)
to handle SEVERAL satellites at once, which is what a real hand-off /
scheduling decision needs: at any given moment, which satellites are
actually in view, and what does each one's link look like?
"""

from dataclasses import dataclass
from datetime import timedelta

from skyfield.api import EarthSatellite, Topos, load

SPEED_OF_LIGHT_KM_S = 299_792.458


@dataclass
class VisibleSatellite:
    name: str
    elevation_deg: float
    azimuth_deg: float
    slant_range_km: float
    doppler_shift_hz: float


def build_visibility_timeline(
    satellites: list,
    latitude_deg: float,
    longitude_deg: float,
    elevation_m: float = 0.0,
    min_elevation_deg: float = 10.0,
    duration_hours: float = 2.0,
    step_seconds: int = 30,
    downlink_freq_hz: float = 12_000_000_000.0,
    start_time=None,
) -> list[tuple]:
    """
    Sample a time window and, at every step, work out which of the
    given satellites are above min_elevation_deg over the ground
    station, with their elevation, range and Doppler shift.

    satellites: list of (name, tle_line1, tle_line2) tuples.

    Returns a list of (time_iso_string, [VisibleSatellite, ...]) tuples,
    one entry per time step. The inner list may be empty if nothing is
    visible at that moment.
    """
    ts = load.timescale()
    ground_station = Topos(
        latitude_degrees=latitude_deg,
        longitude_degrees=longitude_deg,
        elevation_m=elevation_m,
    )

    earth_sats = [
        (name, EarthSatellite(l1, l2, name, ts)) for name, l1, l2 in satellites
    ]

    t0 = start_time if start_time is not None else ts.now()
    n_steps = int((duration_hours * 3600) / step_seconds)

    timeline = []
    for i in range(n_steps + 1):
        t = ts.from_datetime(t0.utc_datetime() + timedelta(seconds=i * step_seconds))
        t_next = ts.from_datetime(
            t0.utc_datetime() + timedelta(seconds=i * step_seconds + 1)
        )

        visible_now = []
        for name, sat in earth_sats:
            alt, az, distance = (sat - ground_station).at(t).altaz()
            if alt.degrees < min_elevation_deg:
                continue

            distance_next = (sat - ground_station).at(t_next).altaz()[2]
            range_rate_km_s = distance_next.km - distance.km
            doppler_hz = -(range_rate_km_s / SPEED_OF_LIGHT_KM_S) * downlink_freq_hz

            visible_now.append(
                VisibleSatellite(
                    name=name,
                    elevation_deg=round(alt.degrees, 2),
                    azimuth_deg=round(az.degrees, 2),
                    slant_range_km=round(distance.km, 2),
                    doppler_shift_hz=round(doppler_hz, 1),
                )
            )

        timeline.append((t.utc_iso(), visible_now))

    return timeline
