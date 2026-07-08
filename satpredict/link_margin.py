"""
Link budget calculations - the same physics as Week 1
(github.com/shaifiqbal/ntn-link-budget), now driven by REAL slant range
and elevation from an actual satellite pass instead of a hypothetical
elevation sweep.

All formulas are standard satellite-link-budget equations (Friis
transmission equation in dB form). RF parameters (EIRP, G/T, frequency)
are estimated/published figures, not the satellite operator's actual
proprietary data - see the project README for sourcing notes.
"""

import math
from dataclasses import dataclass

BOLTZMANN_DBW = -228.6  # Boltzmann's constant in dBW/K/Hz


@dataclass
class LinkScenario:
    name: str
    frequency_hz: float
    eirp_dbw: float          # satellite effective isotropic radiated power
    g_over_t_db: float       # ground terminal gain-to-noise-temperature ratio
    bandwidth_hz: float
    required_eb_n0_db: float  # minimum Eb/N0 needed for the chosen modem/coding


def free_space_path_loss_db(slant_range_km: float, frequency_hz: float) -> float:
    """Standard FSPL in dB. Range in km, frequency in Hz."""
    range_m = slant_range_km * 1000
    return 20 * math.log10(range_m) + 20 * math.log10(frequency_hz) - 147.55


def carrier_to_noise_density(eirp_dbw: float, fspl_db: float, g_over_t_db: float) -> float:
    """C/N0 in dB-Hz."""
    return eirp_dbw - fspl_db + g_over_t_db - BOLTZMANN_DBW


def eb_n0(c_n0_db_hz: float, bandwidth_hz: float) -> float:
    """Eb/N0 in dB, assuming bit rate ~= bandwidth (1 bit/Hz, conservative)."""
    return c_n0_db_hz - 10 * math.log10(bandwidth_hz)


def link_margin_db(slant_range_km: float, scenario: LinkScenario) -> float:
    """
    Full chain: range -> FSPL -> C/N0 -> Eb/N0 -> margin against the
    scenario's required Eb/N0.
    """
    fspl = free_space_path_loss_db(slant_range_km, scenario.frequency_hz)
    c_n0 = carrier_to_noise_density(scenario.eirp_dbw, fspl, scenario.g_over_t_db)
    ebn0 = eb_n0(c_n0, scenario.bandwidth_hz)
    return ebn0 - scenario.required_eb_n0_db


# Indicative Starlink-like Ku-band downlink scenario.
# These are published/estimated figures (FCC filings, academic papers on
# LEO broadband links) - NOT SpaceX's actual proprietary EIRP or G/T.
STARLINK_KU_DOWNLINK = LinkScenario(
    name="Starlink-like Ku-band user downlink (indicative)",
    frequency_hz=12.0e9,
    eirp_dbw=37.0,
    g_over_t_db=14.0,
    bandwidth_hz=240e6,
    required_eb_n0_db=4.0,
)
