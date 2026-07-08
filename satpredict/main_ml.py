"""
Week 4 main script.

1. Fetches live TLEs for a batch of real Starlink satellites from Celestrak.
2. Builds a visibility timeline over Aberdeen, groups it into real passes.
3. Trains the ML model to predict each satellite's remaining visibility
   time, and reports its accuracy against a naive baseline.
4. Compares three scheduling strategies on the same real data:
     - greedy (Week 3): pick best margin right now
     - ML plain: pick longest predicted remaining visibility
     - ML + hysteresis: same, but sticky, to avoid needless hand-offs
   and reports the hand-off count for each.
5. Saves a bar chart of the three hand-off counts.

Run with:  python -m satpredict.main_ml
"""

import matplotlib.pyplot as plt

from satpredict.tle_fetch import fetch_tle_group
from satpredict.multi_visibility import build_visibility_timeline
from satpredict.grouping import group_by_satellite_pass
from satpredict.features import build_training_rows
from satpredict.model import train_model
from satpredict.ml_scheduler import run_ml_scheduler, count_handovers
from satpredict.greedy_scheduler import run_scheduler, find_handover_events
from satpredict.link_margin import STARLINK_KU_DOWNLINK

ABERDEEN_LAT = 57.1497
ABERDEEN_LON = -2.0943
ABERDEEN_ELEV_M = 65

NUM_SATELLITES_TO_CHECK = 60
STEP_SECONDS = 30
TRAIN_HOURS = 12.0


def run():
    print("Fetching live Starlink TLE catalogue from Celestrak...")
    satellites = fetch_tle_group("starlink")[:NUM_SATELLITES_TO_CHECK]
    print(f"  Checking {len(satellites)} satellites.")

    print(f"Building {TRAIN_HOURS:.0f}h visibility timeline over Aberdeen...")
    timeline = build_visibility_timeline(
        satellites,
        latitude_deg=ABERDEEN_LAT, longitude_deg=ABERDEEN_LON,
        elevation_m=ABERDEEN_ELEV_M, min_elevation_deg=10.0,
        duration_hours=TRAIN_HOURS, step_seconds=STEP_SECONDS,
        downlink_freq_hz=STARLINK_KU_DOWNLINK.frequency_hz,
    )

    passes = group_by_satellite_pass(timeline, step_seconds=STEP_SECONDS)
    rows = build_training_rows(passes, STARLINK_KU_DOWNLINK, step_seconds=STEP_SECONDS)
    print(f"  {len(passes)} real passes, {len(rows)} training rows.")

    if len(rows) < 50:
        print("Not enough pass data to train a useful model in this window. "
              "Try increasing NUM_SATELLITES_TO_CHECK or TRAIN_HOURS.")
        return

    print("Training ML model (predicting remaining visibility seconds)...")
    model = train_model(rows)
    print(f"  Test MAE: {model.mae_seconds} s   |   naive baseline MAE: "
          f"{model.baseline_mae_seconds} s")
    improvement = (1 - model.mae_seconds / model.baseline_mae_seconds) * 100
    print(f"  Model is {improvement:.1f}% more accurate than the naive baseline.")
    print(f"  Feature importances: {model.feature_importances}")

    multi = sum(1 for _, v in timeline if len(v) > 1)
    print(f"\n  Steps with 2+ satellites visible (where scheduling matters): {multi}")

    print("\nComparing scheduling strategies on the same real data...")
    greedy = len(find_handover_events(run_scheduler(timeline, STARLINK_KU_DOWNLINK)))
    ml_plain = count_handovers(
        run_ml_scheduler(timeline, model, STARLINK_KU_DOWNLINK, stick_bonus_s=0.0)
    )
    ml_hyst = count_handovers(
        run_ml_scheduler(timeline, model, STARLINK_KU_DOWNLINK, stick_bonus_s=180.0)
    )
    print(f"  Greedy (best margin now):        {greedy} hand-offs")
    print(f"  ML plain (longest remaining):    {ml_plain} hand-offs")
    print(f"  ML + hysteresis (sticky):        {ml_hyst} hand-offs")

    labels = ["Greedy\n(Week 3)", "ML plain\n(longest\nremaining)", "ML + hysteresis\n(sticky)"]
    values = [greedy, ml_plain, ml_hyst]
    colors = ["#888888", "#d1495b", "#2e8b57"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel("Number of hand-off events")
    ax.set_title(f"Hand-off events over {TRAIN_HOURS:.0f}h real Starlink data over Aberdeen\n"
                 f"(model predicts visibility to {model.mae_seconds}s, "
                 f"{improvement:.0f}% better than baseline)")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, str(val),
                ha="center", va="bottom", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("ml_scheduler_comparison.png", dpi=150)
    print("\nSaved plot to ml_scheduler_comparison.png")


if __name__ == "__main__":
    run()
