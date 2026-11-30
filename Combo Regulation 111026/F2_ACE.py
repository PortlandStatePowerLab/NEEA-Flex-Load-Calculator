# ACE up + dwn cap per hour, 
# aggregation reg up + down cap per hour, 
# frequency spec of ACE per hour, 
# what can the aggregation participate in?

import argparse
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import A3_adjustXML as adj_xml
import B1_Baseline as baseline
from ACE.ACE_FFT import calculate_fft, calculate_period_scores, load_ace


def read_full_day(data, day, label):
    minutes = pd.date_range(day, periods=24 * 60, freq="min")
    if data.index.has_duplicates:
        raise ValueError(f"{label} contains duplicate timestamps.")

    day_data = data.reindex(minutes)
    if not np.isfinite(day_data.to_numpy(dtype=float)).all():
        raise ValueError(f"{label} has missing or invalid values on {day:%Y-%m-%d}.")

    return day_data

def plot_hour(ace_kw, capacity, season, output_dir, *, ace_sign_to_load):
    # Positive correction means increasing fleet consumption.
    correction_kw = ace_sign_to_load * ace_kw
    ace_up = correction_kw.clip(lower=0).max()
    ace_down = (-correction_kw).clip(lower=0).max()

    fleet_up = capacity["Up Capacity (kW)"].min()
    fleet_down = capacity["Down Capacity (kW)"].min()

    frequency, amplitude = calculate_fft(ace_kw)
    nonzero = frequency > 0

    ace_start = ace_kw.index[0]
    fleet_start = capacity.index[0]
    hour_end = ace_start + pd.Timedelta(hours=1)

    fig, (capacity_ax, spectrum_ax) = plt.subplots(
        2, 1, figsize=(10, 7), layout="constrained"
    )
    fig.suptitle(
        f"{season} | {ace_start:%H:%M}–{hour_end:%H:%M}\n"
        f"CAISO ACE {ace_start:%Y-%m-%d} | OCHRE fleet {fleet_start:%Y-%m-%d}"
    )

    positions = np.arange(2)
    capacity_ax.bar(
        positions - 0.18, [ace_up, ace_down], width=0.36,
        label="Peak ACE correction",
    )
    capacity_ax.bar(
        positions + 0.18, [fleet_up, fleet_down], width=0.36,
        label="Minimum fleet headroom",
    )
    capacity_ax.set_xticks(positions, ["Increase load", "Decrease load"])
    capacity_ax.set_yscale("symlog", linthresh=1)
    capacity_ax.set_ylabel("Power (kW, symmetric log scale)")
    capacity_ax.legend()

    spectrum_ax.plot(frequency[nonzero], amplitude[nonzero], marker=".")
    spectrum_ax.set_xlabel("Frequency (cycles/min)")
    spectrum_ax.set_ylabel("ACE amplitude (kW)")
    spectrum_ax.grid(alpha=0.3)

    try:
        fig.savefig(output_dir / f"{ace_start:%H}00.png", dpi=150)
    finally:
        plt.close(fig)


def main(output_folder):
    output_folder = Path(output_folder).resolve()

    if not output_folder.is_dir():
        raise ValueError(f"Output folder does not exist: {output_folder}")

    # output_folder = str(output_folder)

    print("Beginning OCHRE regulation simulation")

    # season = "Winter"
    # Regulation window on day two; both full days are still simulated.
    # Use None for both settings to regulate throughout the full second day.
    # regulation_start_time = "00:00"       # 24-hour clock, HH:MM
    # regulation_duration_minutes = 24*60
    weekday = True

    reg_type = "RegA"

    device_parameters = {"HPWH": {
        "physical": {
            "rated_compressor_power_w": 450,
            "rated_resistance_element_power_w": 4500,
            "tank_volume_gal": 80,
            "rated_efficiency": {
                "type": "UEF",   # "COP" or "UEF"
                "value": 3.45,
            },
            "heating_capacity_btu_per_hr": None,
        },
        "controller": {
            "max_water_temperature_f": 150,
            "min_water_temperature_f": 95,
            "response_time_s": 30,
            "control_interval_s": 60,
        },
    }}

    selected_device = "HPWH"
    selected_parameters = device_parameters[selected_device]

    # Isolate prepared inputs so another launch cannot overwrite this B1/B2 pair.
    prepared_inputs = adj_xml.main(
        device_type=selected_device,
        parameters=selected_parameters,
        output_dir=(
            Path(__file__).resolve().parent.parent
            / "Combo Regulation All Input Files"
            / f"f1_{uuid4().hex}"
        ),
    )

    prepared_dir = prepared_inputs["output_dir"]

    ace_mw, day_scores = calculate_period_scores(load_ace(), period="daily")
    eligible_days = day_scores.index[day_scores["status"].eq("eligible")]

    seasons = {"Winter": 1, "Summer": 7}
    # seasons = {"Winter": 1}
    ace_sign_to_load = 1  # Verify against the CAISO workbook convention.

    for season, month in seasons.items():
        # Pick the first complete weekday in January or July.
        candidates = eligible_days[
            (eligible_days.month == month) & (eligible_days.dayofweek < 5)
        ]
        if candidates.empty:
            raise ValueError(f"No complete weekday of ACE data for {season}.")

        ace_day = candidates[0]
        ace_day_kw = read_full_day(ace_mw, ace_day, "CAISO ACE") * 1000

        season_dir = output_folder / season
        season_dir.mkdir(exist_ok=True)

        config = baseline.config_loading(
            Season=season,
            Weekday=weekday,
            REG_TYPE=reg_type,
            Output_Folder=str(season_dir),
            device_type=selected_device,
            device_parameters=selected_parameters,
            input_dir=prepared_dir,
        )
        summary, _ = baseline.main()

        capacity = pd.read_csv(summary["capacity_path"], parse_dates=["Time"])
        capacity = capacity.set_index("Time")[
            ["Up Capacity (kW)", "Down Capacity (kW)"]
        ]
        fleet_day = pd.Timestamp(config["Start"]) + pd.Timedelta(days=1)
        fleet_day_capacity = read_full_day(capacity, fleet_day, f"{season} fleet")

        for hour in range(24):
        # for hour in range(1):
            rows = slice(hour * 60, (hour + 1) * 60)
            plot_hour(
                ace_day_kw.iloc[rows],
                fleet_day_capacity.iloc[rows],
                season,
                season_dir,
                ace_sign_to_load=ace_sign_to_load,
            )

    # baseline_config = baseline.config_loading(
    #     Season=season,
    #     Weekday=weekday,
    #     REG_TYPE=reg_type,
    #     Output_Folder=output_folder,
    #     device_type=selected_device,
    #     device_parameters=selected_parameters,
    #     input_dir=prepared_dir,
    # )

    # regulation_config = regulation.config_loading(
    #     Season=season,
    #     Weekday=weekday,
    #     REG_TYPE=reg_type,
    #     Output_Folder=output_folder,
    #     device_type=selected_device,
    #     device_parameters=selected_parameters,
    #     input_dir=prepared_dir,
    #     regulation_start_time=regulation_start_time,
    #     regulation_duration_minutes=regulation_duration_minutes,
    # )

    # for label, config in (
    #     ("Baseline", baseline_config),
    #     ("Controlled", regulation_config),
    # ):

    #     assert config["DEVICE_PARAMETERS"] == selected_parameters
    #     assert config["DEVICE_RESPONSE_TIME_S"] == 30
    #     assert config["CONTROL_INTERVAL_STEPS"] == 1

    # summary, run_id = baseline.main()

    # import pandas as pd

    # capacity = pd.read_csv(summary["capacity_path"])

    # for column in ("Up Capacity (kW)", "Down Capacity (kW)"):
    #     values = capacity[column]
    # sine_freq = 1.0 / 60.0

    # regulation_config["REGULATION_CAPACITY_FRACTION"] = 1.0
    # _, results_dir = regulation.main(
    #     baseline_run_id=run_id,
    #     sine_freq=sine_freq,
    # )

    # c1.main(results_dir)
    # perf_score = c4.main(run_dir=results_dir)

    # dispatched_capacity = min(
    #     summary["up_regulation_capacity_kw"],
    #     summary["down_regulation_capacity_kw"],
    # ) * regulation_config["REGULATION_CAPACITY_FRACTION"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-folder",
        required=True,
        help="Existing folder in which to store simulation results",
    )
    args = parser.parse_args()

    main(args.output_folder)

