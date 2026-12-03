"""Compare hourly CAISO ACE with asymmetric OCHRE frequency response.

Runs one baseline per season and tests separated FFT bins individually using
E4's lead-in and scoring. Each hour sweeps from low to high frequency and
stops at its first score below the threshold. By default, assesses all 24
hours in both seasons.

ACE uses the first complete weekday in July or January and is paired with
the simulated day by clock hour. The capacity bars compare peak requested
correction with minimum hourly baseline headroom. The spectrum markers
combine the C4 tracking result with a per-bin headroom comparison at the
trial's asymmetric dispatch limits. The bins are tested in isolation.
"""

import argparse
from importlib import import_module
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import E4_BodeSweep as bode
from F2_ACE import calculate_fft, calculate_period_scores, load_ace, read_full_day


SEASONS = {'Summer': 7, 'Winter': 1}
CAPACITY_COLUMNS = ['Up Capacity (kW)', 'Down Capacity (kW)']
REFERENCE_FREQUENCY = 1 / 60


def select_bins(ace_kw, spacing, nyquist):
    """Keep the stronger bin when two bins are closer than the requested spacing."""
    frequencies, amplitudes = calculate_fft(ace_kw)
    spectrum = pd.DataFrame({'frequency_cycles_per_minute': frequencies[1:],
                             'ace_amplitude_kw': amplitudes[1:]})
    spectrum['status'] = 'below_numerical_floor'
    spectrum.loc[spectrum.frequency_cycles_per_minute >= nyquist, 'status'] = 'nyquist_limit'
    selected = []
    for index in spectrum.ace_amplitude_kw.sort_values(ascending=False, kind='stable').index:
        frequency, amplitude = spectrum.loc[index, ['frequency_cycles_per_minute', 'ace_amplitude_kw']]
        if frequency >= nyquist or amplitude <= 1e-9:
            continue
        if any(abs(frequency - previous) + 1e-12 < spacing for previous in selected):
            spectrum.loc[index, 'status'] = 'spacing_skipped'
            continue
        selected.append(frequency)
        spectrum.loc[index, 'status'] = 'selected'
    return spectrum


def plot_hour(output, season, ace_start, start, capacities, spectrum, threshold):
    end = ace_start + pd.Timedelta(hours=1)
    fig, (power, fft) = plt.subplots(2, 1, figsize=(10, 8), layout='constrained')
    fig.suptitle(f'{season} | {ace_start:%H:%M}–{end:%H:%M}\n'
                 f'CAISO ACE {ace_start:%Y-%m-%d} | OCHRE fleet {start:%Y-%m-%d}')
    positions = np.arange(2)
    power.bar(positions - .18, capacities['ace_peak_kw'], .36, label='Peak ACE correction')
    power.bar(positions + .18, capacities['fleet_minimum_kw'], .36, label='Minimum fleet headroom')
    power.set_xticks(positions, ['Increase load', 'Decrease load'])
    power.set_yscale('symlog', linthresh=1)
    power.set_ylabel('Power (kW, symmetric log scale)')
    power.legend()

    frequency = 'frequency_cycles_per_minute'
    amplitude = 'ace_amplitude_kw'
    fft.plot(spectrum[frequency], spectrum[amplitude], '.-', color='0.65', label='ACE spectrum')
    styles = {
        'full_headroom': ('o', 'tab:green', 'C4 pass, full bin amplitude fits'),
        'partial_headroom': ('^', 'tab:blue', 'C4 pass, partial bin amplitude fits'),
        'zero_headroom': ('s', 'tab:orange', 'C4 pass, zero two-way hourly headroom'),
        'failed': ('x', 'tab:red', 'C4 below threshold'),
        'skipped_after_failure': ('o', '0.5', 'Skipped after first failure'),
        'unscorable': ('D', 'tab:purple', 'Trial could not be scored'),
    }
    for status, (marker, color, label) in styles.items():
        bins = spectrum.loc[spectrum.status.eq(status)]
        if not bins.empty:
            fft.scatter(bins[frequency], bins[amplitude], marker=marker, color=color, label=label, zorder=3)
    fft.set_title(f'Individual sine trials | C4 threshold {threshold:g}')
    fft.set_xlabel('Frequency (cycles/min)')
    fft.set_ylabel('ACE amplitude (kW)')
    fft.grid(alpha=.3)
    fft.legend()
    try:
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def assess_hour(engines, baseline_dir, reference, output, season, ace_kw, capacity,
                dispatch_kw, args, timestep):
    b2, c3, c4 = engines
    start = capacity.index[0]
    correction = ace_kw * args.ace_sign_to_load
    fleet_minimum = capacity.min().to_numpy(dtype=float)
    capacities = {
        'ace_peak_kw': [float(max(0, correction.max())), float(max(0, -correction.min()))],
        'fleet_minimum_kw': fleet_minimum.tolist(),
        'trial_dispatch_kw': dispatch_kw.tolist(),
    }
    headroom = float(np.minimum(fleet_minimum, dispatch_kw).min())
    spectrum = select_bins(ace_kw, args.min_spacing, .5 / timestep)
    spectrum_path = output / 'spectrum.csv'
    rows = []
    for index, bin_row in spectrum.loc[spectrum.status.eq('selected')].iterrows():
        frequency = float(bin_row.frequency_cycles_per_minute)
        amplitude = float(bin_row.ace_amplitude_kw)
        trial = output / f'trial_{index + 1:02d}'
        print(f'{season} {start:%H:%M} | {frequency:.4f} cycles/min', flush=True)
        if not dispatch_kw.any():
            spectrum.loc[index, ['status', 'reason']] = ['unscorable', 'Zero B2 dispatch capacity']
            print('  No B2 dispatch capacity', flush=True)
            continue
        bode.run_hour(b2, baseline_dir, reference, start, frequency, trial)
        try:
            score, response = bode.score_hour(c3, c4, trial, start)
            performance = float(score.Performance)
            if not np.isfinite(performance):
                raise ValueError('C4 score is nonfinite')
        except ValueError as exc:
            spectrum.loc[index, ['status', 'reason']] = ['unscorable', str(exc)]
            spectrum.to_csv(spectrum_path, index=False)
            print(f'  Unscorable: {exc}', flush=True)
            continue
        elapsed = (response.Time - start).dt.total_seconds().to_numpy() / 60
        try:
            measurements = bode.fit_response(elapsed, response['Regulation Signal'].to_numpy(),
                                             response.normalized_actual_response.to_numpy(), frequency)
        except ValueError as exc:
            measurements = dict(magnitude_db=None, phase_degrees=None, fit_error=str(exc))
        share = min(1., headroom / amplitude)
        passed = performance >= args.threshold
        status = 'failed'
        if passed:
            status = 'full_headroom' if share == 1 else 'partial_headroom' if share > 0 else 'zero_headroom'
        row = dict(frequency_cycles_per_minute=frequency, ace_amplitude_kw=amplitude,
                   status=status, passed=passed, score=performance, correlation=float(score.Correlation),
                   delay=float(score.Delay), precision=float(score.Precision),
                   normalized_tracking_rmse=float(np.sqrt(np.mean(
                       (response.normalized_actual_response - response.normalized_target_response) ** 2))),
                   headroom_share=share, run_dir=str(trial), **measurements)
        rows.append(row)
        spectrum.loc[index, ['status', 'score', 'headroom_share']] = [status, performance, share]
        spectrum.to_csv(spectrum_path, index=False)
        pd.DataFrame(rows).to_csv(output / 'frequency_results.csv', index=False)
        print(f'  C4 score {performance:.4f} | {"PASS" if passed else "FAIL"}', flush=True)
        if not passed:
            spectrum.loc[spectrum.status.eq('selected'), 'status'] = 'skipped_after_failure'
            break

    spectrum.to_csv(spectrum_path, index=False)
    if rows:
        bode.plot_results(output, rows, start)
    bode.write_json(output / 'capacities.json', dict(ace_hour=ace_kw.index[0], fleet_hour=start,
                    direction_order=['increase_load', 'decrease_load'], **capacities))
    plot_hour(output.parent / f'{start:%H}00.png', season, ace_kw.index[0], start,
              capacities, spectrum, args.threshold)


def run(args):
    b1, b2, c3, c4, _ = bode.modules()
    prepare = import_module('A3_adjustXML')
    ace_mw, day_scores = calculate_period_scores(load_ace(), period='daily')
    eligible = day_scores.index[day_scores.status.eq('eligible')]
    seasons = [args.season] if args.season else SEASONS
    ace_days = {}
    for season in seasons:
        dates = eligible[(eligible.month == SEASONS[season]) & (eligible.dayofweek < 5)]
        if dates.empty:
            raise ValueError(f'No complete CAISO ACE weekday for {season}')
        ace_days[season] = read_full_day(ace_mw, dates[0], 'CAISO ACE') * 1000

    output = args.output_folder.resolve() / f'ACE_Bode_{uuid4().hex[:8]}'
    output.mkdir(parents=True)
    print(f'Writing results to {output}', flush=True)
    bode.write_json(output / 'settings.json', vars(args))
    parameters = {
        'physical': {'rated_compressor_power_w': 450, 'rated_resistance_element_power_w': 4500,
                     'tank_volume_gal': 80, 'rated_efficiency': {'type': 'UEF', 'value': 3.45}},
        'controller': {'max_water_temperature_f': 150, 'min_water_temperature_f': 95,
                       'response_time_s': 30, 'control_interval_s': 60},
    }
    prepared = prepare.main(device_type='HPWH', parameters=parameters, output_dir=output / 'inputs')
    # Combo A3 writes UEF to HPXML. Excel B1/B2 accept a runtime efficiency only as COP.
    parameters['physical'].pop('rated_efficiency')

    previous = b1.CONFIG, b2.CONFIG
    try:
        for season, ace_day in ace_days.items():
            season_dir = output / season
            season_dir.mkdir()
            config = b1.config_loading(season, True, str(season_dir), 'HPWH', parameters,
                                       prepared['output_dir'])
            if args.num_homes is not None:
                config['NUM_HOMES'] = args.num_homes
                # A limited diagnostic run can use the homes that initialize successfully.
                config['MIN_INITIALIZED_HOMES'] = 1
            timestep = float(config['t_res'])
            if timestep != 1 or timestep > c4.MAX_TIMESTEP_MINUTES:
                raise ValueError('Hourly ACE comparison requires a one-minute B1/B2 reporting grid')
            summary, _ = b1.main()
            baseline_dir = Path(summary['manifest_path']).parent
            capacity = pd.read_csv(summary['capacity_path'], parse_dates=['Time']).set_index('Time')
            start = bode.select_reporting_day(capacity.reset_index())
            fleet = read_full_day(capacity[CAPACITY_COLUMNS], start, f'{season} fleet')
            b2.CONFIG = dict(config, REGULATION_START_TIME=None, REGULATION_DURATION_MINUTES=None,
                             REGULATION_CAPACITY_MODE='asymmetric')
            reference = b2.load_reg_sig(b2.CONFIG, REFERENCE_FREQUENCY).reindex(capacity.index.sort_values())
            if not np.isfinite(reference.to_numpy()).all():
                raise ValueError('Reference sine does not cover the baseline reporting grid')
            dispatch_kw = np.array([summary['up_regulation_capacity_kw'], summary['down_regulation_capacity_kw']])
            dispatch_kw *= float(b2.CONFIG.get('REGULATION_CAPACITY_FRACTION', 1.))
            hours = range(24) if args.hour is None else [args.hour]
            for hour in hours:
                folder = season_dir / f'hour_{hour:02d}'
                folder.mkdir()
                minutes = slice(hour * 60, (hour + 1) * 60)
                assess_hour((b2, c3, c4), baseline_dir, reference, folder, season,
                            ace_day.iloc[minutes], fleet.iloc[minutes], dispatch_kw, args, timestep)
    finally:
        b1.CONFIG, b2.CONFIG = previous
    print(f'Finished. Results: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-folder', type=Path, default=Path(__file__).resolve().parent / 'Results')
    parser.add_argument('--threshold', type=float, default=bode.THRESHOLD)
    parser.add_argument('--min-spacing', type=float, default=2 / 60,
                        help='Minimum spacing between tested FFT bins in cycles/min (default: 2/60)')
    parser.add_argument('--ace-sign-to-load', type=int, choices=(-1, 1), default=1,
                        help='Multiply ACE by this sign to express the requested change in load')
    parser.add_argument('--season', choices=SEASONS, help='Run just one season')
    parser.add_argument('--hour', type=int, choices=range(24), metavar='0-23', help='Run just one hour')
    parser.add_argument('--num-homes', type=int,
                        help='Limit homes for a diagnostic run, requiring at least one successful home')
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('--threshold must be between 0 and 1')
    if not np.isfinite(args.min_spacing) or args.min_spacing <= 0:
        parser.error('--min-spacing must be finite and positive')
    if args.num_homes is not None and args.num_homes < 1:
        parser.error('--num-homes must be positive')
    run(args)


if __name__ == '__main__':
    main()
