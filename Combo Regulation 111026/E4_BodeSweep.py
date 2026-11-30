"""Sweep each hour of the first complete reporting day using the Excel simulator.

Run: python E4_BodeSweep.py
The newest completed Combo baseline supplies the settings for a fresh Excel B1
run. Hourly trials use Excel B2 and replay a reference sine before a test sine
with a fixed phase at the start of the scored hour. Each hour stops at its
first C4 failure, the iteration cap, or the Nyquist limit.
"""
import argparse
from copy import deepcopy
import datetime as dt
import json
from importlib import import_module
from pathlib import Path
import sys
import uuid
import types

import numpy as np
import pandas as pd

THRESHOLD = 0.75
START_FREQUENCY = 0.01
FREQUENCY_STEP = 0.01
MAX_ITERATIONS = 100
LEAD_IN_MINUTES = 60
EXCEL_PACKAGE = 'OCHRE in Excel 111826.Code'


def modules():
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    b1 = import_module(f'{EXCEL_PACKAGE}.B1_Baseline')
    b2 = import_module(f'{EXCEL_PACKAGE}.B2_Regulation')
    c3 = import_module(f'{EXCEL_PACKAGE}.C3_Normalized_Regulation')
    c4 = import_module(f'{EXCEL_PACKAGE}.C4_Performance_Score')
    if __package__:
        from .E1_SineTest import find_latest_baseline
    else:
        from E1_SineTest import find_latest_baseline
    return b1, b2, c3, c4, find_latest_baseline


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding='utf-8')


def fit_response(time_minutes, signal, response, frequency):
    """Fit fundamental plus DC; phase is output minus input, wrapped to +/-180."""
    t = np.asarray(time_minutes, dtype=float)
    angle = 2 * np.pi * frequency * t
    design = np.column_stack([np.sin(angle), np.cos(angle), np.ones(len(t))])
    if len(t) < 4 or np.linalg.matrix_rank(design) < 3:
        raise ValueError('Insufficient independent samples for sine fitting')
    fits = []
    for values in (signal, response):
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite sine-fit input')
        coeff, *_ = np.linalg.lstsq(design, values, rcond=None)
        residual = values - design @ coeff
        fits.append((float(np.hypot(*coeff[:2])), float(np.arctan2(coeff[1], coeff[0])),
                     float(np.sqrt(np.mean(residual ** 2)))))
    amplitude_in, phase_in, residual_in = fits[0]
    amplitude_out, phase_out, residual_out = fits[1]
    if amplitude_in < 1e-10:
        raise ValueError('Input sine amplitude is too small')
    gain = amplitude_out / amplitude_in
    phase = float((np.degrees(phase_out - phase_in) + 180) % 360 - 180)
    return dict(input_amplitude=amplitude_in, output_amplitude=amplitude_out,
                amplitude_ratio=gain, magnitude_db=float(20 * np.log10(gain)) if gain > 1e-12 else None,
                phase_degrees=phase if gain > 1e-12 else None,
                input_fit_rmse=residual_in, response_fit_rmse=residual_out,
                reference_sine_rmse=float(np.sqrt(np.mean((np.asarray(response) - signal) ** 2))))


def select_reporting_day(tracking):
    """Find the first complete midnight-to-midnight day on the reporting grid."""
    times = pd.DatetimeIndex(tracking['Time']).sort_values()
    if len(times) < 2 or times.hasnans or not times.is_unique:
        raise ValueError('Tracking must have valid, unique timestamps and at least two samples')
    step = pd.Series(times).diff().dropna().median()
    if step <= pd.Timedelta(0) or pd.Timedelta(hours=1) % step != pd.Timedelta(0):
        raise ValueError('Timestep must be positive and divide one hour')
    for day in times.normalize().unique():
        end = day + pd.Timedelta(days=1)
        expected = pd.date_range(day, end, freq=step, inclusive='left')
        actual = times[(times >= day) & (times < end)]
        if actual.equals(expected):
            return day
    raise ValueError('No complete midnight-to-midnight day was found in B2 reporting data')


def run_hour(b2, baseline_dir, reference_signal, start, frequency, run_dir):
    """Replay through the selected hour using the same B2 loop as Excel."""
    lead = max(start - pd.Timedelta(minutes=LEAD_IN_MINUTES), reference_signal.index[0])
    end = start + pd.Timedelta(hours=1)
    signal = reference_signal.loc[reference_signal.index < end].copy()
    trial_times = signal.index[signal.index >= lead]
    elapsed = (trial_times - start).total_seconds() / 60
    signal.loc[trial_times] = np.sin(2 * np.pi * frequency * elapsed)

    b2.main(baseline_dir, frequency, signal_override=signal,
            tracking_only=True, output_dir=run_dir)
    write_json(run_dir / 'sweep_trial.json', {
        'status': 'complete', 'baseline_dir': str(baseline_dir), 'selected_hour': start,
        'frequency_cycles_per_minute': frequency, 'prehistory': 'reference sine replay',
        'lead_in_minutes': (start - lead).total_seconds() / 60,
    })


def score_hour(c3, c4, run_dir, start):
    """C4 scores with lead-in history; select only the fixed test hour afterward."""
    # C4's normal resolver requires full per-home B2 exports. This aggregate-only
    # trial uses the identical C4 main/scoring code with a local path resolver.
    # A private globals dictionary leaves the imported module unchanged.
    scoring_globals = dict(c4.main.__globals__)
    scoring_globals['resolve_run'] = lambda run_dir=None, run_id=None: Path(run_dir)
    def load_hour_with_history(path):
        data, timestep = c4.load_vpp_data(path)
        history_start = start - pd.Timedelta(minutes=2 * c4.SCORING_WINDOW_MINUTES)
        return data.loc[(data.Time >= history_start) &
                        (data.Time < start + pd.Timedelta(hours=1))], timestep

    scoring_globals['load_vpp_data'] = load_hour_with_history
    score_main = types.FunctionType(c4.main.__code__, scoring_globals,
                                   c4.main.__name__, c4.main.__defaults__)
    score_main(run_dir=run_dir)
    hourly = pd.read_csv(run_dir / 'Ready_data' / 'C4_hourly_scores.csv', parse_dates=['Time'])
    selected = hourly.loc[hourly.Time == start]
    if len(selected) != 1:
        raise ValueError('C4 did not score the selected hour')
    response = c3.load_normalized_response(run_dir / 'regulation_tracking.csv')
    response = response.loc[(response.Time >= start) & (response.Time < start + pd.Timedelta(hours=1))]
    response.to_csv(run_dir / 'selected_hour_response.csv', index=False)
    return selected.iloc[0], response


def plot_results(output, rows, start):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    frame = pd.DataFrame(rows)
    failed = frame.loc[~frame.passed]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 7))
    for ax, (column, label) in zip(axes, (
            ('magnitude_db', 'Magnitude (dB)'),
            ('phase_degrees', 'Phase (degrees)'))):
        ax.semilogx(frame.frequency_cycles_per_minute, pd.to_numeric(frame[column]), 'o-', color='black')
        if not failed.empty:
            ax.scatter(failed.frequency_cycles_per_minute, pd.to_numeric(failed[column]),
                       marker='x', s=90, color='black', label='C4 score below threshold', zorder=3)
            ax.legend()
        ax.axhline(0, linestyle='--', color='gray', linewidth=1)
        ax.set_ylabel(label)
        ax.grid(True, which='both', alpha=.25)
    end = start + pd.Timedelta(hours=1)
    fig.suptitle(f'Regulation frequency response | {start:%Y-%m-%d %H:%M}–{end:%H:%M}')
    axes[-1].set_xlabel('Frequency (cycles/minute)')
    fig.tight_layout()
    fig.savefig(output / 'bode.pdf')
    plt.close(fig)


def sweep_hour(b2, c3, c4, baseline_dir, reference_signal, start, output,
               threshold, start_frequency, frequency_step, max_iterations, timestep):
    output.mkdir()
    end = start + pd.Timedelta(hours=1)
    lead = max(start - pd.Timedelta(minutes=LEAD_IN_MINUTES), reference_signal.index[0])
    summary = dict(status='sweeping', selected_hour_start=start, selected_hour_end=end,
                   lead_in_minutes=(start - lead).total_seconds() / 60, completed_trials=0)
    rows = []
    print(f'Test hour: {start} to {end} (simulation time)', flush=True)
    try:
        for iteration in range(max_iterations):
            frequency = start_frequency + iteration * frequency_step
            if frequency >= .5 / timestep:
                summary['status'] = 'nyquist_limit_reached'
                break
            print(f'Trial {iteration + 1}: {frequency:g} cycles/min', flush=True)
            run_dir = output / f'trial_{iteration + 1:03d}'
            run_hour(b2, baseline_dir, reference_signal, start, frequency, run_dir)
            score, response = score_hour(c3, c4, run_dir, start)
            elapsed = (response.Time - start).dt.total_seconds().to_numpy() / 60
            measurements = fit_response(elapsed, response['Regulation Signal'].to_numpy(),
                                        response.normalized_actual_response.to_numpy(), frequency)
            measurements['tracking_rmse'] = float(np.sqrt(np.mean(
                (response.normalized_actual_response - response.normalized_target_response) ** 2
            )))
            performance = float(score.Performance)
            if not np.isfinite(performance):
                raise ValueError('C4 score is nonfinite')
            passed = performance >= threshold
            row = dict(iteration=iteration + 1, frequency_cycles_per_minute=frequency,
                       frequency_hz=frequency / 60, period_minutes=1 / frequency,
                       cycles_in_hour=frequency * 60, samples_per_cycle=1 / (frequency * timestep),
                       few_cycles=frequency * 60 < 3, score=performance, correlation=float(score.Correlation),
                       delay=float(score.Delay), precision=float(score.Precision), passed=passed,
                       run_dir=str(run_dir), **measurements)
            rows.append(row)
            results = pd.DataFrame(rows)
            results.to_csv(output / 'frequency_results.csv', index=False)
            # RMSE uses the normalized dispatched target without lag adjustment.
            # Delay is C4's dimensionless score.
            results[[
                'frequency_cycles_per_minute', 'frequency_hz', 'tracking_rmse',
                'precision', 'correlation', 'delay', 'score',
            ]].rename(columns={
                'tracking_rmse': 'normalized_tracking_rmse',
                'precision': 'precision_score',
                'correlation': 'correlation_score',
                'delay': 'delay_score',
                'score': 'performance_score',
            }).to_csv(output / 'frequency_scores.csv', index=False)
            plot_results(output, rows, start)
            summary['completed_trials'] = len(rows)
            if passed:
                summary['last_passing_frequency'] = frequency
            else:
                summary.update(status='threshold_failed', failed_frequency=frequency, failed_score=performance)
            write_json(output / 'summary.json', summary)
            print(f'C4 selected-hour score: {performance:.6f}; {"PASS" if passed else "FAIL"}', flush=True)
            if not passed:
                break
        else:
            summary['status'] = 'max_iterations_reached'
    except BaseException as exc:
        summary.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error', error=repr(exc))
        raise
    finally:
        write_json(output / 'summary.json', summary)
    return summary


def run_sweep(threshold=THRESHOLD, start_frequency=START_FREQUENCY,
              frequency_step=FREQUENCY_STEP, max_iterations=MAX_ITERATIONS,
              output_dir=None, baseline_dir=None, baseline_template=None,
              capacity_mode='auto', hour=None):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between zero and one')
    if any(not np.isfinite(x) or x <= 0 for x in (start_frequency, frequency_step)):
        raise ValueError('Frequencies must be finite and positive')
    if max_iterations < 1:
        raise ValueError('max_iterations must be positive')
    if baseline_dir is not None and baseline_template is not None:
        raise ValueError('Choose either a baseline to reuse or a baseline template')
    if capacity_mode not in ('auto', 'asymmetric', 'symmetric'):
        raise ValueError('Capacity mode must be auto, asymmetric, or symmetric')
    if hour is not None and (not isinstance(hour, int) or not 0 <= hour < 24):
        raise ValueError('Hour must be an integer from 0 through 23')
    b1, b2, c3, c4, latest = modules()
    previous_config = b2.CONFIG
    configured = (b1.CONFIG or previous_config) if baseline_dir is None else previous_config
    if baseline_template is not None or configured is None:
        source = baseline_template or baseline_dir
        if source is None:
            source = latest(Path(__file__).resolve().parent / 'Results')
        source = Path(source).resolve()
        manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('status') != 'complete':
            raise ValueError(f'B1 baseline run must be complete: {source}')
        config = manifest['configuration']
        config['Start'] = dt.datetime.fromisoformat(config['Start'])
        if baseline_dir is not None and 'REG_TYPE' in config:
            raise ValueError('Use --baseline-template to rebuild a Combo baseline with Excel B1')
    else:
        config = deepcopy(configured)
    timestep = float(config['t_res'])
    if not np.isfinite(timestep) or not 0 < timestep <= c4.MAX_TIMESTEP_MINUTES:
        raise ValueError('Timestep is incompatible with C4')
    if start_frequency >= .5 / timestep:
        raise ValueError('Starting frequency must be below Nyquist')
    if baseline_dir is None:
        previous_baseline_config = b1.CONFIG
        if 'REG_TYPE' in config and config.get('DEVICE_TYPE') == 'HPWH':
            physical = config.get('DEVICE_PARAMETERS', {}).get('physical', {})
            efficiency = physical.get('rated_efficiency') or {}
            if efficiency.get('type') == 'UEF':
                # Combo did not apply UEF as a COP override. Keep the HPXML/OCHRE default.
                physical.pop('rated_efficiency')
                print('Using the model COP for the legacy HPWH template with a UEF rating.', flush=True)
        for key in ('REG_TYPE', 'REG_SIGNAL', 'REG_ADDRESS', 'REG_DIR'):
            config.pop(key, None)
        b1.CONFIG = config.copy()
        try:
            print('Running B1 baseline for the hourly sweep', flush=True)
            baseline, _ = b1.main()
            baseline_dir = Path(baseline['manifest_path']).parent
        finally:
            b1.CONFIG = previous_baseline_config
    baseline_dir = Path(baseline_dir).resolve()
    config.update(REGULATION_START_TIME=None, REGULATION_DURATION_MINUTES=None,
                  REGULATION_CAPACITY_MODE=capacity_mode)
    b2.CONFIG = config
    try:
        return sweep_day(b2, c3, c4, baseline_dir, threshold, start_frequency,
                         frequency_step, max_iterations, output_dir, timestep, hour)
    finally:
        b2.CONFIG = previous_config


def sweep_day(b2, c3, c4, baseline_dir, threshold, start_frequency,
              frequency_step, max_iterations, output_dir, timestep, selected_hour):
    sweep_id = dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    output = Path(output_dir) if output_dir else baseline_dir / 'BodeSweeps_Hourly'
    output = output.resolve() / sweep_id
    output.mkdir(parents=True)
    summary = dict(status='preparing', baseline_dir=str(baseline_dir), threshold=threshold,
                   requested_capacity_mode=b2.CONFIG['REGULATION_CAPACITY_MODE'],
                   selected_hour=selected_hour, simulation_engine=EXCEL_PACKAGE,
                   test_phase_at_hour_start_degrees=0,
                   start_frequency=start_frequency, frequency_step=frequency_step,
                   max_iterations=max_iterations, lead_in_minutes=LEAD_IN_MINUTES,
                   phase_convention='output minus input, wrapped to [-180,180); negative means lag',
                   magnitude_convention='20 log10(output fundamental amplitude / input amplitude)',
                   hour_selection='First complete midnight-to-midnight B2 reporting day',
                   hours={})
    try:
        write_json(output / 'summary.json', summary)
        print(f'Baseline: {baseline_dir}\nSweep output: {output}', flush=True)
        baseline_manifest = json.loads((baseline_dir / 'manifest.json').read_text(encoding='utf-8'))
        baseline_summary = baseline_manifest['summary']
        mode, up, down = b2.resolve_capacity_mode(
            b2.CONFIG['REGULATION_CAPACITY_MODE'],
            float(baseline_summary['up_regulation_capacity_kw']),
            float(baseline_summary['down_regulation_capacity_kw']),
        )
        if max(up, down) <= 0:
            raise ValueError(f'B1 baseline has zero usable capacity in {mode} mode')
        fraction = float(b2.CONFIG.get('REGULATION_CAPACITY_FRACTION', 1.0))
        summary.update(regulation_capacity_mode=mode, up_regulation_capacity_kw=up * fraction,
                       down_regulation_capacity_kw=down * fraction)

        capacity = pd.read_csv(baseline_dir / 'capacity.csv', usecols=['Time'], parse_dates=['Time'])
        day = select_reporting_day(capacity)
        reporting_times = pd.DatetimeIndex(capacity.Time).sort_values()
        reference_signal = b2.load_reg_sig(b2.CONFIG, start_frequency).reindex(reporting_times)
        if not np.isfinite(reference_signal.to_numpy()).all():
            raise ValueError('Reference sine does not cover the B1 reporting grid')

        summary.update(status='sweeping', reporting_day=day.date())
        write_json(output / 'summary.json', summary)
        hours = range(24) if selected_hour is None else (selected_hour,)
        for hour in hours:
            start = day + pd.Timedelta(hours=hour)
            folder = f'hour_{hour:02d}'
            print(f'Testing hour {hour:02d}:00', flush=True)
            summary['hours'][folder] = sweep_hour(
                b2, c3, c4, baseline_dir, reference_signal, start, output / folder,
                threshold, start_frequency, frequency_step, max_iterations, timestep)
            write_json(output / 'summary.json', summary)
        summary['status'] = 'complete'
    except BaseException as exc:
        summary.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error', error=repr(exc))
        raise
    finally:
        write_json(output / 'summary.json', summary)
    print(f'Finished: {summary["status"]}. Results: {output}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threshold', type=float, default=THRESHOLD)
    parser.add_argument('--start-frequency', type=float, default=START_FREQUENCY)
    parser.add_argument('--frequency-step', type=float, default=FREQUENCY_STEP)
    parser.add_argument('--max-iterations', type=int, default=MAX_ITERATIONS)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--capacity-mode', choices=('auto', 'asymmetric', 'symmetric'), default='auto')
    parser.add_argument('--hour', type=int, choices=range(24), metavar='0-23',
                        help='Test a single clock hour instead of the full day')
    baseline_options = parser.add_mutually_exclusive_group()
    baseline_options.add_argument('--baseline-dir', type=Path,
                                  help='Reuse a completed Excel B1 run')
    baseline_options.add_argument('--baseline-template', type=Path,
                                  help='Use this completed B1 run’s settings for a fresh baseline')
    args = parser.parse_args()
    run_sweep(**vars(args))


if __name__ == '__main__':
    main()
