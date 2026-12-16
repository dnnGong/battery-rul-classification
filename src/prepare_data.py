"""Rebuild the Version 2 cycle table from the public NASA Kaggle archive."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


CELLS = ('B0005', 'B0006', 'B0007', 'B0018')
SIGNAL_COLUMNS = ['Time', 'Voltage_measured', 'Current_measured', 'Temperature_measured']


def extract_cycle(archive, battery, cycle, meta):
    with archive.open(f'cleaned_dataset/data/{meta.filename}') as stream:
        signal = pd.read_csv(stream)
    samples = signal[SIGNAL_COLUMNS].apply(pd.to_numeric, errors='coerce')
    finite = np.isfinite(samples.to_numpy()).all(axis=1)
    clean = samples.loc[finite]
    disorder = int((np.diff(clean.Time.to_numpy()) <= 0).sum())
    clean = clean.sort_values('Time').drop_duplicates('Time', keep='first')
    active = clean[clean.Current_measured < -0.5]
    if len(active) < 2:
        raise ValueError(f'{battery} cycle {cycle} has too few active-discharge samples.')
    t = active.Time.to_numpy()
    v = active.Voltage_measured.to_numpy()
    i = active.Current_measured.abs().to_numpy()
    temperature = active.Temperature_measured.to_numpy()
    return dict(
        battery_id=battery, cycle=cycle, test_id=int(meta.test_id), source_file=meta.filename,
        ambient_temperature_c=float(meta.ambient_temperature), raw_samples=len(signal),
        nonfinite_signal_rows=int((~finite).sum()), nonincreasing_time_steps=disorder,
        active_samples=len(active), capacity_ah=float(meta.Capacity), mean_voltage_v=float(v.mean()),
        mean_abs_current_a=float(i.mean()), mean_temperature_c=float(temperature.mean()),
        max_temperature_c=float(temperature.max()), discharge_duration_s=float(t[-1] - t[0]),
        discharge_energy_wh=float(np.trapezoid(v * i, t) / 3600),
        temperature_rise_c=float(temperature.max() - clean.Temperature_measured.iloc[0]),
    )


def rebuild(archive_path):
    rows = []
    with ZipFile(archive_path) as archive:
        with archive.open('cleaned_dataset/metadata.csv') as stream:
            metadata = pd.read_csv(stream)
        discharges = metadata[metadata.type == 'discharge']
        for battery in CELLS:
            cell = discharges[discharges.battery_id == battery].sort_values('test_id')
            if cell.empty:
                raise ValueError(f'The archive is missing {battery}.')
            for cycle, meta in enumerate(cell.itertuples(index=False), start=1):
                rows.append(extract_cycle(archive, battery, cycle, meta))
    table = pd.DataFrame(rows)
    if not np.isfinite(table.select_dtypes(include='number').to_numpy()).all():
        raise ValueError('The rebuilt table contains non-finite measurements.')
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Kaggle ZIP from data/provenance.json')
    parser.add_argument('--output', type=Path, required=True, help='Where to write the reconstructed CSV')
    args = parser.parse_args()
    table = rebuild(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f'Wrote {len(table)} discharges to {args.output}')
