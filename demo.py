"""Classify completed discharge windows with the packaged checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import BANDS, CHECKPOINT, DEMO_INPUT, EOL_AH, RESULTS, WINDOW
from src.model import predict_checkpoint


def read_windows(path):
    rows = pd.read_csv(path, usecols=['window_id', 'cycle', 'capacity_ah'], dtype={'window_id': 'string'})
    if rows.empty or rows.window_id.isna().any():
        raise ValueError('Provide at least one window and a window_id for every row.')
    ids, endpoints, windows = [], [], []
    for name, group in rows.groupby('window_id', sort=False):
        group = group.sort_values('cycle')
        cycles = group.cycle.to_numpy(dtype=float)
        capacity = group.capacity_ah.to_numpy(dtype=float)
        if (len(cycles) != WINDOW or not np.all(np.isfinite(cycles))
                or not np.all(cycles == np.floor(cycles)) or cycles[0] < 1
                or not np.all(np.diff(cycles) == 1)):
            raise ValueError(f'{name} must contain {WINDOW} consecutive positive integer cycles.')
        if not np.isfinite(capacity).all() or (capacity <= EOL_AH).any():
            raise ValueError(f'{name} needs finite capacities above {EOL_AH} Ah before EOL.')
        ids.append(name)
        endpoints.append(int(cycles[-1]))
        windows.append(capacity)
    return ids, endpoints, np.stack(windows)


def predict_csv(input_path, checkpoint):
    ids, endpoints, windows = read_windows(input_path)
    p, bundle = predict_checkpoint(checkpoint, windows)
    return pd.DataFrame(dict(
        window_id=ids, end_cycle=endpoints, band=np.asarray(BANDS)[p.argmax(axis=1)],
        p_low=p[:, 0], p_medium=p[:, 1], p_high=p[:, 2],
    )), bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEMO_INPUT, help='CSV of capacity windows')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT, help='Pretrained classifier file')
    parser.add_argument('--output', type=Path, default=RESULTS / 'demo_predictions.csv', help='Output CSV path')
    args = parser.parse_args()
    torch.set_num_threads(2)
    table, bundle = predict_csv(args.input, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, float_format='%.6f')
    low = bundle['band_width']
    print(f'{bundle["family"]} trained on {", ".join(bundle["training_batteries"])}')
    print(f'LOW 1–{low} cycles | MEDIUM {low + 1}–{2 * low} cycles | HIGH >{2 * low} cycles')
    print(table.to_string(index=False, float_format=lambda value: f'{value:.3f}'))
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
