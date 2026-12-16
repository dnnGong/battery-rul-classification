"""Check class forecasts against the known lower bound for B0007."""
import numpy as np
import pandas as pd
import torch

from .config import BANDS, CHECKPOINT, RESULTS
from .model import predict_checkpoint
from .utils import bands_for, load_batteries


def main():
    torch.set_num_threads(2)
    cell = load_batteries()['B0007']
    if cell.first_crossing is not None:
        raise ValueError('The lower-bound check requires B0007 to have no observed crossing.')
    minimum_rul = cell.last_observed + 1 - cell.cycles
    p, bundle = predict_checkpoint(CHECKPOINT, cell.windows)
    minimum_band = bands_for(minimum_rul, bundle['band_width'])
    prediction = p.argmax(axis=1)
    labels = np.asarray(BANDS)
    table = pd.DataFrame(dict(
        cycle=cell.cycles, minimum_rul=minimum_rul, minimum_possible_band=labels[minimum_band],
        predicted_band=labels[prediction], below_known_bound=prediction < minimum_band,
        p_low=p[:, 0], p_medium=p[:, 1], p_high=p[:, 2],
    ))
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / 'B0007_lower_bound.csv', index=False)
    forced_high = table[table.minimum_possible_band == 'HIGH']
    print(f'B0007 band is known to be HIGH in {len(forced_high)} windows. '
          f'{int(forced_high.below_known_bound.sum())} forecasts fell below HIGH.')
    print(f'{int(table.below_known_bound.sum())} of {len(table)} forecasts were below a known band bound.')


if __name__ == '__main__':
    main()
