"""Build causal capacity windows and calibrate the life bands."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BAND_STEP, DATA, EOL_AH, WINDOW


@dataclass
class Battery:
    capacity: np.ndarray
    windows: np.ndarray
    cycles: np.ndarray
    first_crossing: int | None
    last_observed: int

    @property
    def rul(self):
        if self.first_crossing is None:
            raise ValueError('This battery has no observed end-of-life label.')
        return self.first_crossing - self.cycles


def load_batteries(path=DATA):
    table = pd.read_csv(path, usecols=['battery_id', 'cycle', 'capacity_ah'])
    batteries = {}
    for name, frame in table.groupby('battery_id', sort=True):
        frame = frame.sort_values('cycle')
        cycles = frame.cycle.to_numpy()
        capacity = frame.capacity_ah.to_numpy(dtype=np.float64)
        if not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
            raise ValueError(f'{name} must have consecutive discharge cycles starting at 1.')
        if not np.isfinite(capacity).all() or (capacity <= 0).any():
            raise ValueError(f'{name} must have finite positive capacity measurements.')

        # The label uses the first crossing. All forecast windows end earlier.
        crossings = np.flatnonzero(capacity <= EOL_AH)
        stop = int(crossings[0]) if crossings.size else len(cycles)
        eol = int(cycles[stop]) if stop < len(cycles) else None
        before = capacity[:stop]
        if len(before) < WINDOW:
            raise ValueError(f'{name} has fewer than {WINDOW} pre-EOL measurements.')
        windows = np.lib.stride_tricks.sliding_window_view(before, WINDOW).copy()
        batteries[name] = Battery(before, windows, cycles[WINDOW - 1:stop], eol, int(cycles[-1]))
    return batteries


def bands_for(rul, width):
    """Return LOW for RUL <= width, MEDIUM for RUL <= 2*width, otherwise HIGH."""
    return np.searchsorted([width, 2 * width], rul, side='left')


def choose_band_width(rul):
    """Find equal-width early bands with support close to one third each."""
    # Only use the current fitting fold. An exact tie gives the smaller width.
    candidates = []
    for width in range(BAND_STEP, int(np.max(rul)) // 2 + 1, BAND_STEP):
        counts = np.bincount(bands_for(rul, width), minlength=3)
        if counts.min() > 0:
            imbalance = int(np.square(counts * 3 - len(rul)).sum())
            candidates.append((imbalance, width))
    if not candidates:
        raise ValueError('Training ranges cannot populate all three 10-cycle-aligned bands.')
    return min(candidates)[1]


def capacity_scaling(batteries):
    """Fit on distinct training discharges, counting overlapping data once."""
    capacities = np.concatenate([cell.capacity for cell in batteries])
    return float(capacities.mean()), float(capacities.std()) or 1.0
