"""Verify split boundaries, classification results and the demo checkpoint."""
from itertools import permutations

import numpy as np
import pandas as pd
import torch

from .config import BANDS, CHECKPOINT, DEMO_BATTERY, RESULTS
from .main import SELECTED_MODEL, evaluation_tables
from .model import predict_checkpoint
from .utils import bands_for, choose_band_width, load_batteries


def main():
    torch.set_num_threads(2)
    batteries = load_batteries()
    labeled = {name for name, cell in batteries.items() if cell.first_crossing is not None}
    forecasts = pd.read_csv(RESULTS / 'predictions.csv')
    inner = pd.read_csv(RESULTS / 'inner_validation.csv')
    splits = pd.read_csv(RESULTS / 'bands_by_fold.csv').set_index('held_out')
    labels = np.asarray(BANDS)
    probability_columns = ['p_low', 'p_medium', 'p_high']

    assert set(forecasts.battery_id) == labeled == set(splits.index)
    assert forecasts[forecasts.model == SELECTED_MODEL].shape[0] == 271
    for held_out in sorted(labeled):
        fit = sorted(labeled - {held_out})
        split = splits.loc[held_out]
        assert fit == split.training_batteries.split(',')
        width = choose_band_width(np.concatenate([batteries[cell].rul for cell in fit]))
        assert width == split.low_max and 2 * width == split.medium_max
        pairs = inner[inner.held_out == held_out][['fit_battery', 'validation_battery', 'band_width']]
        assert set(zip(pairs.fit_battery, pairs.validation_battery)) == set(permutations(fit))
        for train, fold in pairs.groupby('fit_battery'):
            assert (fold.band_width == choose_band_width(batteries[train].rul)).all()
        cell = batteries[held_out]
        for _, scored in forecasts[forecasts.battery_id == held_out].groupby('model'):
            np.testing.assert_array_equal(scored.cycle, cell.cycles)
            np.testing.assert_array_equal(scored.true_rul, cell.rul)
            np.testing.assert_array_equal(scored.true_band, labels[bands_for(cell.rul, width)])
            p = scored[probability_columns].to_numpy()
            assert ((p >= 0) & (p <= 1)).all()
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(scored.predicted_band, labels[p.argmax(axis=1)])

    detail, summary, confusion = evaluation_tables(forecasts)
    for actual, name in [(detail, 'metrics_per_battery'), (summary, 'metrics_summary'),
                         (confusion, 'confusion_matrix')]:
        pd.testing.assert_frame_equal(actual, pd.read_csv(RESULTS / f'{name}.csv'))

    held_out = batteries[DEMO_BATTERY]
    p, bundle = predict_checkpoint(CHECKPOINT, held_out.windows)
    assert bundle['held_out_battery'] == DEMO_BATTERY
    assert set(bundle['training_batteries']) == labeled - {DEMO_BATTERY}
    assert bundle['band_width'] == splits.loc[DEMO_BATTERY, 'low_max']
    recorded = forecasts.query('battery_id == @DEMO_BATTERY and model == @SELECTED_MODEL')
    np.testing.assert_allclose(p, recorded[probability_columns], atol=1e-6)

    demo = pd.read_csv(RESULTS / 'demo_predictions.csv')
    demo_reference = recorded.set_index('cycle').loc[demo.end_cycle]
    np.testing.assert_array_equal(demo.band, demo_reference.predicted_band)
    np.testing.assert_allclose(demo[probability_columns], demo_reference[probability_columns], atol=1e-6)
    print('Verified whole-battery splits, training-only bands, all 271 scores and demo checkpoint output.')


if __name__ == '__main__':
    main()
