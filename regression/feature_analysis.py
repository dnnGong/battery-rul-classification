"""Screen individual inputs with Ridge regression across development batteries."""
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .models import FEATURES, ROOT
except ImportError:
    from models import FEATURES, ROOT

OUT = ROOT / 'regression/artifacts'
SCREEN_ALPHA = 1.0


def screen_features(folds, frames, samples, eol):
    """Use only the two development batteries of each outer split."""
    cases = [('all', 'all', FEATURES)]
    for feature in FEATURES:
        cases.extend([
            ('single', feature, [feature]),
            ('drop_one', feature, [other for other in FEATURES if other != feature]),
        ])
    latest = {cell: frames[cell].set_index('cycle').loc[samples[cell][1], FEATURES] for cell in eol}
    rows = []
    for held_out, development in folds.items():
        for train, validation in permutations(development):
            _, c = samples[train]
            _, vc = samples[validation]
            y, vy = eol[train] - c, eol[validation] - vc
            all_mae = None
            for comparison, feature, subset in cases:
                model = make_pipeline(StandardScaler(), Ridge(alpha=SCREEN_ALPHA))
                model.fit(latest[train][subset], y)
                p = np.maximum(0, model.predict(latest[validation][subset]))
                error = float(np.abs(p - vy).mean())
                if comparison == 'all':
                    all_mae = error
                rows.append(dict(held_out=held_out, inner_train=train, inner_validation=validation,
                                 comparison=comparison, feature=feature, mae=error,
                                 delta_vs_all=error - all_mae if comparison == 'drop_one' else np.nan,
                                 validation_windows=len(vy)))

    scores = pd.DataFrame(rows)
    per_fold = scores.groupby(['held_out', 'comparison', 'feature'], as_index=False)[
        ['mae', 'delta_vs_all']].mean()
    singles = per_fold[per_fold.comparison == 'single'].sort_values(['mae', 'feature'])
    winners = singles.drop_duplicates('held_out')
    summary = (per_fold.groupby(['comparison', 'feature'], as_index=False)[['mae', 'delta_vs_all']]
               .mean().sort_values(['comparison', 'mae']))
    scores.to_csv(OUT / 'feature_inner_scores.csv', index=False)
    per_fold.to_csv(OUT / 'feature_scores_by_fold.csv', index=False)
    summary.to_csv(OUT / 'feature_summary.csv', index=False)
    winners.to_csv(OUT / 'feature_winners.csv', index=False)
    print(summary.to_string(index=False), flush=True)


def audit_feature_shift(folds, frames, samples):
    rows = []
    for held_out, development in folds.items():
        training = pd.concat([frames[battery][FEATURES] for battery in development])
        _, cycles = samples[held_out]
        endpoints = frames[held_out].set_index('cycle').loc[cycles]
        for feature in FEATURES:
            latest = endpoints[feature]
            low, high = training[feature].min(), training[feature].max()
            outside = (latest < low) | (latest > high)
            rows.append(dict(battery_id=held_out, feature=feature, training_min=low, training_max=high,
                             held_out_min=float(latest.min()), held_out_max=float(latest.max()),
                             outside_windows=int(outside.sum()), windows=len(latest)))
    pd.DataFrame(rows).to_csv(OUT / 'feature_range_audit.csv', index=False)
