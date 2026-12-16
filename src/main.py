"""Train and evaluate remaining-life classifiers with whole-cell holdouts."""
from itertools import permutations
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from .config import (
    BAND_STEP, BANDS, BATCH_SIZE, CHECKPOINT, DEMO_BATTERY, DEMO_CYCLES, DEMO_INPUT,
    DROPOUT, EOL_AH, EPOCHS, FAMILIES, GRADIENT_CLIP, HIDDEN_SIZES, LEARNING_RATE,
    RESULTS, ROOT, SEEDS, WEIGHT_DECAY, WINDOW,
)
from .model import model_input, probabilities, train_at_epochs
from .utils import bands_for, capacity_scaling, choose_band_width, load_batteries


NAMES = np.asarray(BANDS)
CLASSES = np.arange(len(BANDS))
SELECTED_MODEL = 'CV_selected_recurrent'


def classification_metrics(y, prediction):
    low = y == 0
    return {
        'accuracy': float((y == prediction).mean()),
        'macro_f1': float(f1_score(y, prediction, average='macro', labels=CLASSES, zero_division=0)),
        'low_recall': float((prediction[low] == 0).mean()) if low.any() else np.nan,
        'two_band_errors': int((np.abs(y - prediction) == 2).sum()),
    }


def tuning_scores(train, validation):
    width = choose_band_width(train.rul)
    truth = bands_for(validation.rul, width)
    mean, scale = capacity_scaling([train])
    x = model_input(train.windows, mean, scale)
    vx = model_input(validation.windows, mean, scale)
    labels = bands_for(train.rul, width)
    for family in FAMILIES:
        for hidden in HIDDEN_SIZES:
            scores = {epoch: [] for epoch in EPOCHS}
            for seed in SEEDS:
                for epoch, model in train_at_epochs(family, hidden, seed, x, labels, EPOCHS):
                    scores[epoch].append(probabilities(model, vx))
            for epoch, runs in scores.items():
                prediction = np.mean(runs, axis=0).argmax(axis=1)
                yield dict(family=family, hidden=hidden, epoch=epoch, band_width=width,
                           **classification_metrics(truth, prediction))


def rank_settings(scores):
    keys = ['family', 'hidden', 'epoch']
    return (scores.groupby(keys, as_index=False)[['macro_f1', 'accuracy']].mean()
            .sort_values(['macro_f1', 'accuracy', 'epoch', 'hidden', 'family'],
                         ascending=[False, False, True, True, True]))


def refit(setting, training, labels, test, mean, scale):
    x = model_input(training, mean, scale)
    tx = model_input(test, mean, scale)
    results, states = [], []
    for seed in SEEDS:
        _, model = next(train_at_epochs(setting.family, int(setting.hidden), seed, x, labels,
                                        (int(setting.epoch),)))
        results.append(probabilities(model, tx))
        states.append(model.state_dict())
    return np.mean(results, axis=0), states


def baseline_probabilities(development, test, width, v2_forecast):
    training = np.concatenate([battery.windows for battery in development])
    labels = bands_for(np.concatenate([battery.rul for battery in development]), width)
    prior = np.bincount(labels, minlength=3) / len(labels)
    estimated_lifetime = np.median([battery.first_crossing for battery in development])
    estimated_rul = np.maximum(0, estimated_lifetime - test.cycles)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    logistic.fit(training[:, -1:], labels)
    return {
        'Majority': np.tile(prior, (len(test.cycles), 1)),
        'Cycle_count': np.eye(3)[bands_for(estimated_rul, width)],
        'Capacity_logistic': logistic.predict_proba(test.windows[:, -1:]),
        'V2_RNN_rebinned': np.eye(3)[bands_for(v2_forecast, width)],
    }


def prediction_rows(held_out, battery, all_predictions, width):
    actual = bands_for(battery.rul, width)
    for model, p in all_predictions.items():
        yield pd.DataFrame({
            'battery_id': held_out,
            'cycle': battery.cycles,
            'model': model,
            'true_rul': battery.rul,
            'true_band': NAMES[actual],
            'predicted_band': NAMES[p.argmax(axis=1)],
            'p_low': p[:, 0], 'p_medium': p[:, 1], 'p_high': p[:, 2],
        })


def fit_outer_folds(batteries, labeled_ids, v2_predictions):
    predictions, all_scores, all_settings, audit = [], [], [], []
    demo_bundle = None
    for held_out in labeled_ids:
        test = batteries[held_out]
        development_ids = [cell for cell in labeled_ids if cell != held_out]
        scores = [dict(held_out=held_out, fit_battery=train, validation_battery=val, **score)
                  for train, val in permutations(development_ids)
                  for score in tuning_scores(batteries[train], batteries[val])]
        all_scores.extend(scores)
        ranked = rank_settings(pd.DataFrame(scores))
        settings = ranked.drop_duplicates('family')
        chosen = settings.iloc[0]

        development = [batteries[cell] for cell in development_ids]
        x = np.concatenate([battery.windows for battery in development])
        y = np.concatenate([battery.rul for battery in development])
        width = choose_band_width(y)
        mean, scale = capacity_scaling(development)
        audit.append(dict(held_out=held_out, training_batteries=','.join(development_ids),
                          low_max=width, medium_max=2 * width, test_windows=len(test.cycles)))
        forecast = v2_predictions.loc[held_out].reindex(test.cycles)
        if forecast.isna().any():
            raise ValueError(f'Missing archived regression forecasts for {held_out}.')
        outer_predictions = baseline_probabilities(development, test, width, forecast.to_numpy())

        for setting in settings.itertuples(index=False):
            p, states = refit(setting, x, bands_for(y, width), test.windows, mean, scale)
            outer_predictions[setting.family] = p
            selected = setting.family == chosen.family
            all_settings.append(dict(held_out=held_out, chosen_for_fold=selected, **setting._asdict()))
            if selected:
                outer_predictions[SELECTED_MODEL] = p
                if held_out == DEMO_BATTERY:
                    demo_bundle = dict(
                        schema=1, family=setting.family, hidden=int(setting.hidden), epoch=int(setting.epoch),
                        dropout=DROPOUT, capacity_mean=mean, capacity_scale=scale, band_width=width,
                        eol_ah=EOL_AH, window=WINDOW, classes=list(BANDS), training_batteries=development_ids,
                        held_out_battery=held_out, seeds=list(SEEDS), weights=states,
                    )
        predictions.extend(prediction_rows(held_out, test, outer_predictions, width))
        print(f'{held_out} held out. Bands end at {width} and {2 * width}. '
              f'Inner validation selected {chosen.family} ({int(chosen.hidden)} units, '
              f'{int(chosen.epoch)} epochs).', flush=True)

    if demo_bundle is None:
        raise ValueError(f'The demo needs an observed endpoint for {DEMO_BATTERY}.')
    return pd.concat(predictions, ignore_index=True), all_scores, all_settings, audit, demo_bundle


def write_demo_inputs(battery):
    by_cycle = {cycle: window for cycle, window in zip(battery.cycles, battery.windows)}
    records = []
    for cycle in DEMO_CYCLES:
        window_id = f'{DEMO_BATTERY}_cycle_{cycle}'
        cycle_numbers = range(cycle - WINDOW + 1, cycle + 1)
        records.extend((window_id, c, value) for c, value in zip(cycle_numbers, by_cycle[cycle]))
    pd.DataFrame(records, columns=['window_id', 'cycle', 'capacity_ah']).to_csv(DEMO_INPUT, index=False)


def evaluation_tables(predictions):
    rows, confusions = [], []
    for (battery, model), fold in predictions.groupby(['battery_id', 'model']):
        y = pd.Categorical(fold.true_band, categories=BANDS).codes
        p = pd.Categorical(fold.predicted_band, categories=BANDS).codes
        rows.append(dict(battery_id=battery, model=model, windows=len(y), **classification_metrics(y, p)))
        matrix = confusion_matrix(y, p, labels=CLASSES)
        for i, actual in enumerate(BANDS):
            for j, predicted in enumerate(BANDS):
                confusions.append(dict(battery_id=battery, model=model, actual=actual,
                                       predicted=predicted, windows=int(matrix[i, j])))
    detail = pd.DataFrame(rows)
    summary = (detail.groupby('model', as_index=False)
               .agg(accuracy=('accuracy', 'mean'), macro_f1=('macro_f1', 'mean'),
                    low_recall=('low_recall', 'mean'), two_band_errors=('two_band_errors', 'sum'),
                    windows=('windows', 'sum')).sort_values('macro_f1', ascending=False, ignore_index=True))
    return detail, summary, pd.DataFrame(confusions)


def run():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    batteries = load_batteries()
    labeled = [name for name, battery in batteries.items() if battery.first_crossing is not None]
    archived = pd.read_csv(ROOT / 'regression' / 'artifacts' / 'predictions.csv')
    v2 = archived[archived.model == 'RNN_capacity'].groupby(['battery_id', 'cycle']).prediction.mean()
    forecasts, tuning, settings, audit, demo_bundle = fit_outer_folds(batteries, labeled, v2)
    detail, summary, confusion = evaluation_tables(forecasts)

    forecasts.to_csv(RESULTS / 'predictions.csv', index=False)
    detail.to_csv(RESULTS / 'metrics_per_battery.csv', index=False)
    summary.to_csv(RESULTS / 'metrics_summary.csv', index=False)
    confusion.to_csv(RESULTS / 'confusion_matrix.csv', index=False)
    pd.DataFrame(tuning).to_csv(RESULTS / 'inner_validation.csv', index=False)
    pd.DataFrame(settings).to_csv(RESULTS / 'model_selection.csv', index=False)
    pd.DataFrame(audit).to_csv(RESULTS / 'bands_by_fold.csv', index=False)
    (forecasts[forecasts.model == SELECTED_MODEL].groupby(['battery_id', 'true_band']).size()
     .rename('windows').to_csv(RESULTS / 'class_distribution.csv'))
    (RESULTS / 'protocol.json').write_text(json.dumps(dict(
        eol_ah=EOL_AH, window=WINDOW, classes=list(BANDS), band_width_search_step=BAND_STEP,
        families=list(FAMILIES), hidden_sizes=HIDDEN_SIZES, candidate_epochs=EPOCHS, seeds=SEEDS,
        batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        dropout=DROPOUT, gradient_clip=GRADIENT_CLIP, loss='CrossEntropyLoss',
        selection='Whole-cell validation macro-F1, then accuracy, then smaller epoch and hidden size.',
        scoring='Probability ensemble of three seeds. Average macro-F1 and accuracy across held-out cells.',
    ), indent=2) + '\n', encoding='utf-8')
    torch.save(demo_bundle, CHECKPOINT)
    write_demo_inputs(batteries[DEMO_BATTERY])
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    run()
