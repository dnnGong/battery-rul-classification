"""Extend Version 1's battery-disjoint, pre-EOL RUL experiment."""
from itertools import permutations
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .feature_analysis import SCREEN_ALPHA, audit_feature_shift, screen_features
    from .models import FEATURES, ROOT, SEEDS, WINDOW, Regressor, metrics
except ImportError:
    from feature_analysis import SCREEN_ALPHA, audit_feature_shift, screen_features
    from models import FEATURES, ROOT, SEEDS, WINDOW, Regressor, metrics

OUT = ROOT / 'regression/artifacts'
THRESHOLD = 1.4
CENSORED = 'B0007'
PRIMARY = 'B0018'
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
EPOCHS = (10, 30, 60, 120)
NEURAL = {
    'MLP_window': ('MLP', (32, 64), 0.001),
    'LSTM_window': ('LSTM', (16, 32), 0.003),
    'LSTM_capacity': ('LSTM', (16, 32), 0.003),
    'RNN_capacity': ('RNN', (16, 32), 0.003),
    'GRU_capacity': ('GRU', (16, 32), 0.003),
    'LSTM_attention_capacity': ('LSTM_attention', (16, 32), 0.003),
}
LINEAR = ('Cycle_count', 'Linear_capacity', 'Linear_latest8', 'Capacity_gap',
          'Ridge_capacity_trend', 'Ridge_window160')
MODEL_NAMES = (*LINEAR, *NEURAL)
DROP = 0.1
CAPACITY = FEATURES.index('capacity_ah')
CUTOFF_VOLTAGE_V = {'B0005': 2.7, 'B0006': 2.5, 'B0007': 2.2, 'B0018': 2.5}


def make_windows(frame):
    """Build features and endpoints without reading a target or a later cycle."""
    frame = frame.sort_values('cycle')
    cycles = frame.cycle.to_numpy(dtype=int)
    if len(cycles) < WINDOW or not np.all(np.diff(cycles) == 1):
        raise ValueError('Expected at least one complete window of consecutive cycles.')
    values = frame[FEATURES].to_numpy(dtype=np.float32)
    x = np.stack([values[end - WINDOW + 1:end + 1] for end in range(WINDOW - 1, len(values))])
    return x, cycles[WINDOW - 1:]


def load_batteries():
    """Keep completed discharges strictly preceding the first measured crossing."""
    table = pd.read_csv(ROOT / 'data/cycle_features.csv')
    all_frames = {name: group.sort_values('cycle') for name, group in table.groupby('battery_id')}
    frames, eol, audit = {}, {}, []
    for battery, frame in all_frames.items():
        crossing = frame.capacity_ah.le(THRESHOLD)
        sustained = crossing & crossing.shift(-1, fill_value=False) & crossing.shift(-2, fill_value=False)
        if crossing.any():
            eol[battery] = int(frame.loc[crossing, 'cycle'].iloc[0])
            frames[battery] = frame[frame.cycle < eol[battery]]
        else:
            frames[battery] = frame
        audit.append(dict(
            battery_id=battery,
            discharge_cycles=len(frame),
            min_capacity_ah=float(frame.capacity_ah.min()),
            cutoff_voltage_v=CUTOFF_VOLTAGE_V[battery],
            first_crossing=eol.get(battery),
            first_three_consecutive=int(frame.loc[sustained, 'cycle'].iloc[0]) if sustained.any() else None,
            pre_eol_windows=len(frames[battery]) - WINDOW + 1 if battery in eol else 0,
            censor_cycle=int(frame.cycle.max()) if battery not in eol else None,
        ))
    if set(frames) - set(eol) != {CENSORED} or len(eol) != 3:
        raise ValueError('This experiment expects three observed endpoints and B0007 censored.')
    return frames, eol, pd.DataFrame(audit)


def latest_capacity(x):
    return x[:, -1, CAPACITY].astype(np.float64)


def linear_features(model_name, x):
    capacity = latest_capacity(x)
    if model_name == 'Linear_capacity':
        return capacity[:, None]
    if model_name == 'Linear_latest8':
        return x[:, -1, :].astype(np.float64)
    if model_name == 'Capacity_gap':
        return np.maximum(0, capacity - THRESHOLD)[:, None]
    if model_name == 'Ridge_capacity_trend':
        history = x[:, :, CAPACITY].astype(np.float64)
        time = np.arange(WINDOW) - (WINDOW - 1) / 2
        slope = history @ time / (time @ time)
        return np.column_stack((capacity, history.mean(axis=1), slope))
    if model_name == 'Ridge_window160':
        return x.reshape(len(x), -1).astype(np.float64)
    raise ValueError(f'Unknown linear feature set: {model_name}')


def train_linear(model_name, x, y, train_lifetimes, *, alpha=None):
    if model_name == 'Cycle_count':
        return float(np.median(train_lifetimes))
    if model_name == 'Capacity_gap':
        estimator = LinearRegression(fit_intercept=False, positive=True)
    elif alpha is None:
        estimator = LinearRegression()
    else:
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return estimator.fit(linear_features(model_name, x), y)


def predict_linear(model_name, model, x, cycles):
    if model_name == 'Cycle_count':
        return np.maximum(0, model - cycles)
    return np.maximum(0, model.predict(linear_features(model_name, x)))


def neural_inputs(model_name, scaler, x):
    scaled = scaler.transform(x.reshape(-1, len(FEATURES))).reshape(x.shape).astype(np.float32)
    # Keep the same LSTM architecture and zero the seven other standardized channels.
    if model_name.endswith('_capacity'):
        other_channels = [i for i in range(len(FEATURES)) if i != CAPACITY]
        scaled[:, :, other_channels] = 0
    return torch.from_numpy(scaled)


def neural_predictions(model, inputs, mean, scale):
    model.eval()
    with torch.inference_mode():
        return np.maximum(0, model(inputs).numpy() * scale + mean)


def train_neural(model_name, hidden, seed, inputs, y, checkpoints):
    """Yield fitted states at the fixed candidate training budgets."""
    family, _, learning_rate = NEURAL[model_name]
    torch.manual_seed(seed)
    model = Regressor(family, hidden, DROP)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    mean, scale = float(y.mean()), float(y.std()) or 1.0
    target = torch.from_numpy(((y - mean) / scale).astype(np.float32))
    shuffle = torch.Generator().manual_seed(seed)
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        for batch in torch.randperm(len(target), generator=shuffle).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(inputs[batch]), target[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        if epoch in checkpoints:
            yield epoch, model, mean, scale


def fit_scaler(frames, batteries):
    # Count each training cycle once, even when it appears in many overlapping windows.
    return StandardScaler().fit(pd.concat([frames[b][FEATURES] for b in batteries]).to_numpy())


def concatenate_training(batteries, samples, eol):
    x = np.concatenate([samples[b][0] for b in batteries])
    y = np.concatenate([eol[b] - samples[b][1] for b in batteries]).astype(np.float32)
    return x, y


def validate_pair(outer, train, val, frames, samples, eol):
    x, y = concatenate_training([train], samples, eol)
    vx, vc = samples[val]
    vy = eol[val] - vc
    scores = []
    for name in ('Ridge_capacity_trend', 'Ridge_window160'):
        for alpha in RIDGE_ALPHAS:
            model = train_linear(name, x, y, [eol[train]], alpha=alpha)
            mae = metrics(vy, predict_linear(name, model, vx, vc))['mae']
            scores.append(dict(model=name, alpha=alpha, hidden=None, epoch=None, seed=0, mae=mae))
    scaler = fit_scaler(frames, [train])
    for name, (_, widths, _) in NEURAL.items():
        train_inputs = neural_inputs(name, scaler, x)
        validation_inputs = neural_inputs(name, scaler, vx)
        for hidden in widths:
            for seed in SEEDS:
                for epoch, model, mean, scale in train_neural(name, hidden, seed, train_inputs, y, EPOCHS):
                    mae = metrics(vy, neural_predictions(model, validation_inputs, mean, scale))['mae']
                    scores.append(dict(model=name, alpha=None, hidden=hidden, epoch=epoch, seed=seed, mae=mae))
    return [dict(held_out=outer, inner_train=train, inner_validation=val, **row) for row in scores]


def choose(scores):
    """Rank settings by mean across seeds within each validation cell, then across cells."""
    keys = ['held_out', 'model', 'alpha', 'hidden', 'epoch']
    cells = scores.groupby(keys + ['inner_validation'], dropna=False, as_index=False).mae.mean()
    ranked = (cells.groupby(keys, dropna=False, as_index=False).mae.mean()
              .sort_values(['mae', 'alpha', 'hidden', 'epoch'], kind='stable'))
    return ranked.drop_duplicates(['held_out', 'model']).rename(columns={'mae': 'inner_macro_mae'})


def refit(outer, dev_ids, selected, frames, samples, eol):
    x, y = concatenate_training(dev_ids, samples, eol)
    run_dir = OUT / 'models' / outer
    run_dir.mkdir(parents=True, exist_ok=True)
    scaler = fit_scaler(frames, dev_ids)
    joblib.dump(scaler, run_dir / 'neural_scaler.joblib')
    for name in LINEAR:
        alpha = (float(selected.loc[name, 'alpha']) if name.startswith('Ridge_') else None)
        model = train_linear(name, x, y, [eol[b] for b in dev_ids], alpha=alpha)
        joblib.dump(model, run_dir / f'{name}.joblib')
    for name in NEURAL:
        hidden = int(selected.loc[name, 'hidden'])
        epoch = int(selected.loc[name, 'epoch'])
        inputs = neural_inputs(name, scaler, x)
        for seed in SEEDS:
            _, model, mean, scale = next(train_neural(name, hidden, seed, inputs, y, (epoch,)))
            torch.save(dict(weights=model.state_dict(), hidden=hidden, epoch=epoch, mean=mean, scale=scale),
                       run_dir / f'{name}_{seed}.pt')


def replay(outer, name, seed, x, cycles):
    run_dir = OUT / 'models' / outer
    if name in NEURAL:
        ckpt = torch.load(run_dir / f'{name}_{seed}.pt', map_location='cpu', weights_only=True)
        scaler = joblib.load(run_dir / 'neural_scaler.joblib')
        model = Regressor(NEURAL[name][0], ckpt['hidden'], DROP)
        model.load_state_dict(ckpt['weights'])
        return neural_predictions(model, neural_inputs(name, scaler, x), ckpt['mean'], ckpt['scale'])
    model = joblib.load(run_dir / f'{name}.joblib')
    return predict_linear(name, model, x, cycles)


def seed_predictions(outer, x, cycles):
    for name in MODEL_NAMES:
        for seed in SEEDS if name in NEURAL else [0]:
            yield name, seed, replay(outer, name, seed, x, cycles)


def save_results(frames, samples, eol):
    scores, details = [], []
    for battery in sorted(eol):
        x, cycles = samples[battery]
        y = eol[battery] - cycles
        for name, seed, p in seed_predictions(battery, x, cycles):
            details.extend(dict(battery_id=battery, model=name, seed=seed, cycle=int(c),
                                true_rul=int(truth), prediction=float(pred))
                           for c, truth, pred in zip(cycles, y, p))
            for stage, mask in [('all', y > 0), ('1 to 20', y <= 20), ('over 20', y > 20)]:
                scores.append(dict(battery_id=battery, model=name, seed=seed, stage=stage,
                                   **metrics(y[mask], p[mask])))
    pd.DataFrame(details).to_csv(OUT / 'predictions.csv', index=False)
    pd.DataFrame(scores).to_csv(OUT / 'metrics_per_seed.csv', index=False)
    cells = pd.DataFrame(scores).groupby(['battery_id', 'model', 'stage'], as_index=False).agg(
        mae=('mae', 'mean'), rmse=('rmse', 'mean'), bias=('bias', 'mean'), windows=('n', 'first'),
        mae_seed_sd=('mae', lambda v: v.std(ddof=0)))
    cells.to_csv(OUT / 'metrics_per_battery.csv', index=False)
    macro = cells.groupby(['model', 'stage'], as_index=False)[['mae', 'rmse', 'bias']].mean()
    macro.to_csv(OUT / 'metrics_macro.csv', index=False)

    # Use the frozen B0005+B0006 fits from the B0018 fold on the censored fourth battery.
    # The end of observation is used only to check predictions retrospectively.
    x, cycles = samples[CENSORED]
    bound = int(frames[CENSORED].cycle.max()) + 1 - cycles
    details = []
    for name, seed, p in seed_predictions(PRIMARY, x, cycles):
        details.extend(dict(model=name, seed=seed, cycle=int(c), min_rul=int(b), prediction=float(pred))
                       for c, b, pred in zip(cycles, bound, p))
    censored = pd.DataFrame(details)
    censored.to_csv(OUT / 'censored_predictions.csv', index=False)
    ensemble = censored.groupby(['model', 'cycle', 'min_rul'], as_index=False).prediction.mean()
    ensemble['below_bound'] = ensemble.prediction < ensemble.min_rul
    ensemble['shortfall'] = np.maximum(0, ensemble.min_rul - ensemble.prediction)
    check = ensemble.groupby('model', as_index=False).agg(
        windows=('cycle', 'size'), below_bound=('below_bound', 'sum'), mean_shortfall=('shortfall', 'mean'))
    check.to_csv(OUT / 'censored_summary.csv', index=False)
    print(macro[macro.stage == 'all'].sort_values('mae').to_string(index=False), flush=True)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    frames, eol, audit = load_batteries()
    samples = {name: make_windows(frame) for name, frame in frames.items()}
    audit.to_csv(OUT / 'endpoint_audit.csv', index=False)
    folds = {battery: sorted(set(eol) - {battery}) for battery in sorted(eol)}
    protocol = dict(
        task='Forecast after the current discharge and strictly before the first observed EOL.',
        eol_threshold_ah=THRESHOLD, endpoint_included=False, window=WINDOW, features=FEATURES,
        outer_holdout_to_development_ids=folds, seeds=SEEDS, neural=NEURAL,
        ridge_alpha=RIDGE_ALPHAS, candidate_epochs=EPOCHS, stages=['1 to 20', 'over 20'],
        selection='Swap the two development cells for inner validation and average MAE across cells and seeds.',
        refit='Refit the chosen settings on both development cells, then predict the outer cell for all seeds.',
        censor_check='B0007 lower bound is 169 minus current cycle. Use frozen B0005+B0006 fits.',
        feature_screen='Compare single-input Ridge regressions and drop-one refits on the latest '
                       'discharge, using only each fold’s development batteries. '
                       'Capacity is the fixed Version 1 input for the controlled architecture comparison.',
        feature_screen_ridge_alpha=SCREEN_ALPHA,
        scope='Retrospective extension on the previously inspected Version 1 cohort.',
    )
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    screen_features(folds, frames, samples, eol)
    audit_feature_shift(folds, frames, samples)

    scores = []
    for outer, dev_ids in folds.items():
        for train, val in permutations(dev_ids):
            scores.extend(validate_pair(outer, train, val, frames, samples, eol))
        print(f'Validated both directions with {outer} held out.', flush=True)
    scores = pd.DataFrame(scores)
    selected = choose(scores)
    scores.to_csv(OUT / 'inner_scores.csv', index=False)
    selected.to_csv(OUT / 'selected_settings.csv', index=False)
    for outer, dev_ids in folds.items():
        choices = selected[selected.held_out == outer].set_index('model')
        refit(outer, dev_ids, choices, frames, samples, eol)
    print('All settings selected and refitted. Evaluating the held-out batteries.', flush=True)
    save_results(frames, samples, eol)


if __name__ == '__main__':
    run()
