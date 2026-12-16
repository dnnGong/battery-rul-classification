"""Recurrent classifiers and classification checkpoint I/O."""
import numpy as np
import torch
from torch import nn

from .config import (
    BANDS, BATCH_SIZE, DROPOUT, EOL_AH, GRADIENT_CLIP, LEARNING_RATE,
    WEIGHT_DECAY, WINDOW,
)


class BatteryClassifier(nn.Module):
    def __init__(self, family, hidden, dropout=DROPOUT):
        super().__init__()
        self.family = family
        recurrent = {'RNN': nn.RNN, 'GRU': nn.GRU, 'LSTM': nn.LSTM, 'LSTM_attention': nn.LSTM}
        self.recurrent = recurrent[family](input_size=1, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, len(BANDS)))
        if family == 'LSTM_attention':
            self.key = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        sequence, _ = self.recurrent(x)
        summary = sequence[:, -1]
        if self.family == 'LSTM_attention':
            # Luong-style general score, with the last LSTM state as the query.
            scores = torch.bmm(self.key(sequence), summary.unsqueeze(-1))
            summary = (scores.softmax(dim=1) * sequence).sum(dim=1)
        return self.head(summary)


def model_input(windows, mean, scale):
    normalized = ((windows - mean) / scale).astype(np.float32)
    return torch.from_numpy(normalized).unsqueeze(-1)


def train_at_epochs(family, hidden, seed, x, labels, epochs):
    """Yield the model at each candidate training budget."""
    torch.manual_seed(seed)
    model = BatteryClassifier(family, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_function = nn.CrossEntropyLoss()
    targets = torch.from_numpy(labels.astype(np.int64))
    shuffle = torch.Generator().manual_seed(seed)
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for batch in torch.randperm(len(targets), generator=shuffle).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x[batch]), targets[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            optimizer.step()
        if epoch in epochs:
            yield epoch, model


@torch.inference_mode()
def probabilities(model, windows):
    model.eval()
    return model(windows).softmax(dim=1).numpy()


def predict_checkpoint(path, windows):
    """Load CPU weights and average the saved models' class probabilities."""
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle['schema'] != 1 or bundle['classes'] != list(BANDS):
        raise ValueError('Unexpected checkpoint format or class order.')
    if bundle['window'] != WINDOW or bundle['eol_ah'] != EOL_AH:
        raise ValueError('The checkpoint expects a different input window or EOL threshold.')
    x = model_input(windows, bundle['capacity_mean'], bundle['capacity_scale'])
    models = []
    for state in bundle['weights']:
        model = BatteryClassifier(bundle['family'], bundle['hidden'], bundle['dropout'])
        model.load_state_dict(state)
        models.append(probabilities(model, x))
    return np.mean(models, axis=0), bundle
