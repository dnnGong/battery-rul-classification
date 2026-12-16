"""Experiment settings and paths relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'cycle_features.csv'
RESULTS = ROOT / 'results'
CHECKPOINT = ROOT / 'checkpoints' / 'battery_band_classifier.pt'
DEMO_INPUT = ROOT / 'demo' / 'sample_windows.csv'
DEMO_BATTERY = 'B0018'
DEMO_CYCLES = (25, 50, 80)

EOL_AH = 1.4
WINDOW = 20
BAND_STEP = 10
BANDS = ('LOW', 'MEDIUM', 'HIGH')

FAMILIES = ('RNN', 'GRU', 'LSTM', 'LSTM_attention')
HIDDEN_SIZES = (16, 32)
EPOCHS = (15, 30, 60)
SEEDS = (42, 7, 123)
BATCH_SIZE = 32
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.0001
DROPOUT = 0.1
GRADIENT_CLIP = 5.0
