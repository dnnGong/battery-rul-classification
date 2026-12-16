# Battery remaining-life classification

After a lithium-ion battery completes a discharge, this project predicts whether the battery has **LOW**, **MEDIUM**, or **HIGH** remaining life. End of life is the first recorded discharge with capacity at or below **1.4 Ah**. A forecast uses the current capacity measurement and the 19 measurements before it.

The presentation compared regression models that output a cycle count. Following the presentation feedback, we trained classifiers that return a life band and three class probabilities. The [regression directory](regression/README.md) contains the earlier feature screen, model code and results.

## Set up and run the demo

Use Python 3.13 from the repository root. The package was tested with Python 3.13.5 and PyTorch 2.15.0 on CPU.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

[Download the pretrained classifier](checkpoints/battery_band_classifier.pt?raw=true) from the public repository. A clone or unpacked submission bundle already contains `checkpoints/battery_band_classifier.pt`. The checkpoint includes the CPU weights, the training capacity mean and scale, the band boundaries and the model settings. The demo loads it and reads [three B0018 example windows](demo/sample_windows.csv). It prints the classes and probabilities and writes [results/demo_predictions.csv](results/demo_predictions.csv).

| Example window ends at | Observed remaining life | Demo prediction |
|---|---:|---|
| B0018, discharge 25 | 72 cycles | HIGH |
| B0018, discharge 50 | 47 cycles | MEDIUM |
| B0018, discharge 80 | 17 cycles | LOW |

The saved model was fitted on B0005 and B0006. It selected the RNN with 32 hidden units and 15 training epochs through validation on those two cells. The examples and the full B0018 test fold use the resulting model. The demo CSV contains an ID, cycle number and measured capacity in Ah for each of 20 consecutive pre-EOL discharges per window. Use `python demo.py --input path/to/windows.csv` for a CSV with the same columns.

## Choose the life bands

We searched band widths in increments of 10 cycles. For a candidate width *w*, the bands were 1 through *w*, *w* + 1 through 2*w*, and above 2*w*. We chose the width with class counts closest to one third each by squared deviation. Ties favored the smaller width. Each inner fit and each outer refit chose its width from its own training labels. All three outer folds selected **30 cycles**, giving the following distribution across the held-out windows.

| Label | Actual remaining discharges | Windows |
|---|---:|---:|
| LOW | 1–30 | 90 |
| MEDIUM | 31–60 | 90 |
| HIGH | 61 or more | 91 |

The integer bands help translate a forecast into an estimate of how soon a battery needs attention. Their boundaries reflect this cohort's distribution. [Fold boundaries](results/bands_by_fold.csv) · [Per-battery label counts](results/class_distribution.csv)

## Reproduce the experiment

```sh
python -m src.main
python demo.py
python -m src.check_censored
python -m src.verify
```

`src/main.py` trains and evaluates the models, writes the results and rebuilds the demo checkpoint. All commands use the included cycle table. The sample inputs for the demo use capacities through their endpoint. On each V2 feature screen, capacity is evaluated on the two development batteries. The [archived comparison](regression/artifacts/feature_summary.csv) ranked it first on average, with discharge energy close behind. Every classifier in the recurrent comparison uses the same capacity history.

- **Split.** Hold out one complete cell from B0005, B0006 and B0018. Let the other two take turns as inner training and validation cells. Choose settings on mean validation macro-F1, break ties by accuracy, then prefer the smaller training budget and width. Refit on the two development cells before scoring the held-out cell. Capacity normalization uses each training discharge once.
- **Models.** Fit a one-layer RNN, GRU, LSTM or LSTM with temporal attention. Each maps a 20 × 1 input to three logits. The attention version adapts the Luong general score using the final LSTM state as the query. Baselines use the most common training band, cycle count, logistic regression on the latest capacity and the archived V2 RNN regression forecast mapped into the same bands.
- **Training.** Search hidden sizes 16 and 32 and budgets of 15, 30 and 60 epochs. Use cross-entropy, Adam with learning rate 0.003 and weight decay 0.0001, batch size 32, dropout 0.1 and gradient clipping at 5. Average the probabilities from seeds 42, 7 and 123, then choose the class with the highest mean probability. See [config.py](src/config.py) for the settings.
- **Scoring.** Give each held-out battery equal weight. Report accuracy, macro-F1, LOW recall and the count of predictions two bands away from the true class. The `CV_selected_recurrent` row evaluates the rule that also chooses the architecture using only the development cells. [Individual forecasts](results/predictions.csv) · [Per-cell scores](results/metrics_per_battery.csv) · [Confusion counts](results/confusion_matrix.csv) · [Validation scores](results/inner_validation.csv)

### Held-out classification results

| Model | Mean accuracy | Mean macro-F1 | Mean LOW recall |
|---|---:|---:|---:|
| V2 RNN regression mapped into bands | 89.59% | 0.886 | 98.89% |
| RNN classifier | 87.11% | 0.867 | 88.89% |
| Latest-capacity logistic regression | 86.01% | 0.849 | 94.44% |
| Inner-validation-selected recurrent classifier | 84.51% | 0.837 | 88.89% |
| GRU classifier | 84.51% | 0.835 | 90.00% |
| LSTM classifier with attention | 83.94% | 0.823 | 93.33% |
| LSTM classifier | 82.58% | 0.814 | 88.89% |
| Cycle-count baseline | 67.22% | 0.667 | 75.56% |
| Majority baseline | 27.74% | 0.144 | 33.33% |

The RNN had the highest macro-F1 among the directly trained classifiers. Mapping the earlier RNN's cycle forecasts into bands scored higher on this cohort. The direct classifier provides the categorical output requested in the presentation feedback. [Unrounded results](results/metrics_summary.csv)

### Limits and the fourth battery

The 271 supervised windows overlap and come from three observed lifetimes. The cells used a nominal 2 A discharge with cutoff voltages of 2.2 to 2.7 V. A different cutoff can shift the waveform and discharge depth. Cell and protocol variation are intertwined in this cohort. These comparisons use the batteries already examined in the project.

B0007 stayed above 1.4 Ah through its last recorded cycle, 168. At cycle 80 it had at least 89 discharges remaining, which puts it in HIGH at that time. For all 89 windows where the lower bound establishes HIGH, the demo checkpoint predicted a lower band in 40. Across all 149 B0007 windows, 64 predictions fell below the minimum supported class. B0007 is evaluated against its observed lower bound separately from the supervised scores. [B0007 check](results/B0007_lower_bound.csv)

## Data and acknowledgments

The bundled [cycle table](data/cycle_features.csv) contains 636 processed discharges from four NASA cells. Capacity is taken from the source metadata. Waveform features summarize the active discharge. The four-cell [experiment description](data/README_05_06_07_18.txt) lists the cutoffs. The public raw CSV archive is available from Patrick Fleith's Kaggle dataset. To rebuild the bundled table, use the archive version identified by the checksum in [provenance.json](data/provenance.json).

```sh
python -m src.prepare_data /path/to/nasa_battery_kaggle.zip --output rebuilt_cycle_features.csv
```

Battery Data Set by Bhaskar Saha and Kai Goebel, NASA Ames Prognostics Data Repository, 2007. CSV packaging by Patrick Fleith. The recurrent models follow the course's RNN, GRU, LSTM and attention material. OpenAI Codex assisted with implementation, documentation and packaging. [NASA dataset](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) · [Kaggle CSV package](https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset) · [Luong et al. on attention](https://aclanthology.org/D15-1166/) · [PyTorch checkpoint guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
