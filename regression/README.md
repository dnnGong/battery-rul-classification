# Presentation-era regression reference

Version 2 predicted the number of discharges until a cell reached 1.4 Ah. Its feature screening helped select capacity and its recurrent comparison motivated the final classifier. The [Version 2 report](Version_2_Report.pdf) describes that earlier regression experiment.

The CSVs in `artifacts/` are the original feature comparisons, supervised forecasts and scores carried into the submission. The final classification code uses the held-out capacity RNN predictions in `artifacts/predictions.csv` for the regression-to-band reference. The age-based and logistic baselines and the direct recurrent classifiers are fitted by the final classification code.

With the root environment installed, the earlier feature screening and regression can be rerun on the same bundled data.

```sh
python regression/run_experiments.py
```

This writes regression results and saved weights into `regression/artifacts/`. The root demo loads the final classification checkpoint from `checkpoints/`.
