# Phase 3: contextual synthetic benchmark

Source: Edgar Lopez-Rojas / BankSim, *Synthetic data from a financial payment system*,
https://www.kaggle.com/datasets/ealaxi/banksim1 (flat CSV, not network edge CSV).
Reference: Lopez-Rojas and Axelsson, *BankSim: A bank payments simulator for fraud detection research* (2014).
The original ntnu-testimon download returned HTTP 403; the ealaxi dataset API succeeded.
CSV SHA-256: e37006f76d993bfaec3a02d717b4f0bdc1ebfa5d36449e91fb7c07e225278377.
The data is synthetic; it is not a new real-world banking dataset. Do not mix scores with the OpenML benchmark.
Raw records and trained binaries are not redistributed. Check source reuse terms before redistribution.

## Reproduce
```powershell
python -m pip install -r requirements.txt
python -m src.banksim --download
python -m unittest discover -s tests -v
```
Or download bs140513_032310.csv manually from Kaggle and use
`python -m src.banksim --input path/to/bs140513_032310.csv`.
The generated feature pickle is local only; do not deserialize untrusted pickles.

## Modeling design
- 180 simulated days, split by day: 0–107 train; 108–143 validation; 144–179 test.
- Each transaction has amount/category features and only strictly earlier days' customer, merchant and customer–merchant history. Within-day event order is unknown.
- Historical features include transaction counts, average amount over 7/30 days, cumulative prior counts, spending relative to historical mean, and new customer–merchant relationship.
- History uses no fraud labels, raw demographics or raw IDs as predictors. Age and gender are excluded; excluding them does not establish fairness.
- The same model family and settings are used in an amount/category vs. history ablation. Preprocessing fit on training only. Class weighting is fitted using training labels only.
- Select by validation average precision; operating point chosen by validation F1.
- Test period is retrospective once examined. Synthetic results are not evidence of real-world predictive performance; simulator patterns can be easier than actual fraud.
- SQL daily category aggregates are reconciled to validated rows.

## Measured results
On the 36-day test split, amount/category average precision was 0.794599 and history model average precision was 0.918760. The history model detected 1,163 of 1,440 frauds with 135 false positives; the comparison model detected 957 with 173 false positives.
This is a controlled ablation on simulated data, not evidence of a production gain.
All 8 pipeline tests passed, including strict-day history, prefix-invariance and label-independence tests.
