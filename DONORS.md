# Can a classifier recognize cells from a new donor?

A cell-type classifier can look convincing while ignoring rare populations. In this comparison the random forest recovered **zero of 13 Schwann cells and zero of seven T cells** despite 93.0% mean accuracy. Logistic regression recovered 10 and seven, respectively. Seven cells are too few to establish reliable T-cell recognition.

![Macro F1 and per-class recall](donors.png)

[Per-donor metrics](donor_scores.csv) · [Precision and recall](class_scores.csv) · [Logistic confusion matrix](confusion.csv) · [Individual predictions](held_out.csv)

## Study Data

[Baron et al., Cell Systems, 2016](https://doi.org/10.1016/j.cels.2016.08.011) · [NCBI GEO GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133)

This analysis uses the four human pancreatic samples, GSM2230757 through GSM2230760. It retains 8,569 cells and 14 original assigned clusters. Each cell has one study annotation. Agreement measures how well these annotations transfer across donors within this study. The original [PBMC clustering exercise](walkthrough.ipynb) uses a separate tissue and dataset.

## Design

1. Hold out all cells from one donor. Repeat for all four donors. Keep cell identifiers, barcodes and donor numbers out of the features.
2. Scale each cell to 10,000 counts and apply log1p. Rank genes by variance using only the three training donors. Keep the first 300 and apply that same set to the held-out donor. See [genes selected in each fold](fold_genes.csv).
3. Compare the majority class, balanced logistic regression (C = 0.1) and a 100-tree random forest with balanced subsamples. Use fixed settings. No test-fold tuning.
4. Compute scores separately for each donor and average the four scores with equal weight. The recall chart and confusion matrix pool out-of-fold predictions by cell. Confusion matrix rows are study annotations and columns are predictions.

| Classifier | Accuracy | Macro F1 | Macro ROC-AUC, one vs rest |
|---|---:|---:|---:|
| Training majority | 0.193 | 0.023 | 0.500 |
| Logistic regression | 0.970 | 0.892 | 0.998 |
| Random forest | 0.930 | 0.685 | 0.995 |

## What changes the decision?

Macro F1 gives each class equal weight. Logistic regression led on that measure in every donor, ranging from 0.810 to 0.963. The forest ranked cells well by one-vs-rest ROC-AUC, yet rarely chose several rare labels as its highest-scoring class. For epsilon cells it recovered just one of 18 compared with 15 for logistic regression.

I would carry logistic regression forward and review disagreements before using the predictions for population estimates. Of 1,077 ductal cells, 45 were assigned to acinar by logistic regression. Tissue preparation, annotation ambiguity and differences between donors could all contribute. These scores alone cannot identify a cause.

Only four donors contribute independent biological replication. The labels come from the same study's expression analysis. Validation in a separately annotated cohort would be needed to estimate transfer across laboratories. The confidence column is a maximum model score without calibration.

## Reproduce

From the repository root in a clean Python 3.12 environment, run the following commands. The first script downloads and verifies the GEO archive. An existing tar file can also be passed to prepare.py. The raw matrix stays local. For a quick audit, skip both preparation and training and run the tests against the committed predictions.

```bash
python -m pip install -r requirements-donors.txt
python prepare.py
python classify.py
python plot_donors.py
python -m pytest -q test_donors.py
```
