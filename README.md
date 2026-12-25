# Single-cell transcriptomics

**Can expression profiles separate three simulated neural cell types?**

**560 of 600 cells** passed the depth filter. The adjusted Rand index was 0.952 and eight cells received the wrong marker label. The cluster map shows why a two-dimensional view alone is insufficient.

![Can expression profiles separate three simulated neural cell types? Synthetic demonstration.](figure.png)

## Approach

Filter cells below 60 counts. Use Scanpy for total-count normalization to 10,000 and log transformation. Apply PCA and fit k-means to ten components. Annotate clusters by their strongest mean marker set, then compare with the withheld class column.

[Executed notebook](walkthrough.ipynb) · [Analysis code](analysis.py) · [Tests](test_analysis.py) · [Input](data.csv) · [Output](results.csv)

## Data and assumptions

Seed 107. Each row is a simulated cell with a truth label, nine marker genes and 111 background features. Every fifteenth cell has low depth. Results retain original cell IDs, a cluster index, inferred label, truth and two coordinates. Cluster IDs have no intrinsic ordering.

## Reproduce the example

Use Python 3.12 in a virtual environment. Run these commands from the repository root. The script regenerates the example from its source and overwrites the two CSV files and chart.

```bash
python -m pip install -r requirements.txt
python analysis.py
python -m pytest -q test_analysis.py
```

The notebook uses the same functions. Open it with a Jupyter client using that environment. Small numerical differences can occur across platforms.

## Interpretation limits

The number of classes is known. The same marker sets shape the simulation and guide annotation, making this an optimistic test. Real studies require donor-aware validation and checks for mixed cell populations.

---

[Jitendra Singh, PhD, MBA](https://github.com/jitendrasinghphd) · AI-assisted portfolio example using synthetic data. No employer, patient or proprietary records.
