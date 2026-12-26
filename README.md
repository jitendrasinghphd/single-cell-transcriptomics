# Single-cell transcriptomics

## Cell classification across donors

**Can a model recognize cells from a donor it has never seen?** Logistic regression averaged 97.0% accuracy and 0.892 macro F1 across four held-out donors. A random forest averaged 93.0% accuracy but missed all 13 Schwann cells and all seven T cells.

![Accuracy and rare cell performance across donors](donors.png)

[Study design and results](DONORS.md) · [Classification code](classify.py) · [Confusion matrix](confusion.csv) · [Tests](test_donors.py)

This analysis uses 8,569 human pancreatic cells from [GEO GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133). It measures agreement with study annotations. The separate analysis below examines clustering in blood cells.

## PBMC clustering within one donor

**Does choosing ten clusters recover ten reference labels?**

Ten clusters gave an adjusted Rand index of **0.488**. Nine clusters gave **0.603**. Matching the number of reference labels did not maximize agreement.

![Does choosing ten clusters recover ten reference labels?](figure.png)

[Notebook](walkthrough.ipynb) · [Analysis](analysis.py) · [Tests](test_analysis.py) · [Input](data.csv) · [Results](results.csv)

## Study Data

[10x Genomics PBMCs, donor A](https://www.10xgenomics.com/datasets/fresh-68-k-pbm-cs-donor-a-1-standard-1-1-0) via [Scanpy](https://scanpy.readthedocs.io/en/stable/generated/scanpy.datasets.pbmc68k_reduced.html). Export of scanpy.datasets.pbmc68k_reduced().to_df() in Scanpy 1.12.6 with bulk_labels attached as label. The bundled matrix contains 700 cells and 765 preprocessed features.

## Method

Remove reference annotations before PCA. Cluster the first 20 components using k-means with 20 starts and seed 42. Compare partitions for k from 4 to 14 against the supplied labels.

## Interpretation

The labels are annotations from the same dataset. This is a within-donor sensitivity check and does not validate cell identities across donors.

## Reproduce the analysis

Use Python 3.12 in a virtual environment from the repository root. The included data are sufficient to regenerate results.csv and figure.png.

```bash
python -m pip install -r requirements.txt
python analysis.py
python -m pytest -q test_analysis.py
```

The executed notebook uses the same analysis. Small numerical differences can occur across platforms.

---

[Jitendra Singh, PhD, MBA](https://github.com/jitendrasinghphd) · AI-assisted portfolio analysis of published material.
