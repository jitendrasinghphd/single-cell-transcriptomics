"""Compare fixed classifiers by holding out each entire donor."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import normalize
from sklearn.utils.sparsefuncs import mean_variance_axis
from threadpoolctl import threadpool_limits


def transform(counts):
    """Per-cell scaling uses no information from neighboring cells."""
    if counts.data.min() < 0 or np.any(counts.sum(axis=1).A1 == 0):
        raise ValueError("Nonnegative counts with positive library sizes required")
    x = normalize(counts, norm="l1", axis=1)
    x.data = np.log1p(10000 * x.data)
    return x


def select(x, train, k=300):
    variance = mean_variance_axis(x[train], axis=0)[1]
    return np.argsort(-variance, kind="stable")[:k]


def models():
    return {
        "Prior": DummyClassifier(strategy="prior"),
        "Logistic": LogisticRegression(C=0.1, max_iter=800, class_weight="balanced"),
        "Forest": RandomForestClassifier(n_estimators=100, random_state=42,
                                          class_weight="balanced_subsample", n_jobs=2)
    }


def scores(y, pred, prob, labels):
    return dict(accuracy=accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, labels=labels, average="macro", zero_division=0),
                macro_auc=roc_auc_score(y, prob, labels=labels, multi_class="ovr",
                                        average="macro"))


@threadpool_limits.wrap(limits=1)
def run():
    meta = pd.read_csv("cells.csv")
    genes = np.array(Path("genes.txt").read_text().splitlines())
    x = transform(sparse.load_npz("counts.npz"))
    if x.shape != (len(meta), len(genes)) or meta.cell.duplicated().any():
        raise ValueError("Check study dimensions and cell identifiers")
    y = meta.label.to_numpy()
    labels = np.unique(y)
    results, records, features = [], [], []
    for train, test in LeaveOneGroupOut().split(x, y, groups=meta.donor):
        donor = meta.donor.iloc[test].iat[0]
        if donor in meta.donor.iloc[train].values:
            raise ValueError("Donor overlap")
        idx = select(x, train)
        features.append(pd.DataFrame(dict(held_out=donor, gene=genes[idx], rank=np.arange(1,301))))
        for name, model in models().items():
            model.fit(x[train][:, idx], y[train])
            if not np.array_equal(model.classes_, labels):
                raise ValueError("A class is missing from training")
            prob = model.predict_proba(x[test][:, idx])
            pred = labels[prob.argmax(axis=1)]
            results.append(dict(model=name, donor=donor, n=len(test),
                                **scores(y[test], pred, prob, labels)))
            records.append(meta.iloc[test].assign(model=name, predicted=pred,
                                                   confidence=prob.max(axis=1)))
    r = pd.concat(records, ignore_index=True)
    r.to_csv("held_out.csv", index=False, float_format="%.7g")
    pd.concat(features).to_csv("fold_genes.csv", index=False)
    s = pd.DataFrame(results)
    print(s.round(4))
    print(s.groupby("model")[["accuracy", "macro_f1", "macro_auc"]].mean())
    s.to_csv("donor_scores.csv", index=False, float_format="%.8f")
    reports = []
    for name, part in r.groupby("model"):
        report = classification_report(part.label, part.predicted, output_dict=True,
                                       labels=labels, zero_division=0)
        reports.append(pd.DataFrame([dict(model=name, label=l, **report[l]) for l in labels]))
        cm = confusion_matrix(part.label, part.predicted, labels=labels)
        if name == "Logistic":
            pd.DataFrame(cm,index=labels,columns=labels).to_csv("confusion.csv")
    pd.concat(reports).to_csv("class_scores.csv", index=False, float_format="%.6f")
    return s


if __name__ == "__main__":
    run()
