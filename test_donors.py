import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.metrics import f1_score
from classify import transform, select


def test_feature_selection_excludes_unseen_cells():
    x = csr_matrix([[1., 1.], [2., 1.], [3., 5000.]])
    assert select(x, [0,1], 1).tolist() == [0]
    assert select(x, [0,1,2], 1).tolist() == [1]


def test_scaling_is_cell_local():
    x = transform(csr_matrix([[1.,3.],[2.,6.]]))
    np.testing.assert_allclose(x[0].toarray(), x[1].toarray())


def test_zero_library_is_rejected():
    with pytest.raises(ValueError):
        transform(csr_matrix([[1.,0.],[0.,0.]]))


def test_fold_coverage_and_metrics():
    d = pd.read_csv("held_out.csv")
    assert d.cell.nunique() == 8569
    assert d.groupby("cell").donor.nunique().eq(1).all()
    assert d.groupby(["cell","model"]).size().eq(1).all()
    assert d.confidence.between(0,1).all()
    s = pd.read_csv("donor_scores.csv")
    assert len(s) == 12
    for row in s.itertuples():
        part = d[(d.model == row.model) & (d.donor == row.donor)]
        assert len(part) == row.n and part.label.nunique() == 14
        assert np.isclose(row.accuracy, part.label.eq(part.predicted).mean())
        assert np.isclose(row.macro_f1, f1_score(part.label, part.predicted, average="macro"))


def test_confusion_matches_predictions():
    d = pd.read_csv("held_out.csv").query("model == 'Logistic'")
    cm = pd.read_csv("confusion.csv", index_col=0)
    np.testing.assert_array_equal(pd.crosstab(d.label,d.predicted), cm)
