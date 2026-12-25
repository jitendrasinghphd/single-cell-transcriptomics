from analysis import *


def test_filter():
    counts = simulate()[0].drop(columns="truth")
    keep, x = prepare(counts)
    assert 490 < keep.sum() < 590
    assert np.allclose(np.expm1(x).sum(1), 10000)


def test_blind_clustering():
    r = pd.read_csv("results.csv")
    assert r.cluster.nunique() == 3
    assert adjusted_rand_score(r.truth, r.cluster) > 0.6
    assert (r.truth == r.label).mean() > 0.7
