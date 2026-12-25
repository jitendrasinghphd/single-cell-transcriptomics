import pytest
from analysis import *

x = pd.read_csv("data.csv")
r = pd.read_csv("results.csv")


def test_0():
    assert len(r) == 700 and x.barcode.is_unique


def test_1():
    assert all(r[f"k{k}"].nunique() == k for k in range(4, 15))


def test_2():
    assert r.reference.equals(x.label)
