"""Reproduce the study analysis. Run from the repository root."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SEA, GOLD, RED, GRAY = "#142f49", "#007f78", "#c77b17", "#bd4961", "#637789"


def canvas(kicker, title):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlepad": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c7d4dc",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.axisbelow": True,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6))
    fig.subplots_adjust(left=0.093, right=0.95, top=0.70, bottom=0.18, wspace=0.33)
    fig.text(0.045, 0.92, kicker.upper(), color=SEA, weight="bold", fontsize=11)
    fig.text(0.95, 0.92, "STUDY DATA", color=GRAY, ha="right", fontsize=10)
    fig.text(0.045, 0.815, title, weight="bold", fontsize=21)
    for ax in (a, b):
        ax.grid(axis="y", color="#e6edf0")
    return fig, a, b


def finish(fig, note):
    fig.text(0.045, 0.032, note, fontsize=10, color=GRAY)
    fig.savefig("figure.png", dpi=135, facecolor="white")
    plt.close(fig)


from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


def run():
    x = pd.read_csv("data.csv", index_col=0)
    labels = x.pop("label")
    z = PCA(n_components=20, svd_solver="full").fit_transform(x)
    r = pd.DataFrame(z[:, :2], columns=["PC1", "PC2"], index=x.index)
    fig, a, b = canvas(
        "04    /    Single-cell transcriptomics",
        "How sensitive are PBMC clusters to resolution?",
    )
    scores = []
    for k in range(4, 15):
        y = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(z)
        r[f"k{k}"] = y
        scores.append(adjusted_rand_score(labels, y))
    r["reference"] = labels
    r.to_csv("results.csv")
    a.scatter(r.PC1, r.PC2, c=r.k10, cmap="tab10", s=13, alpha=0.8)
    a.set(title="Ten clusters in the PCA projection", xlabel="PC1", ylabel="PC2")
    b.plot(range(4, 15), scores, "o-", color=SEA)
    b.set(
        title="Agreement with reference labels",
        xlabel="Number of clusters",
        ylabel="Adjusted Rand index",
        ylim=(0, 1),
    )
    finish(
        fig,
        "10x Genomics / Scanpy PBMC subset    •    700 cells from one donor. Clustering uses 20 components, with two displayed.",
    )
    return r


if __name__ == "__main__":
    print(run().head())
