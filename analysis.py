"""Reproduce the synthetic study. Run from the repository root."""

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
    fig.text(0.95, 0.92, "SYNTHETIC DATA", color=GRAY, ha="right", fontsize=10)
    fig.text(0.045, 0.815, title, weight="bold", fontsize=21)
    for ax in (a, b):
        ax.grid(axis="y", color="#e6edf0")
    return fig, a, b


def finish(fig, note):
    fig.text(0.045, 0.032, note, fontsize=10, color=GRAY)
    fig.savefig("figure.png", dpi=135, facecolor="white")
    plt.close(fig)


import scanpy as sc
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.decomposition import PCA


def simulate():
    rng = np.random.default_rng(107)
    groups = ["Astrocyte", "Neuron", "Microglia"]
    markers = [
        "GFAP",
        "AQP4",
        "ALDH1L1",
        "RBFOX3",
        "SNAP25",
        "MAP2",
        "P2RY12",
        "CX3CR1",
        "AIF1",
    ]
    genes = markers + [f"other_{i}" for i in range(111)]
    labels = rng.integers(0, 3, size=600)
    mu = rng.lognormal(0, 0.65, (600, 120))
    mu[:, :9] += 9 * (labels[:, None] == np.arange(9) // 3)
    mu *= rng.lognormal(0, 0.35, (600, 1))
    mu[::15] *= 0.08
    frame = pd.DataFrame(rng.poisson(mu), columns=genes)
    frame.insert(0, "truth", np.array(groups)[labels])
    return frame, groups


def prepare(counts):
    keep = counts.sum(axis=1) >= 60
    ad = sc.AnnData(counts.loc[keep].to_numpy(dtype=float, copy=True))
    sc.pp.normalize_total(ad, target_sum=10000)
    sc.pp.log1p(ad)
    return keep, ad.X


def cluster(x):
    pcs = PCA(n_components=10, svd_solver="full").fit_transform(x)
    labels = KMeans(n_clusters=3, random_state=12, n_init=20).fit_predict(pcs)
    return pcs, labels


def run():
    df, groups = simulate()
    df.to_csv("data.csv", index_label="cell")
    counts = df.drop(columns="truth")
    keep, x = prepare(counts)
    pcs, labels = cluster(x)
    means = np.stack([x[labels == i, :9].mean(0) for i in range(3)])
    names = np.array(groups)[means.reshape(3, 3, 3).mean(2).argmax(1)]
    r = pd.DataFrame(
        {
            "truth": df.loc[keep, "truth"],
            "cluster": labels,
            "label": names[labels],
            "PC1": pcs[:, 0],
            "PC2": pcs[:, 1],
        }
    )
    r.to_csv("results.csv", index_label="cell")
    score = adjusted_rand_score(r.truth, r.cluster)
    fig, a, b = canvas(
        "04    /    Single-cell transcriptomics",
        "Do expression clusters recover the simulated cell types?",
    )
    for label, col in zip(groups, [SEA, INK, GOLD]):
        sub = r[r.label == label]
        a.scatter(sub.PC1, sub.PC2, color=col, label=label, s=13, alpha=0.72)
    a.legend(loc="best", fontsize=9, frameon=True)
    a.set(title="Cells after depth filtering", xlabel="PC 1", ylabel="PC 2")
    b.grid(False)
    b.imshow(means, cmap="GnBu", aspect="auto")
    b.set(
        yticks=range(3),
        yticklabels=names,
        xticks=range(9),
        xticklabels=counts.columns[:9],
        title="Mean log expression by cluster",
    )
    b.tick_params(axis="x", labelrotation=48, labelsize=9)
    for (i, j), v in np.ndenumerate(means):
        b.text(
            j,
            i,
            f"{v:.1f}",
            ha="center",
            va="center",
            color="white" if v > 4 else INK,
            fontsize=9,
        )
    finish(
        fig,
        f"{len(r)} of 600 cells retained  •  Adjusted Rand index {score:.3f}  •  Marker genes were built into the simulation and are used for annotation.",
    )
    return pd.crosstab(r.truth, r.label)


if __name__ == "__main__":
    print(run().to_string(index=False))
