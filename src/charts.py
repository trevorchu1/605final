from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from data_prep import CLASS_ORDER, RATING_COLS, TARGET_BIN

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# Palette: two fixed series colors + neutral inks.
SAT = "#2a78d6"      # satisfied (blue)
DIS = "#eb6834"      # neutral or dissatisfied (orange)
NEG = "#e34948"      # negative values (red)
GRAY = "#b5b3ad"
INK = "#0b0b0b"
INK2 = "#52514e"
DIVERGING = LinearSegmentedColormap.from_list("div", [NEG, "#f1f0ec", SAT])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#86b6ef", SAT, "#184f95"])

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelcolor": INK2,
    "axes.edgecolor": "#d6d4cf",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#ecebe7",
    "grid.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "legend.frameon": False,
})


def _save(fig, name: str):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    return fig


def _pct_labels(ax, bars, values):
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{v:.1%}" if 0.99 < v < 1 else f"{v:.0%}",
                ha="center", va="bottom", fontsize=9, color=INK)


# ---------- overview / cleaning ----------

def target_distribution(df: pd.DataFrame):
    counts = df[TARGET_BIN].map({1: "satisfied", 0: "neutral or dissatisfied"}).value_counts()
    counts = counts.reindex(["neutral or dissatisfied", "satisfied"])
    fig, ax = plt.subplots(figsize=(6, 2.6))
    bars = ax.barh(counts.index, counts.values, color=[DIS, SAT], height=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(v + counts.max() * 0.01, b.get_y() + b.get_height() / 2,
                f"{v:,} ({v / counts.sum():.0%})", va="center", fontsize=9)
    ax.set_xlabel("Passengers (training set)")
    ax.set_xlim(0, counts.max() * 1.25)
    ax.grid(axis="y", visible=False)
    ax.set_title("Target class balance")
    return _save(fig, "01_target_distribution")


def missing_values(miss: pd.DataFrame):
    m = miss[miss["% of rows"] > 0.05].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(m["column"], m["0 = not applicable"], color=SAT, height=0.6, label="0 = not applicable")
    ax.barh(m["column"], m["null values"], left=m["0 = not applicable"], color=DIS,
            height=0.6, label="null")
    for i, (_, r) in enumerate(m.iterrows()):
        total = r["0 = not applicable"] + r["null values"]
        ax.text(total + 60, i, f"{r['% of rows']:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("Rows affected (training set)")
    ax.set_title("Missing and 'not applicable' values")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return _save(fig, "02_missing_values")


def outlier_boxplots(df: pd.DataFrame):
    cols = ["Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]
    fig, axes = plt.subplots(len(cols), 1, figsize=(7, 3.6), sharex=False)
    for ax, col in zip(axes, cols):
        ax.boxplot(df[col].dropna(), vert=False, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#dbe8f8", edgecolor=SAT),
                   medianprops=dict(color=SAT, linewidth=2),
                   whiskerprops=dict(color=INK2), capprops=dict(color=INK2),
                   flierprops=dict(marker="o", markersize=2, markerfacecolor=GRAY,
                                   markeredgecolor="none", alpha=0.4))
        ax.set_xscale("symlog", linthresh=10)
        ax.set_yticks([])
        ax.set_ylabel(col.replace(" in Minutes", ""), rotation=0, ha="right", va="center",
                      fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("Value (symmetric log scale; minutes or miles)")
    axes[0].set_title("Distribution and IQR outliers of skewed numeric columns")
    fig.tight_layout()
    return _save(fig, "03_outliers")


# ---------- EDA ----------

def satisfaction_by_group(df: pd.DataFrame):
    groups = [("Class", CLASS_ORDER), ("Type of Travel", None), ("Customer Type", None)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, (col, order) in zip(axes, groups):
        rates = df.groupby(col, observed=True)[TARGET_BIN].mean()
        if order:
            rates = rates.reindex(order)
        bars = ax.bar(rates.index.astype(str), rates.values, color=SAT, width=0.6)
        _pct_labels(ax, bars, rates.values)
        ax.set_title(col)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=9)
    axes[0].set_ylabel("Share satisfied")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    return _save(fig, "04_satisfaction_by_group")


def rating_means_by_group(df: pd.DataFrame):
    means = df.groupby(TARGET_BIN)[RATING_COLS].mean().T
    means.columns = ["neutral or dissatisfied", "satisfied"]
    means = means.assign(gap=means["satisfied"] - means["neutral or dissatisfied"])
    means = means.sort_values("gap")
    y = np.arange(len(means))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.hlines(y, means["neutral or dissatisfied"], means["satisfied"], color="#d6d4cf", lw=2)
    ax.scatter(means["neutral or dissatisfied"], y, s=45, color=DIS, zorder=3,
               edgecolor="white", linewidth=1.5, label="neutral or dissatisfied")
    ax.scatter(means["satisfied"], y, s=45, color=SAT, zorder=3,
               edgecolor="white", linewidth=1.5, label="satisfied")
    ax.set_yticks(y, means.index)
    ax.set_xlim(1, 5)
    ax.set_xlabel("Mean rating (1-5, 'not applicable' excluded)")
    ax.set_title("Mean service rating by satisfaction group (sorted by gap)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return _save(fig, "05_rating_means")


def wifi_rating_effect(df: pd.DataFrame):
    col = "Inflight wifi service"
    g = df.groupby(df[col].fillna(0))[TARGET_BIN].agg(["mean", "size"])
    labels = ["N/A" if i == 0 else str(int(i)) for i in g.index]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    colors = [GRAY if l == "N/A" else SAT for l in labels]
    bars = ax.bar(labels, g["mean"], color=colors, width=0.6)
    _pct_labels(ax, bars, g["mean"])
    for b, n in zip(bars, g["size"]):
        ax.text(b.get_x() + b.get_width() / 2, 0.03, f"n={n:,}", ha="center",
                fontsize=8, color="white" if b.get_height() > 0.15 else INK2)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Inflight wifi rating")
    ax.set_ylabel("Share satisfied")
    ax.set_title("Satisfaction rate by wifi rating")
    ax.grid(axis="x", visible=False)
    return _save(fig, "06_wifi_effect")


def spearman_heatmap(rho: pd.DataFrame):
    labels = [c.replace(" in Minutes", "").replace("Departure/Arrival", "Dep/Arr") for c in rho.columns]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    mask = np.triu(np.ones_like(rho, dtype=bool), k=1)
    data = np.ma.array(rho.to_numpy(), mask=mask)
    im = ax.imshow(data, cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(len(rho)):
        for j in range(i + 1):
            v = rho.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.55 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman rho")
    ax.set_title("Spearman correlation: service ratings and delays")
    fig.tight_layout()
    return _save(fig, "08_spearman_heatmap")


def ratings_target_correlation(rvt: pd.DataFrame):
    d = rvt.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    colors = [SAT if v >= 0 else NEG for v in d["Spearman rho"]]
    ax.barh(d["rating"], d["Spearman rho"], color=colors, height=0.6)
    for i, v in enumerate(d["Spearman rho"]):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(-0.1, 0.7)
    ax.set_xlabel("Spearman rho with satisfaction (1 = satisfied)")
    ax.set_title("Which service ratings move with satisfaction?")
    ax.grid(axis="y", visible=False)
    return _save(fig, "09_ratings_vs_satisfaction")


def delay_by_satisfaction(df: pd.DataFrame, col: str = "Departure Delay in Minutes"):
    groups = [df.loc[df[TARGET_BIN] == 0, col], df.loc[df[TARGET_BIN] == 1, col]]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bp = ax.boxplot(groups, vert=False, widths=0.5, patch_artist=True,
                    medianprops=dict(color=INK, linewidth=2),
                    flierprops=dict(marker="o", markersize=2, markeredgecolor="none",
                                    markerfacecolor=GRAY, alpha=0.4))
    for patch, c in zip(bp["boxes"], [DIS, SAT]):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    for i, g in enumerate(groups, start=1):
        ax.scatter(g.mean(), i, marker="D", s=40, color="white", edgecolor=INK, zorder=4,
                   label="mean" if i == 1 else None)
    ax.set_yticks([1, 2], ["neutral or dissatisfied", "satisfied"])
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(left=0)
    ax.set_xlabel(f"{col} (symmetric log scale)")
    ax.set_title("Departure delay by satisfaction group")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return _save(fig, "07_delay_by_satisfaction")


# ---------- models ----------

def confusion_matrices(results: dict):
    fig, axes = plt.subplots(1, len(results), figsize=(9, 3.6))
    labels = ["neutral /\ndissatisfied", "satisfied"]
    for ax, (name, r) in zip(axes, results.items()):
        cm = r["confusion"]
        ax.imshow(cm, cmap=SEQUENTIAL)
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / total:.1%})", ha="center",
                        va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() * 0.5 else INK)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name)
        ax.grid(False)
    fig.tight_layout()
    return _save(fig, "10_confusion_matrices")


def roc_curves(results: dict):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for (name, r), c in zip(results.items(), [DIS, SAT]):
        fpr, tpr = r["roc"]
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC = {r['test']['ROC-AUC']:.3f})")
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--", label="random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)")
    ax.legend(loc="lower right")
    return _save(fig, "11_roc_curves")


def permutation_importance_chart(perm: pd.DataFrame, top: int = 15):
    d = perm.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color=SAT, height=0.6,
            error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title(f"Random Forest permutation importance (top {top})")
    ax.grid(axis="y", visible=False)
    return _save(fig, "12_rf_permutation_importance")


def lr_coefficient_chart(coefs: pd.DataFrame, top: int = 15):
    d = coefs.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    colors = [SAT if v >= 0 else NEG for v in d["coefficient"]]
    ax.barh(d["feature"], d["coefficient"], color=colors, height=0.6)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Coefficient (log-odds; numeric features standardized)")
    ax.set_title(f"Logistic Regression: largest coefficients (top {top})")
    ax.grid(axis="y", visible=False)
    return _save(fig, "13_lr_coefficients")

def grouped_importance_chart(grouped: pd.DataFrame):
    d = grouped.iloc[::-1]
    y = np.arange(len(d))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(y + h / 2, d["group importance"], height=h, color=SAT,
            label="shuffled together (group)")
    ax.barh(y - h / 2, d["sum of individual importances"], height=h, color=GRAY,
            label="sum of shuffling each alone")
    ax.set_yticks(y, d["group"])
    ax.set_xlabel("Drop in ROC-AUC when shuffled")
    ax.set_title("Random Forest grouped permutation importance")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return _save(fig, "14_grouped_importance")