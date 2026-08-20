"""Figures for the laboratory script. They are regenerable, not findings."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mslab.experiments.result import ExperimentResult
from mslab.metrics.classification import reliability_table


def plot_naive_vs_correct(results: list[ExperimentResult], path: Path) -> None:
    names = [r.experiment.replace("_", "\n") for r in results]
    naive = [r.naive_score for r in results]
    correct = [r.correct_score for r in results]
    x = np.arange(len(results))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - width / 2, naive, width, label="invalid workflow", color="#b23a48")
    ax.bar(x + width / 2, correct, width, label="matching design", color="#2f6f4e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("reported number (metric differs by experiment)")
    ax.set_title("Invalid workflow versus matching validation design")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_reliability(
    y: np.ndarray,
    scores: np.ndarray,
    path: Path,
    title: str,
) -> None:
    table = reliability_table(y, scores, n_bins=8)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot([0, 1], [0, 1], color="0.5", lw=1, ls="--", label="perfect calibration")
    if not table.empty:
        ax.plot(table["mean_score"], table["observed_rate"], marker="o", color="#2f6f4e")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed positive rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_importance_stability(stability: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for feature, sub in stability.groupby("feature"):
        ax.plot(sub["resample"], sub["rank"], marker="o", label=str(feature))
    ax.set_xlabel("resample")
    ax.set_ylabel("permutation rank (1 = largest drop)")
    ax.set_title("Permutation ranks move under a correlated proxy")
    ax.legend(frameon=False, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_imbalance_bars(
    majority_accuracy: float,
    majority_recall: float,
    logistic_pr_auc: float,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    labels = ["majority\naccuracy", "majority\nrecall", "logistic\nPR-AUC"]
    values = [majority_accuracy, majority_recall, logistic_pr_auc]
    colors = ["#b23a48", "#b23a48", "#2f6f4e"]
    ax.bar(labels, values, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("value")
    ax.set_title("Accuracy conceals a classifier that never finds the rare class")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
