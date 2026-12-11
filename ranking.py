"""Tie-aware, macro-averaged ranking metrics within a composition."""

from math import comb

import numpy as np
from scipy.stats import spearmanr


def hit_probability(size, positives, draws):
    """Probability of seeing at least one positive in uniform draws without replacement."""
    return 1 - comb(size - positives, draws) / comb(size, draws)


def top_k_membership(values, k, atol):
    """Probability that each item belongs to top k under uniform boundary tie breaking."""
    cutoff = np.partition(values, k - 1)[k - 1]
    tied = np.isclose(values, cutoff, rtol=0, atol=atol)
    below = (values < cutoff) & ~tied
    return below.astype(float) + tied * ((k - below.sum()) / tied.sum())


def ranking_metrics(y, pred, groups, atol=1e-8):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    groups = np.asarray(groups)
    if y.ndim != 1 or y.shape != pred.shape or y.shape != groups.shape or not len(y):
        raise ValueError("Ranking requires nonempty, aligned vectors of labels, predictions and groups.")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Ranking requires finite labels and predictions.")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Ranking tie tolerance must be nonnegative and finite.")

    top1, top5, random1, random5 = [], [], [], []
    regret, random_regret, relative, ties, rank = [], [], [], [], []
    recall10, random_recall10 = [], []
    unrankable = 0
    singletons = 0
    for group in np.unique(groups):
        actual = y[groups == group]
        predicted = pred[groups == group]
        size = len(actual)
        if size < 2:
            singletons += 1
            continue

        if size > 10:
            best_reference = top_k_membership(actual, 10, atol)
            best_prediction = top_k_membership(predicted, 10, atol)
            recall10.append(float(best_reference @ best_prediction / 10))
            random_recall10.append(10 / size)

        truth = np.isclose(actual, actual.min(), rtol=0, atol=atol)
        predicted_min = np.isclose(predicted, predicted.min(), rtol=0, atol=atol)
        top1.append(truth[predicted_min].mean())
        random1.append(truth.mean())
        regret.append(actual[predicted_min].mean() - actual.min())
        random_regret.append(actual.mean() - actual.min())
        ties.append(predicted_min.sum() > 1)

        k = min(5, size)
        cutoff = np.partition(predicted, k - 1)[k - 1]
        at_cutoff = np.isclose(predicted, cutoff, rtol=0, atol=atol)
        below_cutoff = (predicted < cutoff) & ~at_cutoff
        top5.append(
            1.0 if (below_cutoff & truth).any() else hit_probability(
                int(at_cutoff.sum()), int((at_cutoff & truth).sum()), k - int(below_cutoff.sum())
            )
        )
        random5.append(hit_probability(size, int(truth.sum()), k))
        relative.append(np.abs((actual - actual.mean()) - (predicted - predicted.mean())).mean())
        if np.ptp(actual) <= atol or np.ptp(predicted) <= atol:
            unrankable += 1
        else:
            rank.append(spearmanr(actual, predicted).statistic)

    def macro(values):
        return float(np.mean(values)) if values else None

    errors = np.abs(y - pred)
    return {
        "top1_accuracy": macro(top1),
        "top5_accuracy": macro(top5),
        "random_top1_accuracy": macro(random1),
        "random_top5_accuracy": macro(random5),
        "recall_at_10": macro(recall10),
        "random_recall_at_10": macro(random_recall10),
        "recall_at_10_groups": len(recall10),
        "relative_MAE": macro(relative),
        "within_005": float(np.mean(errors <= 0.05)),
        "within_010": float(np.mean(errors <= 0.10)),
        "Spearman": macro(rank),
        "top1_regret": macro(regret),
        "random_top1_regret": macro(random_regret),
        "tied_min_fraction": macro(ties),
        "rankable_groups": len(rank),
        "unrankable_groups": unrankable,
        "singleton_groups": singletons,
    }
