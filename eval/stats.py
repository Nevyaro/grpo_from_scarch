"""Bootstrap confidence intervals.

Idea: our test set is one random sample of possible questions. If we had drawn a different
sample, the accuracy would differ a little. Resample the questions WITH replacement many
times, recompute the accuracy each time, and the middle 95% of those accuracies shows how
much the number wobbles just from which questions we happened to have.
"""
import numpy as np

CHUNK = 1000  # resamples per block, keeps memory small


def _bootstrap_mean_ci(x, n_boot, seed):
    x = np.asarray(x, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, CHUNK):
        stop = min(start + CHUNK, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))  # question numbers drawn with replacement
        means[start:stop] = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def bootstrap_ci(correct, n_boot=10_000, seed=0):
    """95% interval for accuracy. `correct` is a list of 0/1 (or bools), one per question."""
    return _bootstrap_mean_ci(correct, n_boot, seed)


def paired_bootstrap_diff(correct_a, correct_b, n_boot=10_000, seed=0):
    """95% interval for (accuracy of A) - (accuracy of B) on the SAME questions.
    Resampling the per-question difference keeps the pairing: a hard question is hard for both."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired comparison needs the same questions in the same order")
    return _bootstrap_mean_ci(a - b, n_boot, seed)
