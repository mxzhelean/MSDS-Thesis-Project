"""
Pure statistical primitives for the Version 3 analysis pipeline.

No file I/O and no domain-specific column handling.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def format_mc_p(p_value: float, n_sim: int = 10_000) -> str:
    """Format a Monte Carlo or permutation p-value for reporting."""
    if not np.isfinite(p_value):
        return ""
    floor = 1.0 / (n_sim + 1)
    if p_value <= floor + 1e-12:
        return "p < 10^-4" if n_sim == 10_000 else f"p < {floor:.3g}"
    return f"{p_value:.6f}"


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, returned in input order."""
    p_values = [float(p) for p in p_values]
    m = len(p_values)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0

    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max

    return adjusted


def descriptive_summary(values: Sequence[float]) -> Dict[str, float]:
    """Mean, sample SD, median, quartiles and IQR."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "sd": np.nan,
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "iqr": np.nan,
        }

    q25, q75 = np.percentile(x, [25, 75])
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "median": float(np.median(x)),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> Tuple[float, str]:
    """Cliff's delta: P(X > Y) - P(X < Y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return np.nan, "na"

    differences = x[:, None] - y[None, :]
    delta = float(
        (np.sum(differences > 0) - np.sum(differences < 0))
        / (len(x) * len(y))
    )

    magnitude = abs(delta)
    if magnitude < 0.147:
        label = "negligible"
    elif magnitude < 0.33:
        label = "small"
    elif magnitude < 0.474:
        label = "medium"
    else:
        label = "large"

    return delta, label


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return np.nan, np.nan
    if k < 0 or k > n:
        raise ValueError("Require 0 <= k <= n.")

    z = float(stats.norm.ppf(1 - alpha / 2))
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = (
        z
        * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
        / denominator
    )
    return float(max(0, center - half)), float(min(1, center + half))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper confidence bound."""
    if n <= 0:
        return np.nan
    if k < 0 or k > n:
        raise ValueError("Require 0 <= k <= n.")
    if k == n:
        return 1.0
    return float(stats.beta.ppf(1 - alpha, k + 1, n - k))


def newcombe_diff_ci(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Newcombe Method 10 difference and hybrid Wilson confidence interval."""
    if n1 <= 0 or n2 <= 0:
        return np.nan, np.nan, np.nan

    p1, p2 = k1 / n1, k2 / n2
    difference = p1 - p2
    l1, u1 = wilson_ci(k1, n1, alpha)
    l2, u2 = wilson_ci(k2, n2, alpha)

    low = difference - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = difference + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)

    return float(difference), float(max(-1, low)), float(min(1, high))


def exact_fisher_2x2(
    a: int, b: int, c: int, d: int, tol: float = 1e-7
) -> float:
    """Two-sided Fisher probability-ordering p-value with relative tolerance."""
    cells = [int(a), int(b), int(c), int(d)]
    if any(v < 0 for v in cells):
        raise ValueError("Contingency table counts must be nonnegative.")

    n = a + b + c + d
    row1 = a + b
    col1 = a + c
    low = max(0, row1 + col1 - n)
    high = min(row1, col1)

    support = np.arange(low, high + 1)
    probabilities = stats.hypergeom.pmf(support, n, col1, row1)
    observed_probability = float(stats.hypergeom.pmf(a, n, col1, row1))

    result = float(np.sum(probabilities[
        probabilities <= observed_probability * (1 + tol)
    ]))
    return min(1.0, result)


def fixed_margin_mc_chi2(
    table: np.ndarray,
    n_sim: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Pearson chi-square with fixed-margin Monte Carlo p-value."""
    table = np.asarray(table, dtype=int)
    if table.ndim != 2:
        raise ValueError("Contingency table must be two-dimensional.")
    if np.any(table < 0):
        raise ValueError("Contingency table counts must be nonnegative.")

    row_sums = table.sum(axis=1)
    col_sums = table.sum(axis=0)
    n_total = int(table.sum())

    if n_total == 0 or np.any(row_sums == 0) or np.any(col_sums == 0):
        return 0.0, 1.0

    expected = np.outer(row_sums, col_sums) / n_total
    observed_chi2 = float(np.sum((table - expected) ** 2 / expected))

    labels = np.repeat(np.arange(table.shape[1]), col_sums)
    splits = np.cumsum(row_sums)[:-1]
    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(n_sim):
        shuffled = rng.permutation(labels)
        chunks = np.split(shuffled, splits)
        simulated = np.array(
            [np.bincount(chunk, minlength=table.shape[1]) for chunk in chunks],
            dtype=float,
        )
        simulated_chi2 = float(
            np.sum((simulated - expected) ** 2 / expected)
        )
        if simulated_chi2 >= observed_chi2 - 1e-12:
            exceedances += 1

    p_value = (1 + exceedances) / (n_sim + 1)
    return observed_chi2, float(p_value)


def freeman_halton_or_mc_chi2(
    table: np.ndarray,
    n_sim: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float, str]:
    """
    Fixed-margin Monte Carlo Pearson chi-square for the 3 x 2 gate table.

    The Version 3 pipeline uses the preselected Monte Carlo implementation.
    """
    statistic, p_value = fixed_margin_mc_chi2(table, n_sim, seed)
    return statistic, p_value, f"Fixed-margin Monte Carlo chi-square (B={n_sim})"


def standard_cramers_v(
    chi2_stat: float, n: int, rows: int, columns: int
) -> float:
    """Standard descriptive Cramer's V."""
    if n <= 0 or rows < 2 or columns < 2:
        return 0.0
    denominator = n * min(rows - 1, columns - 1)
    return float(np.sqrt(max(0.0, chi2_stat) / denominator))


def mc_contingency_analysis(
    table: np.ndarray,
    n_sim: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fixed-margin Monte Carlo chi-square, standard V and adjusted residuals."""
    table = np.asarray(table, dtype=int)
    if table.ndim != 2:
        raise ValueError("Contingency table must be two-dimensional.")

    rows, columns = table.shape
    row_sums = table.sum(axis=1)
    col_sums = table.sum(axis=0)
    n_total = int(table.sum())

    if n_total == 0 or rows < 2 or columns < 2:
        return {
            "chi2_obs": 0.0,
            "p_mc": 1.0,
            "cramers_v": 0.0,
            "adj_residuals": np.zeros_like(table, dtype=float),
        }

    expected = np.outer(row_sums, col_sums) / n_total
    chi2_obs = float(np.sum((table - expected) ** 2 / expected))
    cramers_v = standard_cramers_v(chi2_obs, n_total, rows, columns)

    row_prop = (row_sums / n_total)[:, None]
    col_prop = (col_sums / n_total)[None, :]
    variance = expected * (1 - row_prop) * (1 - col_prop)
    residuals = (table - expected) / np.sqrt(variance)

    labels = np.repeat(np.arange(columns), col_sums)
    splits = np.cumsum(row_sums)[:-1]
    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(n_sim):
        shuffled = rng.permutation(labels)
        chunks = np.split(shuffled, splits)
        simulated = np.array(
            [np.bincount(chunk, minlength=columns) for chunk in chunks],
            dtype=float,
        )
        simulated_chi2 = float(
            np.sum((simulated - expected) ** 2 / expected)
        )
        if simulated_chi2 >= chi2_obs - 1e-12:
            exceedances += 1

    return {
        "chi2_obs": chi2_obs,
        "p_mc": float((1 + exceedances) / (n_sim + 1)),
        "cramers_v": cramers_v,
        "adj_residuals": residuals,
    }


def shannon_entropy_metrics(labels: Sequence[Any]) -> Dict[str, float]:
    """Plug-in entropy, Miller-Madow point estimate, richness, effective K and J."""
    series = pd.Series(labels).dropna()
    n = len(series)

    if n == 0:
        return {
            "n": 0,
            "H_plugin": np.nan,
            "H_miller_madow": np.nan,
            "K_observed": 0,
            "N_eff": np.nan,
            "J_evenness": np.nan,
        }

    counts = series.value_counts().to_numpy(dtype=float)
    k_observed = len(counts)
    probabilities = counts / n
    h_plugin = float(-np.sum(probabilities * np.log2(probabilities)))
    h_mm = float(h_plugin + (k_observed - 1) / (2 * n * np.log(2)))
    n_eff = float(2**h_plugin)
    j_evenness = float(h_plugin / np.log2(k_observed)) if k_observed > 1 else 0.0

    return {
        "n": int(n),
        "H_plugin": h_plugin,
        "H_miller_madow": h_mm,
        "K_observed": int(k_observed),
        "N_eff": n_eff,
        "J_evenness": j_evenness,
    }


def percentile_bootstrap_ci(
    data: Sequence[Any],
    statistic: Callable[[np.ndarray], float],
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Percentile bootstrap interval for a one-sample statistic."""
    values = np.asarray(data)
    n = len(values)
    if n == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot)
    for b in range(n_boot):
        indices = rng.integers(0, n, size=n)
        estimates[b] = statistic(values[indices])

    low, high = np.nanpercentile(
        estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )
    return float(low), float(high)


def two_sample_percentile_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    statistic: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Independent within-group percentile bootstrap interval for a contrast."""
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot)

    for b in range(n_boot):
        ix = rng.integers(0, len(x), size=len(x))
        iy = rng.integers(0, len(y), size=len(y))
        estimates[b] = statistic(x[ix], y[iy])

    low, high = np.nanpercentile(
        estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )
    return float(low), float(high)


def bca_bootstrap_ci(
    data: Sequence[Any],
    statistic: Callable[[np.ndarray], float],
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """BCa interval. The bias correction uses the strict less-than proportion."""
    values = np.asarray(data)
    n = len(values)
    if n < 3:
        return np.nan, np.nan

    theta_hat = float(statistic(values))
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(n_boot)

    for b in range(n_boot):
        indices = rng.integers(0, n, size=n)
        bootstrap[b] = statistic(values[indices])

    proportion_less = np.mean(bootstrap < theta_hat)
    proportion_less = np.clip(
        proportion_less, 1 / (2 * n_boot), 1 - 1 / (2 * n_boot)
    )
    z0 = float(stats.norm.ppf(proportion_less))

    jackknife = np.empty(n)
    for i in range(n):
        jackknife[i] = statistic(np.delete(values, i))

    jack_mean = float(np.mean(jackknife))
    differences = jack_mean - jackknife
    denominator = 6 * (np.sum(differences**2) ** 1.5)
    acceleration = (
        float(np.sum(differences**3) / denominator)
        if not np.isclose(denominator, 0)
        else 0.0
    )

    def adjusted_quantile(z_alpha: float) -> float:
        numerator = z0 + z_alpha
        denominator_q = 1 - acceleration * numerator
        if np.isclose(denominator_q, 0):
            return 0.5
        return float(
            stats.norm.cdf(z0 + numerator / denominator_q)
        )

    z_low = stats.norm.ppf(alpha / 2)
    z_high = stats.norm.ppf(1 - alpha / 2)
    q_low = np.clip(adjusted_quantile(z_low), 0, 1)
    q_high = np.clip(adjusted_quantile(z_high), 0, 1)

    low, high = np.nanpercentile(bootstrap, [100 * q_low, 100 * q_high])
    return float(low), float(high)


def permutation_diff_test(
    x: Sequence[Any],
    y: Sequence[Any],
    statistic: Callable[[np.ndarray], float],
    n_perm: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Two-sided exchangeable-label permutation test for a difference in statistics."""
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan

    observed = float(statistic(x) - statistic(y))
    pooled = np.concatenate([x, y])
    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(n_perm):
        shuffled = rng.permutation(pooled)
        difference = abs(
            float(statistic(shuffled[:len(x)]) - statistic(shuffled[len(x):]))
        )
        if difference >= abs(observed) - 1e-12:
            exceedances += 1

    return observed, float((1 + exceedances) / (n_perm + 1))


def _validate_cluster_arrays(
    k: Sequence[float], y: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, dtype=float)
    y = np.asarray(y, dtype=float)

    if k.ndim != 1 or y.ndim != 1 or len(k) != len(y):
        raise ValueError("k and y must be one-dimensional arrays of equal length.")
    if np.any(~np.isfinite(k)) or np.any(~np.isfinite(y)):
        raise ValueError("Cluster arrays must contain finite values.")
    if np.any(k <= 0):
        raise ValueError("Every response must contain at least one unit.")
    if np.any(y < 0) or np.any(y > k):
        raise ValueError("Require 0 <= y_i <= k_i.")

    return k, y


def cluster_perm_omnibus_q(
    k_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    n_perm: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Response-level permutation test for the variable-unit omnibus Q statistic."""
    if len(k_list) != len(y_list) or len(k_list) < 2:
        return np.nan, np.nan

    arrays = [
        _validate_cluster_arrays(k, y)
        for k, y in zip(k_list, y_list)
    ]
    sizes = [len(k) for k, _ in arrays]
    if min(sizes) == 0:
        return np.nan, np.nan

    k_pool = np.concatenate([k for k, _ in arrays])
    y_pool = np.concatenate([y for _, y in arrays])
    pi_pool = float(np.sum(y_pool) / np.sum(k_pool))
    splits = np.cumsum(sizes)[:-1]

    def calculate_q(k_chunks: List[np.ndarray], y_chunks: List[np.ndarray]) -> float:
        q = 0.0
        for k_group, y_group in zip(k_chunks, y_chunks):
            units = np.sum(k_group)
            proportion = np.sum(y_group) / units
            q += units * (proportion - pi_pool) ** 2
        return float(q)

    observed = calculate_q(
        [k for k, _ in arrays],
        [y for _, y in arrays],
    )

    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(n_perm):
        indices = rng.permutation(len(k_pool))
        k_chunks = np.split(k_pool[indices], splits)
        y_chunks = np.split(y_pool[indices], splits)
        if calculate_q(k_chunks, y_chunks) >= observed - 1e-12:
            exceedances += 1

    return observed, float((1 + exceedances) / (n_perm + 1))


def cluster_perm_pairwise_diff(
    k1: np.ndarray,
    y1: np.ndarray,
    k2: np.ndarray,
    y2: np.ndarray,
    n_perm: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Response-level permutation test for the micro-proportion difference."""
    k1, y1 = _validate_cluster_arrays(k1, y1)
    k2, y2 = _validate_cluster_arrays(k2, y2)

    observed = float(np.sum(y1) / np.sum(k1) - np.sum(y2) / np.sum(k2))
    k_pool = np.concatenate([k1, k2])
    y_pool = np.concatenate([y1, y2])
    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(n_perm):
        indices = rng.permutation(len(k_pool))
        first = indices[:len(k1)]
        second = indices[len(k1):]
        difference = abs(
            float(
                np.sum(y_pool[first]) / np.sum(k_pool[first])
                - np.sum(y_pool[second]) / np.sum(k_pool[second])
            )
        )
        if difference >= abs(observed) - 1e-12:
            exceedances += 1

    return observed, float((1 + exceedances) / (n_perm + 1))


def cluster_bootstrap_single_model(
    k: np.ndarray,
    y: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Tuple[float, float]]:
    """Within-model response bootstrap intervals for micro and macro proportions."""
    k, y = _validate_cluster_arrays(k, y)
    n = len(k)
    ratios = y / k
    rng = np.random.default_rng(seed)
    micro = np.empty(n_boot)
    macro = np.empty(n_boot)

    for b in range(n_boot):
        indices = rng.integers(0, n, size=n)
        micro[b] = np.sum(y[indices]) / np.sum(k[indices])
        macro[b] = np.mean(ratios[indices])

    quantiles = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {
        "micro": tuple(float(v) for v in np.percentile(micro, quantiles)),
        "macro": tuple(float(v) for v in np.percentile(macro, quantiles)),
    }


def cluster_bootstrap_pairwise_diff(
    k1: np.ndarray,
    y1: np.ndarray,
    k2: np.ndarray,
    y2: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Independent within-model response bootstrap interval for a micro difference."""
    k1, y1 = _validate_cluster_arrays(k1, y1)
    k2, y2 = _validate_cluster_arrays(k2, y2)

    rng = np.random.default_rng(seed)
    differences = np.empty(n_boot)

    for b in range(n_boot):
        i1 = rng.integers(0, len(k1), size=len(k1))
        i2 = rng.integers(0, len(k2), size=len(k2))
        p1 = np.sum(y1[i1]) / np.sum(k1[i1])
        p2 = np.sum(y2[i2]) / np.sum(k2[i2])
        differences[b] = p1 - p2

    low, high = np.percentile(
        differences, [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )
    return float(low), float(high)
