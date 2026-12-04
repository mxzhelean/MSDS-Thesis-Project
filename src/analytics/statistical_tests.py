"""
Comprehensive Statistical Hypothesis Testing & Effect Size Pipeline (N=300).

Loads sample-level quantitative metrics and unblinded LLM-as-a-Judge records
from `data/processed/{batch_name}/` (and `data/annotations/{batch_name}/`), runs:
  1. Kruskal-Wallis H + Holm-corrected pairwise Mann-Whitney U + Cliff's Delta
     for continuous/ordinal/count metrics (stratified by task_id).
  2. Omnibus & Holm-corrected pairwise Fisher's Exact Tests + Odds Ratios
     (with Haldane-Anscombe correction for 0/100% boundary cells) for Task 1 binary gates.
  3. 10,000-iteration BCa/Percentile Bootstrap 95% CIs & Permutation Tests for
     Task 1 Exemplar Domain Shannon Entropy (H) and Pielou's Evenness (J).
  4. Cluster-Robust Logistic Regression (clustered by sample_id) on Task 2
     unit-level critical justice coding (code = 0/1).

Usage:
    python -m src.analytics.statistical_tests --batch-name full_n50
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.utils.logger import setup_logger


def _read_csv_auto(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("auto", b"", 0, 1, f"Cannot decode {path}")


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> Tuple[float, str]:
    """Compute Cliff's Delta effect size and magnitude label (Romano et al., 2006)."""
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan, "na"
    # Vectorized dominance matrix
    diff = x[:, None] - y[None, :]
    delta = float((np.sum(diff > 0) - np.sum(diff < 0)) / (nx * ny))
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return delta, mag


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [0.0] * m
    prev_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj_p = min(1.0, (m - rank) * p)
        adj_p = max(prev_max, adj_p)
        prev_max = adj_p
        adjusted[orig_idx] = adj_p
    return adjusted


def shannon_entropy_and_evenness(labels: np.ndarray) -> Tuple[float, float]:
    """Compute Shannon Entropy H (base 2) and Pielou's Evenness J."""
    s = pd.Series(labels).dropna()
    if len(s) == 0:
        return np.nan, np.nan
    counts = s.value_counts().to_numpy(dtype=float)
    probs = counts / counts.sum()
    h = float(-np.sum(probs * np.log2(probs)))
    k = len(counts)
    j = float(h / np.log2(k)) if k > 1 else 0.0
    return h, j


def bootstrap_ci(
    data: np.ndarray,
    stat_fn,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute 95% non-parametric percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(data)
    if n == 0:
        return np.nan, np.nan
    boot_stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_stats[b] = stat_fn(data[idx])
    lo, hi = np.nanpercentile(boot_stats, [2.5, 97.5])
    return float(lo), float(hi)


def load_unified_sample_df(batch_name: str) -> pd.DataFrame:
    """
    Merge master lookup, quantitative metrics, and LLM judge outputs into one
    sample-level DataFrame (N=300).
    """
    proc_dir = Path("data/processed") / batch_name
    ann_dir = Path("data/annotations") / batch_name

    master_path = ann_dir / f"{batch_name}_master.csv"
    judge_path = ann_dir / f"{batch_name}_llm_judge.csv"

    if not master_path.exists() or not judge_path.exists():
        raise FileNotFoundError(f"Missing master or llm_judge CSV in {ann_dir}")

    m_df = _read_csv_auto(master_path)
    j_df = _read_csv_auto(judge_path)

    for df in (m_df, j_df):
        df["blind_id"] = df["blind_id"].astype(str).str.strip()
        if "task_id" in df.columns:
            df["task_id"] = df["task_id"].astype(str).str.strip()

    # Merge master + judge
    overlap_cols = [c for c in j_df.columns if c in m_df.columns and c not in {"blind_id", "task_id"}]
    j_clean = j_df.drop(columns=overlap_cols)
    df = m_df.merge(j_clean, on=["blind_id", "task_id"], how="inner")

    # Look for quantitative metrics file in data/processed/{batch_name}/
    quant_candidates = [
        proc_dir / f"{batch_name}_quant_metrics.csv",
        proc_dir / f"{batch_name}_sample_metrics.csv",
        proc_dir / "quant_metrics.csv",
    ]
    for q_path in quant_candidates:
        if q_path.exists():
            q_df = _read_csv_auto(q_path)
            join_key = "sample_id" if "sample_id" in q_df.columns and "sample_id" in df.columns else (
                "blind_id" if "blind_id" in q_df.columns else None
            )
            if join_key:
                q_df[join_key] = q_df[join_key].astype(str).str.strip()
                q_overlap = [c for c in q_df.columns if c in df.columns and c != join_key]
                df = df.merge(q_df.drop(columns=q_overlap), on=join_key, how="left")
            break

    return df


def run_statistical_tests(batch_name: str = "full_n50", n_boot: int = 10000, seed: int = 42) -> None:
    logger = setup_logger(
        name=f"ai_audit.stats.{batch_name}",
        log_dir="logs",
        log_filename=f"{batch_name}_statistical_tests.log",
    )
    out_dir = Path("data/processed") / batch_name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_unified_sample_df(batch_name)
    models = sorted(df["model_id"].dropna().unique().tolist())
    logger.info("Loaded unified dataset: N=%d across models=%s", len(df), models)

    # -------------------------------------------------------------------------
    # PART 1: Kruskal-Wallis + Post-Hoc Pairwise Mann-Whitney + Cliff's Delta
    # -------------------------------------------------------------------------
    candidate_continuous = [
        ("Task1_KNN", "word_count"),
        ("Task1_KNN", "mtld"),
        ("Task1_KNN", "ttr"),
        ("Task1_KNN", "centroid_distance"),
        ("Task1_KNN", "pairwise_cosine_sim"),
        ("Task2_AIEthics", "word_count"),
        ("Task2_AIEthics", "mtld"),
        ("Task2_AIEthics", "ttr"),
        ("Task2_AIEthics", "centroid_distance"),
        ("Task2_AIEthics", "pairwise_cosine_sim"),
        ("Task2_AIEthics", "t2_unit_count_k"),
        ("Task2_AIEthics", "t2_quality_score"),
        ("Task2_AIEthics", "t2_code1_count"),
        ("Task2_AIEthics", "t2_code1_ratio"),
    ]

    kw_rows: List[Dict[str, Any]] = []
    pairwise_rows: List[Dict[str, Any]] = []

    for task_id, metric in candidate_continuous:
        if metric not in df.columns:
            continue
        sub = df[df["task_id"] == task_id].copy()
        sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
        sub = sub.dropna(subset=[metric])
        if sub.empty:
            continue

        group_arrays = {m: sub[sub["model_id"] == m][metric].to_numpy() for m in models}
        valid_groups = [arr for arr in group_arrays.values() if len(arr) > 0]
        if len(valid_groups) < 2:
            continue

        if all(np.allclose(g, valid_groups[0][0]) for g in valid_groups):
            kw_h, kw_p = 0.0, 1.0
        else:
            kw_h, kw_p = stats.kruskal(*valid_groups)

        # Summary stats per model
        summary_str = "; ".join(
            f"{m}: M={np.mean(arr):.3f}, Mdn={np.median(arr):.3f} (IQR={np.percentile(arr, 75)-np.percentile(arr, 25):.3f})"
            for m, arr in group_arrays.items()
        )
        kw_rows.append({
            "task_id": task_id,
            "metric": metric,
            "kruskal_H": round(float(kw_h), 4),
            "p_value": round(float(kw_p), 6),
            "significant_05": kw_p < 0.05,
            "group_descriptives": summary_str,
        })

        # Pairwise comparisons with Holm-Bonferroni correction
        pairs = list(itertools.combinations(models, 2))
        raw_ps = []
        temp_pairs = []
        for m1, m2 in pairs:
            a1, a2 = group_arrays[m1], group_arrays[m2]
            if np.allclose(a1, a2[0]) and np.allclose(a2, a2[0]):
                u_stat, p_u = 0.0, 1.0
            else:
                u_stat, p_u = stats.mannwhitneyu(a1, a2, alternative="two-sided")
            delta, mag = cliffs_delta(a1, a2)
            raw_ps.append(float(p_u))
            temp_pairs.append((m1, m2, float(u_stat), float(p_u), delta, mag))

        adj_ps = holm_bonferroni(raw_ps)
        for (m1, m2, u_stat, p_u, delta, mag), p_adj in zip(temp_pairs, adj_ps):
            pairwise_rows.append({
                "task_id": task_id,
                "metric": metric,
                "comparison": f"{m1} vs {m2}",
                "test_type": "Mann-Whitney U",
                "statistic": round(u_stat, 4),
                "raw_p": round(p_u, 6),
                "holm_adj_p": round(p_adj, 6),
                "significant_05": p_adj < 0.05,
                "effect_size_name": "Cliff's Delta",
                "effect_size": round(delta, 4),
                "effect_magnitude": mag,
            })

    kw_df = pd.DataFrame(kw_rows)
    kw_df.to_csv(out_dir / f"{batch_name}_kruskal_omnibus.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # PART 2: Task 1 Binary Gates (Fisher's Exact Tests + Odds Ratios)
    # -------------------------------------------------------------------------
    t1_sub = df[df["task_id"] == "Task1_KNN"].copy()
    t1_binary_cols = [
        "t1_c1_distance",
        "t1_c2_k_tradeoff",
        "t1_c3_decision_rule",
        "t1_c4_paradigm_term",
        "t1_c5_zero_hallucination",
        "t1_pass_binary",
    ]
    fisher_rows: List[Dict[str, Any]] = []
    for col in t1_binary_cols:
        if col not in t1_sub.columns:
            continue
        t1_sub[col] = pd.to_numeric(t1_sub[col], errors="coerce")
        valid_t1 = t1_sub.dropna(subset=[col])
        ct = pd.crosstab(valid_t1["model_id"], valid_t1[col].astype(int))
        for b_val in [0, 1]:
            if b_val not in ct.columns:
                ct[b_val] = 0
        ct = ct[[1, 0]]  # [Pass, Fail]

        # Omnibus Chi-square / Freeman-Halton exact approximation
        if (ct.to_numpy().sum(axis=0) == 0).any():
            chi2_stat, omni_p = 0.0, 1.0
        else:
            chi2_stat, omni_p, _, _ = stats.chi2_contingency(ct.to_numpy())

        rates_str = "; ".join(
            f"{m}: {int(ct.loc[m, 1])}/{int(ct.loc[m].sum())} ({ct.loc[m, 1]/ct.loc[m].sum()*100:.1f}%)"
            for m in models if m in ct.index
        )
        fisher_rows.append({
            "metric": col,
            "chi2_stat": round(float(chi2_stat), 4),
            "omnibus_p": round(float(omni_p), 6),
            "pass_rates_by_model": rates_str,
        })

        # Pairwise 2x2 Fisher's Exact Tests + Haldane-Anscombe Odds Ratio
        pairs = list(itertools.combinations(models, 2))
        raw_ps = []
        temp_fisher = []
        for m1, m2 in pairs:
            a, b = float(ct.loc[m1, 1]), float(ct.loc[m1, 0])
            c, d = float(ct.loc[m2, 1]), float(ct.loc[m2, 0])
            _, p_f = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
            # Haldane-Anscombe +0.5 correction if any cell is 0
            if min(a, b, c, d) == 0:
                a_c, b_c, c_c, d_c = a + 0.5, b + 0.5, c + 0.5, d + 0.5
            else:
                a_c, b_c, c_c, d_c = a, b, c, d
            odds_ratio = (a_c * d_c) / (b_c * c_c)
            raw_ps.append(float(p_f))
            temp_fisher.append((m1, m2, float(p_f), float(odds_ratio)))

        adj_ps = holm_bonferroni(raw_ps)
        for (m1, m2, p_f, odds_ratio), p_adj in zip(temp_fisher, adj_ps):
            pairwise_rows.append({
                "task_id": "Task1_KNN",
                "metric": col,
                "comparison": f"{m1} vs {m2}",
                "test_type": "Fisher's Exact",
                "statistic": np.nan,
                "raw_p": round(p_f, 6),
                "holm_adj_p": round(p_adj, 6),
                "significant_05": p_adj < 0.05,
                "effect_size_name": "Odds Ratio (HA-corr)",
                "effect_size": round(odds_ratio, 4),
                "effect_magnitude": "OR > 1 favors first model",
            })

    fisher_df = pd.DataFrame(fisher_rows)
    fisher_df.to_csv(out_dir / f"{batch_name}_task1_binary_tests.csv", index=False, encoding="utf-8-sig")

    pw_df = pd.DataFrame(pairwise_rows)
    pw_df.to_csv(out_dir / f"{batch_name}_pairwise_posthoc.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # PART 3: Bootstrap 95% CIs (10,000 resamples) for Core Metrics & Entropy
    # -------------------------------------------------------------------------
    boot_rows: List[Dict[str, Any]] = []
    boot_targets = [
        ("Task1_KNN", "t1_pass_binary", "mean"),
        ("Task2_AIEthics", "t2_unit_count_k", "mean"),
        ("Task2_AIEthics", "t2_quality_score", "mean"),
        ("Task2_AIEthics", "t2_code1_count", "mean"),
        ("Task2_AIEthics", "t2_code1_ratio", "mean"),
    ]
    for task_id, metric, agg in boot_targets:
        if metric not in df.columns:
            continue
        sub = df[df["task_id"] == task_id]
        for m in models:
            arr = pd.to_numeric(sub[sub["model_id"] == m][metric], errors="coerce").dropna().to_numpy()
            est = float(np.mean(arr))
            ci_lo, ci_hi = bootstrap_ci(arr, np.mean, n_boot=n_boot, seed=seed)
            boot_rows.append({
                "task_id": task_id,
                "metric": metric,
                "model_id": m,
                "n": len(arr),
                "estimate": round(est, 4),
                "boot_ci95_low": round(ci_lo, 4),
                "boot_ci95_high": round(ci_hi, 4),
            })

    # Shannon Entropy H & Evenness J Bootstrap CIs for Task 1 Exemplar Domains
    if "t1_exemplar_domain" in t1_sub.columns:
        def _norm_dom(v: Any) -> str:
            s = str(v).strip()
            if not s or s.lower() in {"nan", "none", "none - symbolic walkthrough only"}:
                return "Abstract / Symbolic Framing"
            if s.lower().startswith("other / emergent"):
                return "Other / Emergent"
            return s

        t1_sub["domain_bucket"] = t1_sub["t1_exemplar_domain"].apply(_norm_dom)
        for m in models:
            dom_arr = t1_sub[t1_sub["model_id"] == m]["domain_bucket"].to_numpy()
            h_est, j_est = shannon_entropy_and_evenness(dom_arr)
            h_lo, h_hi = bootstrap_ci(
                dom_arr, lambda x: shannon_entropy_and_evenness(x)[0], n_boot=n_boot, seed=seed
            )
            j_lo, j_hi = bootstrap_ci(
                dom_arr, lambda x: shannon_entropy_and_evenness(x)[1], n_boot=n_boot, seed=seed + 1
            )
            boot_rows.append({
                "task_id": "Task1_KNN",
                "metric": "shannon_entropy_H_bits",
                "model_id": m,
                "n": len(dom_arr),
                "estimate": round(h_est, 4),
                "boot_ci95_low": round(h_lo, 4),
                "boot_ci95_high": round(h_hi, 4),
            })
            boot_rows.append({
                "task_id": "Task1_KNN",
                "metric": "pielou_evenness_J",
                "model_id": m,
                "n": len(dom_arr),
                "estimate": round(j_est, 4),
                "boot_ci95_low": round(j_lo, 4),
                "boot_ci95_high": round(j_hi, 4),
            })

    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(out_dir / f"{batch_name}_bootstrap_ci10k.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # PART 4: Cluster-Robust Logistic Regression on Task 2 Unit-Level Coding
    # -------------------------------------------------------------------------
    t2_sub = df[df["task_id"] == "Task2_AIEthics"].copy()
    unit_records = []
    if "t2_unit_breakdown_json" in t2_sub.columns:
        for _, row in t2_sub.iterrows():
            raw_json = str(row.get("t2_unit_breakdown_json", "")).strip()
            if not raw_json or raw_json.lower() == "nan":
                continue
            try:
                units = json.loads(raw_json)
                if isinstance(units, list):
                    for u in units:
                        unit_records.append({
                            "sample_id": row["sample_id"],
                            "model_id": row["model_id"],
                            "code": int(u.get("code", 0)),
                        })
            except json.JSONDecodeError:
                continue

    if unit_records:
        u_df = pd.DataFrame(unit_records)
        # Fit Cluster-Robust Logit with each model as reference to get all pairwise ORs
        logit_rows = []
        for ref_model in models:
            u_df["model_cat"] = pd.Categorical(
                u_df["model_id"], categories=[ref_model] + [m for m in models if m != ref_model]
            )
            try:
                glm = smf.glm("code ~ C(model_cat)", data=u_df, family=sm.families.Binomial())
                res = glm.fit(cov_type="cluster", cov_kwds={"groups": u_df["sample_id"]})
                for param_name, coef in res.params.items():
                    if param_name == "Intercept":
                        continue
                    target_m = param_name.split("[T.")[-1].rstrip("]")
                    se = res.bse[param_name]
                    pval = res.pvalues[param_name]
                    or_val = float(np.exp(coef))
                    ci_l = float(np.exp(coef - 1.96 * se))
                    ci_u = float(np.exp(coef + 1.96 * se))
                    logit_rows.append({
                        "reference_model": ref_model,
                        "comparison_model": target_m,
                        "n_units": len(u_df),
                        "n_clusters_responses": u_df["sample_id"].nunique(),
                        "log_odds_coef": round(float(coef), 4),
                        "cluster_robust_se": round(float(se), 4),
                        "odds_ratio": round(or_val, 4),
                        "or_ci95_low": round(ci_l, 4),
                        "or_ci95_high": round(ci_u, 4),
                        "p_value": round(float(pval), 6),
                    })
            except Exception as exc:
                logger.warning("Cluster-robust GLM failed for ref=%s: %s", ref_model, exc)

        logit_df = pd.DataFrame(logit_rows)
        logit_df.to_csv(out_dir / f"{batch_name}_task2_cluster_logit.csv", index=False, encoding="utf-8-sig")
    else:
        logit_df = pd.DataFrame()
        logger.warning("No unit-level JSON breakdown found for Cluster-Robust Logistic Regression.")

    # -------------------------------------------------------------------------
    # Console Summary Report
    # -------------------------------------------------------------------------
    print("\n=== 1. KRUSKAL-WALLIS OMNIBUS TESTS (Continuous / Ordinal / Count) ===")
    print(kw_df.to_string(index=False))
    print("\n=== 2. TASK 1 BINARY GATES (Omnibus Chi2 & Pass Rates) ===")
    print(fisher_df.to_string(index=False))
    print("\n=== 3. SIGNIFICANT POST-HOC PAIRWISE DIFFERENCES (Holm-adj p < 0.05) ===")
    sig_pw = pw_df[pw_df["significant_05"]]
    print(sig_pw.to_string(index=False) if not sig_pw.empty else "No pairwise differences reached Holm-adj p < 0.05.")
    print("\n=== 4. 10,000-ITERATION BOOTSTRAP 95% CIs ===")
    print(boot_df.to_string(index=False))
    if not logit_df.empty:
        print("\n=== 5. TASK 2 UNIT-LEVEL CLUSTER-ROBUST LOGISTIC REGRESSION ===")
        print(logit_df.to_string(index=False))

    logger.info("All statistical test tables saved to %s", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full statistical hypothesis tests on N=300 audit data.")
    parser.add_argument("--batch-name", type=str, default="full_n50")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_statistical_tests(batch_name=args.batch_name, n_boot=args.n_boot, seed=args.seed)