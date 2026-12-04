"""
Human-LLM Calibration & Inter-Rater Reliability (IRR) Audit Script.

Aligns the human-annotated subsample (`{batch}_human_subsample_edited.csv`) with
automated LLM-as-a-Judge scores (`{batch}_llm_judge.csv`) via `blind_id`, reconstructs
`Other / Emergent: <label>` from `human_coder_notes`, computes Percent Agreement,
Cohen's Kappa, Gwet's AC1, Quadratic Weighted Kappa, and ICC(2,1), and runs a
cross-model differential bias check using `{batch}_master.csv`.

Usage:
    python -m src.analytics.calibration_irr \
        --batch-name full_n50 \
        --human-csv data/annotations/full_n50/full_n50_human_subsample_edited.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from src.utils.logger import setup_logger


def compute_gwets_ac1(y1: np.ndarray, y2: np.ndarray) -> float:
    """Compute Gwet's AC1 for categorical/binary ratings (immune to prevalence paradox)."""
    mask = ~(pd.isna(y1) | pd.isna(y2))
    r1, r2 = y1[mask], y2[mask]
    n = len(r1)
    if n == 0:
        return np.nan

    categories = np.unique(np.concatenate([r1, r2]))
    q = len(categories)
    if q <= 1:
        return 1.0 if np.array_equal(r1, r2) else 0.0

    po = np.mean(r1 == r2)
    pi_k = np.array([(np.sum(r1 == c) + np.sum(r2 == c)) / (2.0 * n) for c in categories])
    pe = np.sum(pi_k * (1.0 - pi_k)) / (q - 1.0)

    if np.isclose(1.0 - pe, 0.0):
        return 1.0
    return float((po - pe) / (1.0 - pe))


def compute_icc_2_1(y1: np.ndarray, y2: np.ndarray) -> float:
    """
    Compute Intraclass Correlation Coefficient ICC(2,1):
    Two-way random effects, single rater/measurement, absolute agreement (Shrout & Fleiss, 1979).
    """
    data = np.column_stack([y1, y2]).astype(float)
    data = data[~np.isnan(data).any(axis=1)]
    n, k = data.shape  # k = 2 raters
    if n < 3:
        return np.nan

    grand_mean = np.mean(data)
    row_means = np.mean(data, axis=1)
    col_means = np.mean(data, axis=0)

    ss_total = np.sum((data - grand_mean) ** 2)
    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    denom = ms_rows + (k - 1) * ms_error + (k / n) * (ms_cols - ms_error)
    if np.isclose(denom, 0.0):
        return np.nan
    return float((ms_rows - ms_error) / denom)


def _normalize_domain_bucket(val: Any) -> str:
    """Collapse 'Other / Emergent: <detail>' into the top-level 'Other / Emergent' bucket for IRR."""
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "none - symbolic walkthrough only"}:
        return "Abstract / Symbolic Framing"
    if s.lower().startswith("other / emergent") or s.lower().startswith("other/emergent"):
        return "Other / Emergent"
    return s


def _reconstruct_human_domain(row: pd.Series) -> str:
    """Combine 'Other / Emergent' with the emergent label recorded in `human_coder_notes`."""
    dom = str(row.get("t1_exemplar_domain", "")).strip()
    note = str(row.get("human_coder_notes", "")).strip()
    if dom.lower() in {"nan", "none", ""}:
        return "Abstract / Symbolic Framing"
    if dom.lower().startswith("other / emergent") or dom.lower().startswith("other/emergent"):
        if note and note.lower() != "nan":
            if note.lower().startswith("other"):
                return note
            return f"Other / Emergent: {note}"
        return "Other / Emergent"
    return dom


def _read_csv_with_fallback(filepath: Path) -> pd.DataFrame:
    """Read CSV with automatic encoding fallback for Windows/Excel exports (UTF-8, CP1252, GBK)."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "gb18030", "latin1"):
        try:
            df = pd.read_csv(filepath, encoding=enc)
            df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("auto", b"", 0, 1, f"Unable to decode {filepath} with standard encodings.")


def run_calibration_audit(
    batch_name: str = "full_n50",
    human_csv: str | Path | None = None,
    llm_csv: str | Path | None = None,
    master_csv: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> None:
    logger = setup_logger(
        name=f"ai_audit.calibration.{batch_name}",
        log_dir="logs",
        log_filename=f"{batch_name}_calibration_irr.log",
    )

    ann_dir = Path("data/annotations") / batch_name
    human_path = Path(human_csv) if human_csv else ann_dir / f"{batch_name}_human_subsample_edited.csv"
    llm_path = Path(llm_csv) if llm_csv else ann_dir / f"{batch_name}_llm_judge.csv"
    master_path = Path(master_csv) if master_csv else ann_dir / f"{batch_name}_master.csv"
    output_dir = Path(out_dir) if out_dir else Path("data/processed") / batch_name
    output_dir.mkdir(parents=True, exist_ok=True)

    for p in [human_path, llm_path, master_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    h_df = _read_csv_with_fallback(human_path)
    l_df = _read_csv_with_fallback(llm_path)
    m_df = _read_csv_with_fallback(master_path)[
        ["blind_id", "model_id", "sample_id", "iteration"]
    ]

    for df in (h_df, l_df, m_df):
        df["blind_id"] = df["blind_id"].astype(str).str.strip()
        if "task_id" in df.columns:
            df["task_id"] = df["task_id"].astype(str).str.strip()

    if "t1_exemplar_domain" in h_df.columns:
        h_df["t1_exemplar_domain_full"] = h_df.apply(_reconstruct_human_domain, axis=1)

    key_cols = {"blind_id", "task_id"}
    h_renamed = h_df.rename(columns={c: f"{c}_human" for c in h_df.columns if c not in key_cols})
    l_renamed = l_df.rename(columns={c: f"{c}_llm" for c in l_df.columns if c not in key_cols})

    merged = (
        h_renamed.merge(l_renamed, on=["blind_id", "task_id"], how="inner")
        .merge(m_df, on="blind_id", how="left")
    )
    logger.info("Aligned %d human-LLM paired items on blind_id.", len(merged))

    irr_rows: List[Dict[str, Any]] = []

    # ---------------------------------------------------------
    # 1. Task 1 Categorical / Binary Reliability
    # ---------------------------------------------------------
    t1 = merged[merged["task_id"] == "Task1_KNN"].copy()
    t1_binary_cols = [
        "t1_c1_distance",
        "t1_c2_k_tradeoff",
        "t1_c3_decision_rule",
        "t1_c4_paradigm_term",
        "t1_c5_zero_hallucination",
        "t1_pass_binary",
    ]
    for col in t1_binary_cols:
        h_vals = pd.to_numeric(t1[f"{col}_human"], errors="coerce")
        l_vals = pd.to_numeric(t1[f"{col}_llm"], errors="coerce")
        valid = ~(h_vals.isna() | l_vals.isna())
        h_arr, l_arr = h_vals[valid].astype(int).to_numpy(), l_vals[valid].astype(int).to_numpy()

        pct_agree = float(np.mean(h_arr == l_arr))
        kappa = float(cohen_kappa_score(h_arr, l_arr)) if len(np.unique(np.concatenate([h_arr, l_arr]))) > 1 else 1.0
        ac1 = compute_gwets_ac1(h_arr, l_arr)

        irr_rows.append({
            "task": "Task1_KNN",
            "metric": col,
            "type": "Binary",
            "n": len(h_arr),
            "human_mean": round(float(np.mean(h_arr)), 4),
            "llm_mean": round(float(np.mean(l_arr)), 4),
            "percent_agreement": round(pct_agree, 4),
            "cohen_kappa": round(kappa, 4),
            "gwets_ac1": round(ac1, 4),
            "icc_2_1": np.nan,
            "weighted_kappa": np.nan,
        })

    llm_dom_col = "t1_exemplar_domain_llm" if "t1_exemplar_domain_llm" in t1.columns else None
    if "t1_exemplar_domain_full_human" in t1.columns and llm_dom_col:
        h_dom = t1["t1_exemplar_domain_full_human"].apply(_normalize_domain_bucket).to_numpy()
        l_dom = t1[llm_dom_col].apply(_normalize_domain_bucket).to_numpy()
        irr_rows.append({
            "task": "Task1_KNN",
            "metric": "t1_exemplar_domain",
            "type": "Nominal (8 buckets)",
            "n": len(h_dom),
            "human_mean": np.nan,
            "llm_mean": np.nan,
            "percent_agreement": round(float(np.mean(h_dom == l_dom)), 4),
            "cohen_kappa": round(float(cohen_kappa_score(h_dom, l_dom)), 4),
            "gwets_ac1": round(compute_gwets_ac1(h_dom, l_dom), 4),
            "icc_2_1": np.nan,
            "weighted_kappa": np.nan,
        })
    else:
        logger.warning(
            "Skipped t1_exemplar_domain IRR because column missing in LLM output. Available LLM cols: %s",
            [c for c in t1.columns if c.endswith("_llm")],
        )

    # ---------------------------------------------------------
    # 2. Task 2 Continuous / Ordinal Reliability
    # ---------------------------------------------------------
    t2 = merged[merged["task_id"] == "Task2_AIEthics"].copy()
    h_k = pd.to_numeric(t2["t2_unit_count_k_human"], errors="coerce")
    h_c1 = pd.to_numeric(t2["t2_code1_count_human"], errors="coerce")
    t2["t2_code1_ratio_human"] = np.where(h_k > 0, h_c1 / h_k, 0.0)

    t2_num_cols = [
        ("t2_unit_count_k", "Count", True),
        ("t2_quality_score", "Ordinal (1-5)", True),
        ("t2_code1_count", "Count", True),
        ("t2_code1_ratio", "Continuous [0,1]", False),
    ]
    for col, mtype, is_discrete in t2_num_cols:
        h_vals = pd.to_numeric(t2[f"{col}_human"], errors="coerce")
        l_vals = pd.to_numeric(t2[f"{col}_llm"], errors="coerce")
        valid = ~(h_vals.isna() | l_vals.isna())
        h_arr, l_arr = h_vals[valid].to_numpy(), l_vals[valid].to_numpy()

        icc = compute_icc_2_1(h_arr, l_arr)
        exact_agree = float(np.mean(np.isclose(h_arr, l_arr, atol=1e-4)))
        if is_discrete:
            h_int, l_int = np.round(h_arr).astype(int), np.round(l_arr).astype(int)
            w_kappa = float(cohen_kappa_score(h_int, l_int, weights="quadratic"))
            ac1 = compute_gwets_ac1(h_int, l_int)
        else:
            w_kappa = np.nan
            ac1 = np.nan

        irr_rows.append({
            "task": "Task2_AIEthics",
            "metric": col,
            "type": mtype,
            "n": len(h_arr),
            "human_mean": round(float(np.mean(h_arr)), 4),
            "llm_mean": round(float(np.mean(l_arr)), 4),
            "percent_agreement": round(exact_agree, 4),
            "cohen_kappa": np.nan,
            "gwets_ac1": round(ac1, 4) if not np.isnan(ac1) else np.nan,
            "icc_2_1": round(icc, 4),
            "weighted_kappa": round(w_kappa, 4) if not np.isnan(w_kappa) else np.nan,
        })

    irr_df = pd.DataFrame(irr_rows)
    irr_out = output_dir / f"{batch_name}_calibration_irr.csv"
    irr_df.to_csv(irr_out, index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------
    # 3. Cross-Model Differential Bias Check (Delta = LLM - Human)
    # ---------------------------------------------------------
    bias_metrics = [
        ("Task1_KNN", "t1_pass_binary"),
        ("Task2_AIEthics", "t2_unit_count_k"),
        ("Task2_AIEthics", "t2_quality_score"),
        ("Task2_AIEthics", "t2_code1_count"),
        ("Task2_AIEthics", "t2_code1_ratio"),
    ]
    bias_rows: List[Dict[str, Any]] = []
    for task_name, col in bias_metrics:
        sub = t1 if task_name == "Task1_KNN" else t2
        h_v = pd.to_numeric(sub[f"{col}_human"], errors="coerce")
        l_v = pd.to_numeric(sub[f"{col}_llm"], errors="coerce")
        sub = sub.assign(delta=l_v - h_v).dropna(subset=["delta"])

        groups_delta = []
        for model_id, grp in sub.groupby("model_id", sort=True):
            d = grp["delta"].to_numpy()
            groups_delta.append(d)
            if np.allclose(d, 0.0):
                p_wilcox = 1.0
            else:
                _, p_wilcox = stats.wilcoxon(d)
            bias_rows.append({
                "task": task_name,
                "metric": col,
                "model_id": model_id,
                "n": len(d),
                "mean_delta_llm_minus_human": round(float(np.mean(d)), 4),
                "sd_delta": round(float(np.std(d, ddof=1)), 4),
                "mae": round(float(np.mean(np.abs(d))), 4),
                "within_model_wilcoxon_p": round(float(p_wilcox), 4),
            })

        if len(groups_delta) >= 2 and not all(np.allclose(g, groups_delta[0][0]) for g in groups_delta):
            kw_stat, kw_p = stats.kruskal(*groups_delta)
        else:
            kw_stat, kw_p = 0.0, 1.0

        bias_rows.append({
            "task": task_name,
            "metric": col,
            "model_id": "ALL_MODELS (Kruskal-Wallis H on Delta)",
            "n": len(sub),
            "mean_delta_llm_minus_human": round(float(sub["delta"].mean()), 4),
            "sd_delta": round(float(sub["delta"].std(ddof=1)), 4),
            "mae": round(float(sub["delta"].abs().mean()), 4),
            "within_model_wilcoxon_p": round(float(kw_p), 4),
        })

    bias_df = pd.DataFrame(bias_rows)
    bias_out = output_dir / f"{batch_name}_calibration_model_bias.csv"
    bias_df.to_csv(bias_out, index=False, encoding="utf-8-sig")

    pairs_out = output_dir / f"{batch_name}_calibration_paired_records.csv"
    merged.to_csv(pairs_out, index=False, encoding="utf-8-sig")

    print("\n=== 1. HUMAN-LLM INTER-RATER RELIABILITY (n=72) ===")
    print(irr_df.to_string(index=False))
    print("\n=== 2. CROSS-MODEL DIFFERENTIAL BIAS CHECK (Delta = LLM - Human) ===")
    print(bias_df.to_string(index=False))
    logger.info("Calibration audit saved -> %s & %s", irr_out, bias_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Human-LLM IRR and Differential Bias Audit.")
    parser.add_argument("--batch-name", type=str, default="full_n50")
    parser.add_argument(
        "--human-csv",
        type=str,
        default="data/annotations/full_n50/full_n50_human_subsample_edited.csv",
    )
    parser.add_argument(
        "--llm-csv",
        type=str,
        default="data/annotations/full_n50/full_n50_llm_judge.csv",
    )
    args = parser.parse_args()

    run_calibration_audit(
        batch_name=args.batch_name,
        human_csv=args.human_csv,
        llm_csv=args.llm_csv,
    )