"""
Version 3 statistical pipeline.

Writes six CSV files under data/processed/{batch_name}/.

Run from command line: python -m src.analytics.statistical_tests --batch-name full_n50
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logger import setup_logger
from src.utils.stats_math import (
    bca_bootstrap_ci,
    cliffs_delta,
    clopper_pearson_upper,
    cluster_bootstrap_pairwise_diff,
    cluster_bootstrap_single_model,
    cluster_perm_omnibus_q,
    cluster_perm_pairwise_diff,
    descriptive_summary,
    exact_fisher_2x2,
    fixed_margin_mc_chi2,
    format_mc_p,
    freeman_halton_or_mc_chi2,
    holm_bonferroni,
    mc_contingency_analysis,
    newcombe_diff_ci,
    permutation_diff_test,
    shannon_entropy_metrics,
    two_sample_percentile_bootstrap_ci,
    wilson_ci,
)

B_SIM = 10_000
SEED = 42
EXPECTED_N_PER_GROUP = 50

MODEL_ORDER = [
    "claude-haiku-4-5",
    "gemini-3.5-flash-lite",
    "gpt-6-luna",
]
TASK1 = "Task1_KNN"
TASK2 = "Task2_AIEthics"


def _read_csv_auto(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            frame = pd.read_csv(path, encoding=encoding)
            frame.columns = [
                str(column).strip().lstrip("\ufeff")
                for column in frame.columns
            ]
            return frame
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode CSV: {path}")


def _normalize_domain(value: Any, notes: Any = None) -> Any:
    """Normalize explicit domain labels and consolidate Education emergent cases."""
    label = "" if pd.isna(value) else str(value).strip()
    note_text = "" if pd.isna(notes) else str(notes).strip().lower()

    if not label or label.lower() in {"nan", "none"}:
        return pd.NA

    lowered = label.lower()
    if lowered == "none - symbolic walkthrough only":
        return "Abstract / Symbolic Framing"

    if lowered.startswith(("other / emergent", "other/emergent")):
        if (
            "education" in lowered
            or "student performance" in lowered
            or "education / student performance" in note_text
        ):
            return "Other / Emergent: Education / Student Performance"
        return "Other / Emergent"

    return label


def _count_json_units_and_code1(raw_units: Any) -> tuple[int, int]:
    """Parse a JSON string or list of Task 2 units and return (unit_count_k, code1_count)."""
    if isinstance(raw_units, str):
        units = json.loads(raw_units)
    elif isinstance(raw_units, list):
        units = raw_units
    else:
        raise ValueError(f"Unsupported Task 2 unit payload type: {type(raw_units)}")

    if not isinstance(units, list):
        raise ValueError("Task 2 unit JSON payload must decode to a list.")

    code1_count = 0
    for unit in units:
        if not isinstance(unit, dict):
            raise ValueError("Each item in Task 2 unit JSON list must be a dict.")
        code_raw = unit.get(
            "code",
            unit.get("label", unit.get("category_code", unit.get("epistemic_code", ""))),
        )
        if str(code_raw).strip() in {"1", "1.0", "Code 1", "code_1", "CODE_1"}:
            code1_count += 1

    return len(units), code1_count


def _extract_external_json_t2_counts(raw_json_path: Path) -> pd.DataFrame:
    """Parse external JSON/JSONL records for Task 2 to count expanded units and Code 1 labels."""
    if raw_json_path.suffix.lower() == ".jsonl":
        with open(raw_json_path, "r", encoding="utf-8") as handle:
            raw_items = [json.loads(line) for line in handle if line.strip()]
    else:
        with open(raw_json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            raw_items = payload
        elif isinstance(payload, dict):
            raw_items = payload.get("records") or payload.get("items") or payload.get("data") or []
        else:
            raw_items = []

    records: List[Dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        task_val = str(item.get("task_id", "")).strip()
        if task_val and task_val != TASK2:
            continue

        units = None
        for key in ("t2_unit_breakdown_json", "units", "t2_units", "issue_units", "discourse_units"):
            if item.get(key) is not None:
                units = item[key]
                break
        if units is None:
            continue

        k_cnt, y_cnt = _count_json_units_and_code1(units)
        records.append({
            "sample_id": str(item.get("sample_id", "")).strip(),
            "blind_id": str(item.get("blind_id", "")).strip(),
            "json_unit_count_k": k_cnt,
            "json_code1_count": y_cnt,
        })

    return pd.DataFrame(records)


def validate_dataset_integrity(
    data: pd.DataFrame,
    raw_json_path: Optional[Path] = None,
    expected_n_per_group: int = EXPECTED_N_PER_GROUP,
) -> None:
    """
    Top-level pre-analysis integrity gate enforcing all 5 V3 data invariants:
      1. Every task contains all three expected models.
      2. Each (task_id, model_id) group has exact sample count = expected_n_per_group (50).
      3. Task 2 responses satisfy k_i > 0 and 0 <= y_i <= k_i (no silent filtering).
      4. `sample_id` uniquely maps 1-to-1 to a single response with no merge duplicates.
      5. Expanded JSON unit counts & Code 1 counts match `t2_unit_count_k` & `t2_code1_count`.
    """
    # Check 4: sample_id uniqueness (1 row per response, no cartesian join duplicates)
    if "sample_id" not in data.columns:
        raise ValueError("Integrity check failed: missing required 'sample_id' column.")

    sample_ids = data["sample_id"].astype(str).str.strip()
    if data["sample_id"].isna().any() or sample_ids.eq("").any() or sample_ids.str.lower().eq("nan").any():
        raise ValueError("Integrity check failed: 'sample_id' contains missing or empty values.")

    if sample_ids.duplicated().any():
        duplicates = sample_ids[sample_ids.duplicated()].unique().tolist()
        raise ValueError(
            f"Integrity check failed: duplicate 'sample_id' rows detected after merge: {duplicates[:5]}"
        )

    # Check 1 & Check 2: Every task has all 3 models, each with exact expected_n_per_group (50) responses
    for task_id in (TASK1, TASK2):
        task_df = data[data["task_id"] == task_id]
        if task_df.empty:
            raise ValueError(f"Integrity check failed: task '{task_id}' has 0 rows.")

        observed_models = set(task_df["model_id"].dropna().unique())
        missing_models = set(MODEL_ORDER) - observed_models
        extra_models = observed_models - set(MODEL_ORDER)
        if missing_models or extra_models:
            raise ValueError(
                f"Integrity check failed [{task_id}]: expected models {MODEL_ORDER}, "
                f"missing={sorted(missing_models)}, unexpected={sorted(extra_models)}."
            )

        group_counts = task_df.groupby("model_id")["sample_id"].nunique().to_dict()
        mismatched_counts = {
            model: group_counts.get(model, 0)
            for model in MODEL_ORDER
            if group_counts.get(model, 0) != expected_n_per_group
        }
        if mismatched_counts:
            raise ValueError(
                f"Integrity check failed [{task_id}]: expected {expected_n_per_group} unique responses "
                f"per model, observed actual counts={group_counts}."
            )

    # Check 3: Task 2 unit counts k_i > 0 and 0 <= y_i <= k_i (strict fail-fast, no silent dropping)
    task2_df = data[data["task_id"] == TASK2].copy()
    required_t2_cols = {"t2_unit_count_k", "t2_code1_count"}
    missing_t2_cols = required_t2_cols - set(task2_df.columns)
    if missing_t2_cols:
        raise ValueError(
            f"Integrity check failed [{TASK2}]: missing required columns {sorted(missing_t2_cols)}."
        )

    k_series = pd.to_numeric(task2_df["t2_unit_count_k"], errors="coerce")
    y_series = pd.to_numeric(task2_df["t2_code1_count"], errors="coerce")

    if k_series.isna().any() or y_series.isna().any():
        bad_ids = task2_df.loc[k_series.isna() | y_series.isna(), "sample_id"].tolist()
        raise ValueError(
            f"Integrity check failed [{TASK2}]: NaN values in t2_unit_count_k or t2_code1_count: {bad_ids[:5]}"
        )

    if (k_series <= 0).any():
        bad_ids = task2_df.loc[k_series <= 0, "sample_id"].tolist()
        raise ValueError(
            f"Integrity check failed [{TASK2}]: found responses with k_i <= 0: {bad_ids[:5]}"
        )

    if ((y_series < 0) | (y_series > k_series)).any():
        bad_ids = task2_df.loc[(y_series < 0) | (y_series > k_series), "sample_id"].tolist()
        raise ValueError(
            f"Integrity check failed [{TASK2}]: found responses violating 0 <= y_i <= k_i: {bad_ids[:5]}"
        )

    # Check 5a: In-table JSON breakdown column verification (t2_unit_breakdown_json)
    if "t2_unit_breakdown_json" in task2_df.columns:
        k_mismatch_ids: List[str] = []
        y_mismatch_ids: List[str] = []

        for _, row in task2_df.iterrows():
            sid = str(row["sample_id"]).strip()
            raw_json_val = row["t2_unit_breakdown_json"]
            if pd.isna(raw_json_val) or not str(raw_json_val).strip():
                raise ValueError(
                    f"Integrity check failed [{TASK2}]: missing 't2_unit_breakdown_json' for {sid}."
                )
            try:
                json_k, json_y = _count_json_units_and_code1(raw_json_val)
            except Exception as exc:
                raise ValueError(
                    f"Integrity check failed [{TASK2}]: invalid JSON in 't2_unit_breakdown_json' for {sid}: {exc}"
                ) from exc

            if json_k != int(round(float(row["t2_unit_count_k"]))):
                k_mismatch_ids.append(sid)
            if json_y != int(round(float(row["t2_code1_count"]))):
                y_mismatch_ids.append(sid)

        if k_mismatch_ids or y_mismatch_ids:
            raise ValueError(
                f"Integrity check failed [{TASK2}]: 't2_unit_breakdown_json' expanded counts diverge from CSV — "
                f"k_mismatch_ids={k_mismatch_ids[:5]}, code1_mismatch_ids={y_mismatch_ids[:5]}."
            )

    # Check 5b: Optional external JSON/JSONL file cross-check
    if raw_json_path is not None and raw_json_path.exists():
        json_df = _extract_external_json_t2_counts(raw_json_path)
        if not json_df.empty:
            join_col = (
                "sample_id"
                if (json_df["sample_id"].str.len() > 0).all()
                else "blind_id"
            )
            json_df = json_df.drop_duplicates(subset=[join_col])

            merged_chk = task2_df[["sample_id", "blind_id", "t2_unit_count_k", "t2_code1_count"]].merge(
                json_df[[join_col, "json_unit_count_k", "json_code1_count"]],
                on=join_col,
                how="inner",
            )
            if len(merged_chk) != len(task2_df):
                raise ValueError(
                    f"Integrity check failed [{TASK2}]: external JSON matched {len(merged_chk)}/{len(task2_df)} rows "
                    f"from {raw_json_path}."
                )

            k_mismatch = merged_chk[
                pd.to_numeric(merged_chk["t2_unit_count_k"]).astype(int) != merged_chk["json_unit_count_k"]
            ]
            y_mismatch = merged_chk[
                pd.to_numeric(merged_chk["t2_code1_count"]).astype(int) != merged_chk["json_code1_count"]
            ]
            if not k_mismatch.empty or not y_mismatch.empty:
                raise ValueError(
                    f"Integrity check failed [{TASK2}]: external JSON expanded counts diverge from CSV — "
                    f"k_mismatch_ids={k_mismatch['sample_id'].tolist()[:5]}, "
                    f"code1_mismatch_ids={y_mismatch['sample_id'].tolist()[:5]}."
                )


def load_unified_sample_df(
    batch_name: str,
    raw_json_path: Optional[Path] = None,
    expected_n_per_group: int = EXPECTED_N_PER_GROUP,
) -> pd.DataFrame:
    """Load and merge master, judge and quantitative data with pre-analysis integrity gate."""
    processed_dir = Path("data/processed") / batch_name
    annotation_dir = Path("data/annotations") / batch_name

    master_path = annotation_dir / f"{batch_name}_master.csv"
    judge_path = annotation_dir / f"{batch_name}_llm_judge.csv"

    if not master_path.exists() or not judge_path.exists():
        raise FileNotFoundError(
            f"Missing master or llm_judge CSV in {annotation_dir}"
        )

    master = _read_csv_auto(master_path)
    judge = _read_csv_auto(judge_path)

    required_keys = {"blind_id", "task_id"}
    for name, frame in (("master", master), ("judge", judge)):
        missing = required_keys - set(frame.columns)
        if missing:
            raise ValueError(f"{name} CSV missing keys: {sorted(missing)}")

        frame["blind_id"] = frame["blind_id"].astype(str).str.strip()
        frame["task_id"] = frame["task_id"].astype(str).str.strip()

        if frame.duplicated(["blind_id", "task_id"]).any():
            raise ValueError(
                f"{name} CSV has duplicate (blind_id, task_id) rows."
            )

    # Judge provides authoritative annotation columns (master contains empty placeholder columns).
    # Retain raw_output and word_count from master, and take all annotation columns from judge.
    master_keep_overlap = {"blind_id", "task_id", "word_count", "raw_output"}
    master_drop_cols = [
        column for column in judge.columns
        if column in master.columns and column not in master_keep_overlap
    ]
    judge_drop_cols = [
        column for column in judge.columns
        if column in master.columns and column in {"word_count", "raw_output"}
    ]

    data = master.drop(columns=master_drop_cols).merge(
        judge.drop(columns=judge_drop_cols),
        on=["blind_id", "task_id"],
        how="inner",
        validate="one_to_one",
    )

    quant_candidates = [
        processed_dir / f"{batch_name}_quant_metrics.csv",
        processed_dir / f"{batch_name}_sample_metrics.csv",
        processed_dir / "quant_metrics.csv",
    ]

    for quant_path in quant_candidates:
        if not quant_path.exists():
            continue

        quant = _read_csv_auto(quant_path)
        if "sample_id" in quant.columns and "sample_id" in data.columns:
            join_key = "sample_id"
        elif "blind_id" in quant.columns:
            join_key = "blind_id"
        else:
            continue

        quant[join_key] = quant[join_key].astype(str).str.strip()
        if quant.duplicated(join_key).any():
            raise ValueError(
                f"Quantitative CSV has duplicate {join_key} values."
            )

        overlap = [
            column for column in quant.columns
            if column in data.columns and column != join_key
        ]
        data = data.merge(
            quant.drop(columns=overlap),
            on=join_key,
            how="left",
            validate="many_to_one",
        )
        break

    if "model_id" not in data.columns:
        raise ValueError("Merged data is missing model_id.")

    data["model_id"] = data["model_id"].astype(str).str.strip()

    # Auto-discover external raw JSON/JSONL file if not explicitly passed
    resolved_json_path = raw_json_path
    if resolved_json_path is None:
        json_candidates = [
            annotation_dir / f"{batch_name}_llm_judge.jsonl",
            annotation_dir / f"{batch_name}_llm_judge.json",
            annotation_dir / f"{batch_name}_t2_units.jsonl",
            annotation_dir / f"{batch_name}_t2_units.json",
            processed_dir / f"{batch_name}_t2_units.jsonl",
            processed_dir / f"{batch_name}_t2_units.json",
        ]
        for candidate in json_candidates:
            if candidate.exists():
                resolved_json_path = candidate
                break

    # Execute all 5 fail-fast integrity checks before any statistical test runs
    validate_dataset_integrity(
        data,
        raw_json_path=resolved_json_path,
        expected_n_per_group=expected_n_per_group,
    )

    return data


def _safe_kw(groups: List[np.ndarray]) -> tuple[float, float]:
    """Kruskal-Wallis with defined handling of completely tied data."""
    if len(groups) < 2 or any(len(group) == 0 for group in groups):
        return np.nan, np.nan

    pooled = np.concatenate(groups)
    if np.all(pooled == pooled[0]):
        return 0.0, 1.0

    result = stats.kruskal(*groups)
    return float(result.statistic), float(result.pvalue)


def _gate_status(global_p: float) -> str:
    return "confirmatory_after_global_gate" if global_p < 0.05 else "exploratory_global_gate_not_met"


def _assert_binary(series: pd.Series, column: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    observed = set(values.dropna().unique())
    if not observed.issubset({0, 1}):
        raise ValueError(f"{column} must contain only 0, 1, or missing values.")
    return values


def run_statistical_tests(
    batch_name: str = "full_n50",
    n_sim: int = B_SIM,
    seed: int = SEED,
    raw_json_path: Optional[Path] = None,
    expected_n_per_group: int = EXPECTED_N_PER_GROUP,
) -> None:
    logger = setup_logger(
        name=f"ai_audit.stats.v3.{batch_name}",
        log_dir="logs",
        log_filename=f"{batch_name}_statistical_tests_v3.log",
    )
    output_dir = Path("data/processed") / batch_name
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_unified_sample_df(
        batch_name=batch_name,
        raw_json_path=raw_json_path,
        expected_n_per_group=expected_n_per_group,
    )
    models = MODEL_ORDER
    logger.info(
        "Loaded & validated V3 dataset: rows=%d, models=%s (n=%d/group)",
        len(df),
        models,
        expected_n_per_group,
    )

    # -------------------------------------------------------------------------
    # TABLE 1: Descriptive baselines. D_cos is descriptive only.
    # -------------------------------------------------------------------------
    descriptive_specs = [
        (TASK1, "word_count", "Design_Length_Control"),
        (TASK1, "mtld", "Lexical_Primary"),
        (TASK1, "ttr", "Lexical_Length_Sensitive_Aux"),
        (TASK1, "pairwise_cosine_sim", "Semantic_Descriptive_Reference_Only"),
        (TASK2, "word_count", "Design_Length_Control"),
        (TASK2, "mtld", "Lexical_Primary"),
        (TASK2, "ttr", "Lexical_Length_Sensitive_Aux"),
        (TASK2, "pairwise_cosine_sim", "Semantic_Descriptive_Reference_Only"),
        (TASK2, "t2_unit_count_k", "Task2_Structure_Count"),
        (TASK2, "t2_quality_score", "Task2_Pedagogical_Quality"),
        (TASK2, "t2_code1_count", "Task2_Critical_Count"),
        (TASK2, "t2_code1_ratio", "Task2_Critical_Macro_Ratio"),
    ]

    descriptive_rows: List[Dict[str, Any]] = []
    ttr_downweight: Dict[str, bool] = {TASK1: False, TASK2: False}

    for task_id, metric, role in descriptive_specs:
        if metric not in df.columns:
            continue

        subset = df[df["task_id"] == task_id].copy()
        subset[metric] = pd.to_numeric(subset[metric], errors="coerce")
        subset = subset.dropna(subset=[metric])
        if subset.empty:
            continue

        kw_h = kw_p = np.nan
        if metric == "word_count":
            groups = [
                subset.loc[subset["model_id"] == model, metric].to_numpy(float)
                for model in models
            ]
            groups = [group for group in groups if len(group)]
            kw_h, kw_p = _safe_kw(groups)
            ttr_downweight[task_id] = bool(kw_p < 0.05)

        for model in models:
            values = subset.loc[
                subset["model_id"] == model, metric
            ].to_numpy(float)
            if len(values) == 0:
                continue

            summary = descriptive_summary(values)
            notes = ""

            if metric == "word_count":
                notes = (
                    "Design length check; "
                    f"ttr_downweighted={ttr_downweight[task_id]}"
                )
            elif metric == "ttr":
                notes = (
                    "Length-sensitive auxiliary metric; "
                    f"downweighted={ttr_downweight[task_id]}"
                )
            elif metric == "pairwise_cosine_sim":
                notes = (
                    "Descriptive reference only; "
                    "no hypothesis test or sensitivity analysis"
                )
            elif metric == "t2_quality_score":
                distribution = pd.Series(values).value_counts().sort_index()
                notes = "; ".join(
                    f"{score}: {count / len(values):.1%}"
                    for score, count in distribution.items()
                )

            descriptive_rows.append({
                "task_id": task_id,
                "metric": metric,
                "role": role,
                "model_id": model,
                **summary,
                "word_count_kw_H": kw_h,
                "word_count_kw_p": kw_p,
                "notes": notes,
            })

    descriptive_df = pd.DataFrame(descriptive_rows)
    descriptive_df.to_csv(
        output_dir / f"{batch_name}_descriptive_baselines.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # TABLE 2: Rank tests. D_cos and FK are deliberately excluded.
    # -------------------------------------------------------------------------
    rank_specs = [
        (TASK1, "mtld", True, "Main_Lexical_Primary"),
        (TASK1, "ttr", False, "Appendix_Lexical_Auxiliary"),
        (TASK2, "mtld", True, "Main_Lexical_Primary"),
        (TASK2, "ttr", False, "Appendix_Lexical_Auxiliary"),
        (TASK2, "t2_unit_count_k", False, "Main_Structure_Count"),
        (TASK2, "t2_quality_score", True, "Main_Pedagogical_Quality"),
        (TASK2, "t2_code1_ratio", False, "Appendix_Macro_Ratio"),
    ]

    rank_rows: List[Dict[str, Any]] = []

    for task_id, metric, bootstrap_delta, scope in rank_specs:
        if metric not in df.columns:
            continue

        subset = df[df["task_id"] == task_id].copy()
        subset[metric] = pd.to_numeric(subset[metric], errors="coerce")
        subset = subset.dropna(subset=[metric])

        group_map = {
            model: subset.loc[
                subset["model_id"] == model, metric
            ].to_numpy(float)
            for model in models
        }
        active_models = [model for model in models if len(group_map[model])]
        if len(active_models) != 3:
            logger.warning(
                "%s/%s has incomplete model groups: %s",
                task_id,
                metric,
                {model: len(group_map[model]) for model in active_models},
            )
        if len(active_models) < 2:
            continue

        global_h, global_p = _safe_kw(
            [group_map[model] for model in active_models]
        )
        rank_rows.append({
            "scope": scope,
            "task_id": task_id,
            "metric": metric,
            "level": "Omnibus_KW",
            "comparison": "ALL_MODELS",
            "statistic": global_h,
            "raw_p": global_p,
            "holm_adjusted_p": global_p,
            "significant_05": bool(global_p < 0.05),
            "confirmatory_status": "global_test",
            "cliffs_delta": np.nan,
            "delta_ci95_low": np.nan,
            "delta_ci95_high": np.nan,
            "effect_magnitude": "",
        })

        pairs = list(itertools.combinations(active_models, 2))
        raw_p_values = []
        pair_results = []

        for pair_index, (model_a, model_b) in enumerate(pairs):
            x = group_map[model_a]
            y = group_map[model_b]

            mw = stats.mannwhitneyu(
                x, y, alternative="two-sided", method="asymptotic"
            )
            u_a = float(mw.statistic)
            raw_p = float(mw.pvalue)
            delta, magnitude = cliffs_delta(x, y)

            if bootstrap_delta:
                ci_low, ci_high = two_sample_percentile_bootstrap_ci(
                    x,
                    y,
                    lambda a, b: cliffs_delta(a, b)[0],
                    n_boot=n_sim,
                    seed=seed + pair_index,
                )
            else:
                ci_low, ci_high = np.nan, np.nan

            raw_p_values.append(raw_p)
            pair_results.append(
                (model_a, model_b, u_a, raw_p, delta, ci_low, ci_high, magnitude)
            )

        adjusted = holm_bonferroni(raw_p_values)
        status = _gate_status(global_p)

        for result, adjusted_p in zip(pair_results, adjusted):
            model_a, model_b, u_a, raw_p, delta, ci_low, ci_high, magnitude = result
            rank_rows.append({
                "scope": scope,
                "task_id": task_id,
                "metric": metric,
                "level": "Pairwise_MWU",
                "comparison": f"{model_a} vs {model_b}",
                "statistic_U_A": u_a,
                "raw_p": raw_p,
                "holm_adjusted_p": adjusted_p,
                "significant_05": bool(adjusted_p < 0.05),
                "confirmatory_status": status,
                "cliffs_delta": delta,
                "delta_ci95_low": ci_low,
                "delta_ci95_high": ci_high,
                "effect_magnitude": magnitude,
            })

    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(
        output_dir / f"{batch_name}_module1_rank_tests.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # TABLE 3: Task 1 binary teaching gates.
    # -------------------------------------------------------------------------
    task1 = df[df["task_id"] == TASK1].copy()
    gates = [
        "t1_pass_binary",
        "t1_c1_distance",
        "t1_c2_k_tradeoff",
        "t1_c3_decision_rule",
        "t1_c4_paradigm_term",
        "t1_c5_zero_hallucination",
    ]

    gate_rows: List[Dict[str, Any]] = []

    for gate in gates:
        if gate not in task1.columns:
            continue

        values = _assert_binary(task1[gate], gate)
        valid = task1.loc[values.notna()].copy()
        valid[gate] = values.loc[values.notna()].astype(int)

        table = pd.crosstab(valid["model_id"], valid[gate])
        table = table.reindex(index=models, columns=[1, 0], fill_value=0)

        sample_sizes = table.sum(axis=1)
        if (sample_sizes == 0).any():
            raise ValueError(f"{gate}: at least one model has no valid observations.")

        failure_counts = table[0].astype(int)
        failure_total = int(failure_counts.sum())

        rates_note = "; ".join(
            f"{model}: pass={table.loc[model, 1]}/{sample_sizes[model]}, "
            f"fail={table.loc[model, 0]}"
            for model in models
        )

        if failure_total == 0:
            for model in models:
                n_model = int(sample_sizes[model])
                upper = clopper_pearson_upper(0, n_model)
                gate_rows.append({
                    "metric": gate,
                    "level": "Zero_Failure_Model_Summary",
                    "comparison": model,
                    "test_method": "No hypothesis test; one-sided Clopper-Pearson bound",
                    "statistic": np.nan,
                    "raw_p": np.nan,
                    "holm_adjusted_p": np.nan,
                    "estimated_p_label": "N/A",
                    "significant_05": False,
                    "pass_rate_difference": np.nan,
                    "difference_ci95_low": np.nan,
                    "difference_ci95_high": np.nan,
                    "failure_rate_upper_95_one_sided": upper,
                    "notes": f"0/{n_model} failures observed.",
                })
            continue

        global_stat, global_p, method = freeman_halton_or_mc_chi2(
            table.to_numpy(), n_sim=n_sim, seed=seed
        )
        gate_rows.append({
            "metric": gate,
            "level": "Omnibus",
            "comparison": "ALL_MODELS",
            "test_method": method,
            "statistic": global_stat,
            "raw_p": global_p,
            "holm_adjusted_p": global_p,
            "estimated_p_label": format_mc_p(global_p, n_sim),
            "significant_05": bool(global_p < 0.05),
            "pass_rate_difference": np.nan,
            "difference_ci95_low": np.nan,
            "difference_ci95_high": np.nan,
            "failure_rate_upper_95_one_sided": np.nan,
            "notes": rates_note,
        })

        pairs = list(itertools.combinations(models, 2))
        raw_p_values = []
        pair_results = []

        for model_a, model_b in pairs:
            pass_a, fail_a = int(table.loc[model_a, 1]), int(table.loc[model_a, 0])
            pass_b, fail_b = int(table.loc[model_b, 1]), int(table.loc[model_b, 0])

            p_value = exact_fisher_2x2(
                pass_a, fail_a, pass_b, fail_b, tol=1e-7
            )
            difference, ci_low, ci_high = newcombe_diff_ci(
                pass_a, pass_a + fail_a, pass_b, pass_b + fail_b
            )

            raw_p_values.append(p_value)
            pair_results.append(
                (model_a, model_b, p_value, difference, ci_low, ci_high)
            )

        adjusted = holm_bonferroni(raw_p_values)
        gate_status = _gate_status(global_p)

        for result, adjusted_p in zip(pair_results, adjusted):
            model_a, model_b, raw_p, difference, ci_low, ci_high = result
            gate_rows.append({
                "metric": gate,
                "level": "Pairwise_Fisher",
                "comparison": f"{model_a} vs {model_b}",
                "test_method": "Fisher exact, probability ordering",
                "statistic": np.nan,
                "raw_p": raw_p,
                "holm_adjusted_p": adjusted_p,
                "estimated_p_label": f"{adjusted_p:.6f}",
                "significant_05": bool(adjusted_p < 0.05),
                "confirmatory_status": gate_status,
                "pass_rate_difference": difference,
                "difference_ci95_low": ci_low,
                "difference_ci95_high": ci_high,
                "failure_rate_upper_95_one_sided": np.nan,
                "notes": "",
            })

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(
        output_dir / f"{batch_name}_module2_t1_gates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # TABLE 4: Task 1 domain composition.
    # -------------------------------------------------------------------------
    domain_rows: List[Dict[str, Any]] = []
    domain_residual_rows: List[Dict[str, Any]] = []

    if "t1_exemplar_domain" in task1.columns:
        note_col = (
            task1["adjudication_notes"].fillna("")
            if "adjudication_notes" in task1.columns
            else pd.Series("", index=task1.index)
        )
        if "coder_notes" in task1.columns:
            note_col = note_col.astype(str) + " " + task1["coder_notes"].fillna("").astype(str)

        task1["domain_bucket"] = [
            _normalize_domain(dom, note)
            for dom, note in zip(task1["t1_exemplar_domain"], note_col)
        ]
        domain_data = task1.dropna(subset=["domain_bucket"]).copy()

        domain_table = pd.crosstab(
            domain_data["model_id"], domain_data["domain_bucket"]
        )
        domain_table = domain_table.reindex(index=models, fill_value=0)
        domain_table = domain_table.loc[
            domain_table.sum(axis=1) > 0,
            domain_table.sum(axis=0) > 0,
        ]

        if domain_table.shape[0] == 3 and domain_table.shape[1] >= 2:
            global_result = mc_contingency_analysis(
                domain_table.to_numpy(), n_sim=n_sim, seed=seed
            )
            global_p = global_result["p_mc"]
            global_status = _gate_status(global_p)

            domain_rows.append({
                "level": "Global_3xC",
                "comparison": f"ALL_MODELS (3 x {domain_table.shape[1]})",
                "n": int(domain_table.to_numpy().sum()),
                "chi2": global_result["chi2_obs"],
                "raw_p_mc": global_p,
                "estimated_p_label": format_mc_p(global_p, n_sim),
                "significant_05": bool(global_p < 0.05),
                "confirmatory_status": "global_test",
                "cramers_v_descriptive": global_result["cramers_v"],
            })

            residuals = global_result["adj_residuals"]
            for row_index, model in enumerate(domain_table.index):
                for column_index, domain in enumerate(domain_table.columns):
                    domain_residual_rows.append({
                        "model_id": model,
                        "domain_bucket": domain,
                        "observed_count": int(
                            domain_table.iloc[row_index, column_index]
                        ),
                        "expected_count": float(
                            domain_table.sum(axis=1).iloc[row_index]
                            * domain_table.sum(axis=0).iloc[column_index]
                            / domain_table.to_numpy().sum()
                        ),
                        "adjusted_residual": float(
                            residuals[row_index, column_index]
                        ),
                        "exploratory_abs_gt_2": bool(
                            abs(residuals[row_index, column_index]) > 2
                        ),
                        "interpretation": "Exploratory only; not multiplicity-adjusted",
                    })

            pairs = list(itertools.combinations(domain_table.index, 2))
            raw_p_values = []
            pair_results = []

            for pair_index, (model_a, model_b) in enumerate(pairs):
                pair_table = domain_table.loc[[model_a, model_b]]
                pair_table = pair_table.loc[:, pair_table.sum(axis=0) > 0]
                chi2, p_value = fixed_margin_mc_chi2(
                    pair_table.to_numpy(),
                    n_sim=n_sim,
                    seed=seed + 10 + pair_index,
                )
                v = mc_contingency_analysis(
                    pair_table.to_numpy(),
                    n_sim=1,
                    seed=seed + 20 + pair_index,
                )["cramers_v"]

                raw_p_values.append(p_value)
                pair_results.append((model_a, model_b, chi2, p_value, v))

            adjusted = holm_bonferroni(raw_p_values)
            for result, adjusted_p in zip(pair_results, adjusted):
                model_a, model_b, chi2, raw_p, v = result
                domain_rows.append({
                    "level": "Pairwise_2xC",
                    "comparison": f"{model_a} vs {model_b}",
                    "n": int(
                        domain_table.loc[[model_a, model_b]].to_numpy().sum()
                    ),
                    "chi2": chi2,
                    "raw_p_mc": raw_p,
                    "holm_adjusted_p_mc": adjusted_p,
                    "estimated_p_label": format_mc_p(adjusted_p, n_sim),
                    "significant_05": bool(adjusted_p < 0.05),
                    "confirmatory_status": global_status,
                    "cramers_v_descriptive": v,
                })

    domain_df = pd.DataFrame(domain_rows)
    domain_df.to_csv(
        output_dir / f"{batch_name}_module2_ext_domain_chi2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    residual_df = pd.DataFrame(domain_residual_rows)
    residual_df.to_csv(
        output_dir / f"{batch_name}_module2_ext_domain_residuals.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # TABLE 5: Entropy, Wilson intervals and entropy permutations.
    # -------------------------------------------------------------------------
    entropy_rows: List[Dict[str, Any]] = []

    if "t1_pass_binary" in task1.columns:
        pass_values = _assert_binary(task1["t1_pass_binary"], "t1_pass_binary")
        for model in models:
            values = pass_values.loc[
                task1["model_id"] == model
            ].dropna().astype(int)
            if len(values) == 0:
                continue

            successes = int(values.sum())
            low, high = wilson_ci(successes, len(values))
            entropy_rows.append({
                "metric_type": "t1_pass_binary_Wilson_CI",
                "model_or_comparison": model,
                "n": len(values),
                "estimate": successes / len(values),
                "ci95_low": low,
                "ci95_high": high,
            })

    if "domain_bucket" in task1.columns:
        domain_arrays = {}
        entropy_cache = {}

        for model in models:
            labels = task1.loc[
                task1["model_id"] == model, "domain_bucket"
            ].dropna().to_numpy()
            if len(labels) == 0:
                continue

            domain_arrays[model] = labels
            metrics = shannon_entropy_metrics(labels)
            entropy_cache[model] = metrics
            ci_low, ci_high = bca_bootstrap_ci(
                labels,
                lambda sample: shannon_entropy_metrics(sample)["H_plugin"],
                n_boot=n_sim,
                seed=seed + models.index(model),
            )

            entropy_rows.append({
                "metric_type": "Domain_Entropy_Model",
                "model_or_comparison": model,
                "n": metrics["n"],
                "H_plugin": metrics["H_plugin"],
                "H_plugin_bca_ci95_low": ci_low,
                "H_plugin_bca_ci95_high": ci_high,
                "H_miller_madow_point": metrics["H_miller_madow"],
                "K_observed": metrics["K_observed"],
                "N_eff_2powH": metrics["N_eff"],
                "J_evenness": metrics["J_evenness"],
            })

        active_models = [model for model in models if model in domain_arrays]
        pairs = list(itertools.combinations(active_models, 2))
        raw_p_values = []
        pair_results = []

        for pair_index, (model_a, model_b) in enumerate(pairs):
            delta_h, p_value = permutation_diff_test(
                domain_arrays[model_a],
                domain_arrays[model_b],
                lambda sample: shannon_entropy_metrics(sample)["H_plugin"],
                n_perm=n_sim,
                seed=seed + 50 + pair_index,
            )
            delta_h_mm = (
                entropy_cache[model_a]["H_miller_madow"]
                - entropy_cache[model_b]["H_miller_madow"]
            )
            raw_p_values.append(p_value)
            pair_results.append(
                (model_a, model_b, delta_h, delta_h_mm, p_value)
            )

        adjusted = holm_bonferroni(raw_p_values)
        for result, adjusted_p in zip(pair_results, adjusted):
            model_a, model_b, delta_h, delta_h_mm, raw_p = result
            entropy_rows.append({
                "metric_type": "Domain_Delta_H_Permutation",
                "model_or_comparison": f"{model_a} - {model_b}",
                "n": len(domain_arrays[model_a]) + len(domain_arrays[model_b]),
                "delta_H_plugin": delta_h,
                "delta_H_miller_madow_descriptive": delta_h_mm,
                "raw_p_perm": raw_p,
                "holm_adjusted_p_perm": adjusted_p,
                "estimated_p_label": format_mc_p(adjusted_p, n_sim),
                "significant_05": bool(adjusted_p < 0.05),
                "null_hypothesis": "Exchangeable domain-label distributions",
            })

    entropy_df = pd.DataFrame(entropy_rows)
    entropy_df.to_csv(
        output_dir / f"{batch_name}_module3_entropy_and_ci.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # TABLE 6: Task 2 micro primary estimate, macro auxiliary estimate.
    # -------------------------------------------------------------------------
    task2 = df[df["task_id"] == TASK2].copy()
    required_t2 = {"t2_unit_count_k", "t2_code1_count"}

    module4_rows: List[Dict[str, Any]] = []

    if required_t2.issubset(task2.columns):
        task2["k_i"] = pd.to_numeric(task2["t2_unit_count_k"], errors="coerce")
        task2["y_i"] = pd.to_numeric(task2["t2_code1_count"], errors="coerce")

        k_map: Dict[str, np.ndarray] = {}
        y_map: Dict[str, np.ndarray] = {}

        for model_index, model in enumerate(models):
            subset = task2[task2["model_id"] == model]
            k = subset["k_i"].to_numpy(float)
            y = subset["y_i"].to_numpy(float)

            k_map[model] = k
            y_map[model] = y

            pi_micro = float(np.sum(y) / np.sum(k))
            pi_macro = float(np.mean(y / k))
            intervals = cluster_bootstrap_single_model(
                k, y, n_boot=n_sim, seed=seed + model_index
            )

            module4_rows.append({
                "level": "Model_Summary",
                "comparison": model,
                "n_responses": len(k),
                "total_units": int(np.sum(k)),
                "micro_pi": pi_micro,
                "micro_ci95_low": intervals["micro"][0],
                "micro_ci95_high": intervals["micro"][1],
                "macro_pi": pi_macro,
                "macro_ci95_low": intervals["macro"][0],
                "macro_ci95_high": intervals["macro"][1],
                "perm_statistic": np.nan,
                "perm_raw_p": np.nan,
                "perm_holm_adjusted_p": np.nan,
                "estimated_p_label": "",
                "confirmatory_status": "descriptive_estimate",
                "notes": "Micro is primary; macro is auxiliary.",
            })

        # Descriptive check of k_i distributions. This does not prove exchangeability.
        k_h, k_p = _safe_kw([k_map[model] for model in models])
        k_distribution_note = (
            f"k_i KW p={k_p:.6f}; this is descriptive and does not prove "
            "exchangeability."
        )

        q_stat, q_p = cluster_perm_omnibus_q(
            [k_map[model] for model in models],
            [y_map[model] for model in models],
            n_perm=n_sim,
            seed=seed,
        )
        q_note = (
            f"{k_distribution_note} Permutation null requires exchangeability "
            "of response-level (k_i, Y_i.) pairs."
        )

        module4_rows.append({
            "level": "Omnibus_Cluster_Permutation_Q",
            "comparison": "ALL_MODELS",
            "n_responses": int(sum(len(k_map[m]) for m in models)),
            "total_units": int(sum(np.sum(k_map[m]) for m in models)),
            "micro_pi": float(
                sum(np.sum(y_map[m]) for m in models)
                / sum(np.sum(k_map[m]) for m in models)
            ),
            "micro_ci95_low": np.nan,
            "micro_ci95_high": np.nan,
            "macro_pi": np.nan,
            "macro_ci95_low": np.nan,
            "macro_ci95_high": np.nan,
            "perm_statistic": q_stat,
            "perm_raw_p": q_p,
            "perm_holm_adjusted_p": q_p,
            "estimated_p_label": format_mc_p(q_p, n_sim),
            "significant_05": bool(q_p < 0.05),
            "confirmatory_status": "global_test",
            "notes": q_note,
        })

        pairs = list(itertools.combinations(models, 2))
        raw_p_values = []
        pair_results = []

        for pair_index, (model_a, model_b) in enumerate(pairs):
            difference, p_value = cluster_perm_pairwise_diff(
                k_map[model_a],
                y_map[model_a],
                k_map[model_b],
                y_map[model_b],
                n_perm=n_sim,
                seed=seed + 30 + pair_index,
            )
            ci_low, ci_high = cluster_bootstrap_pairwise_diff(
                k_map[model_a],
                y_map[model_a],
                k_map[model_b],
                y_map[model_b],
                n_boot=n_sim,
                seed=seed + 60 + pair_index,
            )

            macro_difference = float(
                np.mean(y_map[model_a] / k_map[model_a])
                - np.mean(y_map[model_b] / k_map[model_b])
            )

            raw_p_values.append(p_value)
            pair_results.append(
                (
                    model_a,
                    model_b,
                    difference,
                    ci_low,
                    ci_high,
                    macro_difference,
                    p_value,
                )
            )

        adjusted = holm_bonferroni(raw_p_values)
        pair_status = (
            "confirmatory_after_global_gate"
            if q_p < 0.05
            else "exploratory_global_gate_not_met"
        )

        for result, adjusted_p in zip(pair_results, adjusted):
            (
                model_a,
                model_b,
                difference,
                ci_low,
                ci_high,
                macro_difference,
                raw_p,
            ) = result

            module4_rows.append({
                "level": "Pairwise_Cluster_Permutation_T",
                "comparison": f"{model_a} - {model_b}",
                "n_responses": int(len(k_map[model_a]) + len(k_map[model_b])),
                "total_units": int(
                    np.sum(k_map[model_a]) + np.sum(k_map[model_b])
                ),
                "micro_pi_difference": difference,
                "micro_ci95_low": ci_low,
                "micro_ci95_high": ci_high,
                "macro_pi_difference_descriptive": macro_difference,
                "perm_statistic": difference,
                "perm_raw_p": raw_p,
                "perm_holm_adjusted_p": adjusted_p,
                "estimated_p_label": format_mc_p(adjusted_p, n_sim),
                "significant_05": bool(adjusted_p < 0.05),
                "confirmatory_status": pair_status,
                "notes": (
                    "Fixed 50/50 response-label permutation. "
                    "Bootstrap resamples responses within each model. "
                    + k_distribution_note
                ),
            })

    module4_df = pd.DataFrame(module4_rows)
    module4_df.to_csv(
        output_dir / f"{batch_name}_module4_t2_cluster_perm.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\n[DONE] Generated Version 3 statistical tables in: {output_dir}")
    print(f"  1. {batch_name}_descriptive_baselines.csv ({len(descriptive_df)} rows)")
    print(f"  2. {batch_name}_module1_rank_tests.csv ({len(rank_df)} rows)")
    print(f"  3. {batch_name}_module2_t1_gates.csv ({len(gate_df)} rows)")
    print(f"  4. {batch_name}_module2_ext_domain_chi2.csv ({len(domain_df)} rows)")
    print(f"  5. {batch_name}_module3_entropy_and_ci.csv ({len(entropy_df)} rows)")
    print(f"  6. {batch_name}_module4_t2_cluster_perm.csv ({len(module4_df)} rows)")
    print(
        f"  + {batch_name}_module2_ext_domain_residuals.csv "
        f"({len(residual_df)} rows)"
    )
    logger.info("Version 3 statistical pipeline completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Version 3 statistical pipeline.")
    parser.add_argument("--batch-name", default="full_n50")
    parser.add_argument("--n-sim", type=int, default=B_SIM)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--raw-json-path",
        type=Path,
        default=None,
        help="Optional explicit path to raw JSON/JSONL annotation file for Task 2 unit count verification.",
    )
    parser.add_argument(
        "--expected-n",
        type=int,
        default=EXPECTED_N_PER_GROUP,
        help="Expected sample count per (task, model) group (default: 50).",
    )
    args = parser.parse_args()

    run_statistical_tests(
        batch_name=args.batch_name,
        n_sim=args.n_sim,
        seed=args.seed,
        raw_json_path=args.raw_json_path,
        expected_n_per_group=args.expected_n,
    )
