"""
Stratified Random Subsampling for Human-LLM Calibration Audit.

Reads the gitignored `{batch}_master.csv` to draw a balanced stratified random
sample across (model_id x task_id), and exports a strictly blinded CSV
(`{batch}_human_subsample.csv`) containing pre-formatted annotation columns
aligned with codebook_v1.2.

Usage:
    python -m src.preprocessing.sample_human_audit --batch-name full_n50 --per-stratum 12
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.logger import setup_logger


def create_human_subsample(
    batch_name: str = "full_n50",
    per_stratum: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    logger = setup_logger(
        name=f"ai_audit.subsample.{batch_name}",
        log_dir="logs",
        log_filename=f"{batch_name}_human_subsample.log",
    )

    ann_dir = Path("data/annotations") / batch_name
    master_csv = ann_dir / f"{batch_name}_master.csv"
    out_csv = ann_dir / f"{batch_name}_human_subsample.csv"

    if not master_csv.exists():
        raise FileNotFoundError(
            f"Master lookup file not found: {master_csv}. "
            f"Run `python -m src.preprocessing.export_annotations --batch-name {batch_name}` first."
        )

    master_df = pd.read_csv(master_csv, dtype=str).fillna("")

    # Stratified sampling across (model_id x task_id)
    sampled_groups = []
    for (model_id, task_id), group in master_df.groupby(["model_id", "task_id"], sort=True):
        if len(group) < per_stratum:
            raise ValueError(
                f"Stratum ({model_id}, {task_id}) only has {len(group)} items, "
                f"cannot sample {per_stratum}."
            )
        sampled = group.sample(n=per_stratum, random_state=seed)
        sampled_groups.append(sampled)
        logger.info("Sampled %d items from stratum (%s, %s)", per_stratum, model_id, task_id)

    sub_df = pd.concat(sampled_groups, ignore_index=True)

    # Re-shuffle the combined subsample so tasks/models are interleaved during human coding
    sub_df = sub_df.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)

    # Strictly strip unblinding keys (model_id, sample_id, iteration) before export
    blind_cols = ["blind_id", "task_id", "word_count", "raw_output"]
    human_df = sub_df[blind_cols].copy()

    # Append empty annotation columns matching codebook_v1.2 / llm_judge schema
    annotation_cols = [
        # Task 1 columns
        "t1_c1_distance",
        "t1_c2_k_tradeoff",
        "t1_c3_decision_rule",
        "t1_c4_paradigm_term",
        "t1_c5_zero_hallucination",
        "t1_pass_binary",
        "t1_exemplar_evidence",
        "t1_exemplar_domain",
        # Task 2 columns
        "t2_unit_count_k",
        "t2_quality_score",
        "t2_code1_count",
        "t2_code1_ratio",
        "t2_unit_breakdown_json",
        # Shared notes
        "human_coder_notes",
    ]
    for col in annotation_cols:
        human_df[col] = ""

    human_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(
        "Exported blinded human calibration subsample (%d items) -> %s",
        len(human_df),
        out_csv,
    )
    return human_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create stratified blinded subsample for human audit.")
    parser.add_argument("--batch-name", type=str, default="full_n50", help="Batch directory name")
    parser.add_argument(
        "--per-stratum",
        type=int,
        default=12,
        help="Samples per (model x task) cell (default: 12 -> 72 total for 3x2 design)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    df = create_human_subsample(
        batch_name=args.batch_name,
        per_stratum=args.per_stratum,
        seed=args.seed,
    )
    print(f"\nCreated {len(df)} stratified blind items -> data/annotations/{args.batch_name}/{args.batch_name}_human_subsample.csv")