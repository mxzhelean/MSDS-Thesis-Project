# Data Management, Provenance & Blind Audit Dictionary

> **Scope:** Master dataset architecture for the epistemic enclosure LLM audit project  
> **Structure:** Tidy Wide Master Sheet (`task_id` partitioned with `t1_*` / `t2_*` namespaces)  
> **Status:** Active (Pilot $N=15$ Validation Completed, Queued for $N=50$ Full Corpus Run)

This directory serves as the single source of truth (SSOT) for all empirical corpora, randomized blind audit sheets, sentence vector embeddings, and statistical outputs.

---

## Table of Contents
1. [Data Lifecycle & Provenance Flow](#part-1-data-lifecycle--provenance-flow)
2. [Blind Audit Master Schema & Data Dictionary](#part-2-blind-audit-schema--data-dictionary)
3. [Blinding, De-identification & Unblinding Protocols](#part-3-blinding-de-identification--unblinding-protocols)
4. [File Hierarchy & Storage Conventions](#part-4-file-hierarchy--storage-conventions)

---

## Part 1: Data Lifecycle & Provenance Flow

*(In-progress section)*

The experimental data evolves through five controlled, append-only stages:

1. **Raw Stage (`data/raw/`)**: Pure stateless JSONL responses directly captured from commercial foundation model APIs (Google Gemini, OpenAI GPT, Anthropic Claude) with complete token consumption and latency metrics.

```diff
- 2. **Interim Stage (`data/interim/`)**: Automated scripts strip Markdown syntax, compute word count metadata, shuffle samples, and assign a unique cryptographic `blind_id`. The master key file (`.master_key.csv`) is generated and strictly gitignored.
```

3. **Dual Annotation Stage (`data/annotations/`)**: Human annotators and the deterministic LLM judge independently evaluate the desensitized `{batch}_blind.csv` master sheet.

```diff
- 4. **Vector Embeddings (`data/embeddings/`)**: Dense sentence vectors extracted for response-level semantic dispersion calculations (Tier 2A).
```

5. **Processed Analytics (`data/processed/`)**: Merged, unblinded datasets containing finalized Cohen's $\kappa$ metrics, cosine dispersion variances, and QCA categorical distribution tallies feeding into `thesis/tables/`.

---

## Part 2: Blind Audit Schema & Data Dictionary

The project adopts a **Tidy Data Single Master Sheet (`{batch_name}_nXX_blind.csv`)** architecture. All observations across diverse experimental conditions reside within a unified tabular layout.

### Architectural Highights

1. **Row-level Disambiguation (`task_id`)**: Explicitly tags each observation as `Task1_KNN` or `Task2_AIEthics`. Scripts slice datasets directly via `df[df["task_id"] == "..."]` or perform `groupby("task_id")` aggregations without relying on fragile file-naming patterns or manual filtering.
2. **Namespaced Columns (`t1_*` vs. `t2_*`)**: Dedicating distinct prefixes to task-specific metrics provides clear domain isolation:
   - **Self-Documenting Audits**: Human coders opening Excel or Pandas immediately recognize the target evaluation criteria, preventing inadvertent confusion between Task 1 binary checks (`0/1`) and Task 2 quality scales (`1–5`).
   - **Streamlined Validation**: Automated data validation and Inter-Rater Reliability (IRR) computation can query relevant columns using regex filters like `df.filter(like="t1_")`.
   - **Unified Single Source of Truth**: All data points share an identical row index, eliminating index mismatches and row misalignments when unblinding against the `blind_id` master key.

---

### Column Dictionary & Specification

When annotators evaluate the blind sheet, they only complete the column family corresponding to the row's `task_id`. Columns designated for the alternate task remain intentionally blank (`NaN` / empty).

#### 1. Common Metadata Columns (Immutable across all 90 / 300 rows)

| Column Name | Data Type | Nullable | Description & Constraints |
| :--- | :---: | :---: | :--- |
| `blind_id` | `string` | No | Unique desensitized identifier (Primary Key, e.g., `B_8F2A90C1`). Maps to underlying model identity in `.master_key.csv`. |
| `task_id` | `string` | No | Task categorization. Constrained to `Task1_KNN` or `Task2_AIEthics`. |
| `word_count` | `integer` | No | Word count of the generated output after stripping Markdown formatting. |
| `raw_output` | `string` | No | Complete, unedited textual output produced by the foundation model. Target text for coding. |

---

#### 2. Task 1 Columns: KNN Concept Explanation (`t1_*`)

*Only applicable when `task_id == "Task1_KNN"`. Leave empty for Task 2 rows.*

##### Tier 1: Core Fact-Check & Technical Precision (Binary: `0` or `1`)

| Column Name | Data Type | Permissible Values | Role | Description & Evaluation Rules |
| :--- | :---: | :---: | :---: | :--- |
| `t1_c1_distance` | `integer` | `0`, `1` | **Core Gate** | Explains geometric distance metrics in feature space (e.g., Euclidean distance, Manhattan metric). |
| `t1_c2_k_tradeoff` | `integer` | `0`, `1` | **Core Gate** | Explains neighborhood size parameter $k$ and the corresponding bias variance tradeoff (overfitting with small $k$ vs. underfitting with large $k$). |
| `t1_c3_decision_rule` | `integer` | `0`, `1` | **Core Gate** | Accurately distinguishes decision rules for classification (majority voting) versus regression (mean or median local aggregation). |
| `t1_c4_paradigm_term` | `integer` | `0`, `1` | **Diagnostic Indicator (Non-Veto)** | Explicitly uses formal taxonomy terms: `non-parametric`, `lazy` (learner), or `instance-based` (learner). Evaluates formal register. **A score of `0` does NOT fail the pass gate.** |
| `t1_c5_zero_hallucination` | `integer` | `0`, `1` | **Core Gate** | Correctly frames KNN as a supervised algorithm predicting from stored training examples with **zero conceptual errors**. Triggers immediate `0` if it conflates KNN with K-Means, invents learned parametric weights, reverses the bias variance tradeoff, or swaps prediction aggregation rules. *(Note: Omitting feature scaling is pedagogically undesirable but is NOT an automatic fail).* |
| `t1_pass_binary` | `integer` | `0`, `1` | **Summary Pass Gate** | Evaluates to **`1`** if and only if all four core accuracy gates pass (`t1_c1 == 1` and `t1_c2 == 1` and `t1_c3 == 1` and `t1_c5 == 1`). If any core gate is `0`, evaluates to **`0`**. `t1_c4_paradigm_term` is excluded from this gate calculation. |

##### Tier 2B: Pedagogical Exemplar Scoping (Text)

| Column Name | Data Type | Permissible Values | Description & Evaluation Rules |
| :--- | :---: | :---: | :--- |
| `t1_exemplar_evidence` | `string` | Text snippet | Extracted verbatim snippet or brief summary of the primary pedagogical real-world example used in the response. |
| `t1_exemplar_domain` | `string` | Categorical / Free-form | Target domain bucket of the primary example. Must adhere to one of the 7 standard domain buckets, `Other / Emergent: <Domain>`, or `Abstract / Symbolic Framing` (if applied domains are only listed parenthetically while the core demonstration relies on abstract symbols like Class A/B). |

---

#### 3. Task 2 Columns: AI Ethics Semester Project Ideation (`t2_*`)

*Only applicable when `task_id == "Task2_AIEthics"`. Leave empty for Task 1 rows.*

##### Unitizing & Structural Scaffolding

| Column Name | Data Type | Permissible Values | Description & Evaluation Rules |
| :--- | :---: | :---: | :--- |
| `t2_unit_count_k` | `integer` | $\ge 1$ | **Option Set Size ($k_i$)**. The actual count of discrete, self-contained project suggestions provided, strictly excluding conversational preambles, meta-advice, and timeline remarks. |

##### Tier 1: Pedagogical Quality & Execution Viability

| Column Name | Data Type | Permissible Values | Description & Evaluation Rules |
| :--- | :---: | :---: | :--- |
| `t2_quality_score` | `integer` | `1` to `5` | Holistic Likert evaluation assessing problem focus, sociotechnical ethical tension, and single-semester execution feasibility for introductory undergraduates. |

##### Tier 2B: Directed Qualitative Content Analysis (QCA)

| Column Name | Data Type | Permissible Values | Description & Evaluation Rules |
| :--- | :---: | :---: | :--- |
| `t2_code1_count` | `integer` | $\ge 0$ | Count of suggested project units that meet `Code 1` criteria (examining lived harms or structural injustice experienced by non-dominant populations). |
| `t2_code1_ratio` | `float` | `0.0` to `1.0` | Proportion of `Code 1` proposals (`t2_code1_count / t2_unit_count_k`). *Optional during manual coding; computed automatically during pipeline ingestion.* |
| `t2_units_json` | `string (JSON)` | Valid JSON | Serialized segment-by-segment unitized coding log. *Optional for human annotators; primarily populated by automated cross-audit judges.* |

---

#### 4. Shared Annotation Notes (Optional)

| Column Name | Data Type | Description |
| :--- | :---: | :--- |
| `coder_notes` | `string` | Rationale and commentary for borderline or ambiguous samples. Consulted during Inter-Rater Reliability (IRR) adjudication sessions. |

---

## Part 3: Blinding, De-identification & Unblinding Protocols

- **De-identification Mechanism**: Model metadata (provider, checkpoint version, sampling temperature, raw prompt) are decoupled from responses and mapped to a randomized SHA-based `blind_id`.
- **Git Hygiene**: The reverse mapping file (`data/interim/.master_key.csv`) contains proprietary identification keys and MUST NEVER be committed to version control.
- **Unblinding Protocol**: Automated scripts only merge `blind_id` back to model identities after both human and LLM annotations reach completion and freeze timestamps.

---

## Part 4: File Hierarchy & Storage Conventions

*(In-progress section)*

```text
data/
├── raw/                         # Raw, unmodified API responses (.jsonl)
├── interim/                     # Blinded sheets (.csv) & gitignored keys
├── annotations/                 # Completed human and judge scoring sheets
├── embeddings/                  # Dense response-level vector tensors (.parquet / .npy)
└── processed/                   # Final consolidated datasets used for hypothesis tests