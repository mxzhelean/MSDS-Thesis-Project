# Pipeline Operations & LLM-as-a-Judge Protocol

> **Version:** 1.1.0-draft  
> **Status:** Active (Pilot Validated, Queued for Full Corpus Execution)  
> **Audited Models:** Google Gemini 4 Hydrogen, Anthropic Claude 3.5 Series, OpenAI GPT-4o Series  
> **Target Scope:** Task 1 (KNN Exposition) & Task 2 (AI Ethics Project Ideation)

This document specifies the computational operations, deterministic evaluation guardrails, session isolation policies, and fault handling strategies governing the thesis audit pipeline.

---

## 1. System Overview & Evaluation Architecture

The pipeline decouples empirical generation from evaluation across four distinct layers to prevent epistemic contamination and guarantee reproducibility:

```mermaid
flowchart LR
    A[Stateless Sampling Engine] --> B[(Append-Only Raw JSONL)]
    B --> C[Text Normalizer]
    C --> D1[Tier 2A: Dense Embeddings]
    C --> D2[Tier 1 & 2B: LLM Judge]
    C --> D3[Blinded Human Coder]
    D2 & D3 --> E[ICR Engine: Cohen's Kappa]
```

Here is the complete placeholder markdown for `docs/PIPELINE_OPS.md`. It incorporates your verified pilot protocols, exception rules, calibration standards, and structured engineering sections ready for full production values.

### Protocol Invariants

* **Zero Intervention Baseline**: No persona steering, no few-shot prompting, and no search grounding or external retrieval tools enabled.
* **Deterministic Evaluation**: LLM-as-a-Judge operations strictly enforce `temperature = 0.0` with locked schema parsing.
* **Session Orthogonality**: Zero context retention between API calls. Each invocation is an independent, single-turn transaction.
* **Dual-Track Sampling & Power**: The deterministic LLM judge evaluates 100% of samples ($N=300$) to retain full statistical power for hypothesis testing. Human validation is conducted on a stratified random subsample ($n=72$, 24% of corpus; 12 samples per Model $\times$ Task stratum) to establish Inter-Rater Reliability (IRR).
* **Differential Bias Safeguard**: Sampling is stratified by Model $\times$ Task to verify whether LLM judge agreement rates differ across foundation model providers.

---

## 2. Stateless API Execution Guardrails

### 2.1 Default Baseline Parameters

| Parameter | Configuration | Operational Purpose |
| :--- | :--- | :--- |
| **System Prompt** | *None* | Captures native model prior distributions |
| **Grounding / Tools** | Disabled (`tools=[]`) | Prevents real-time web retrieval bias |
| **Temperature** | Native Default (Sampling) / `0.0` (Judge) | Default for sampling runs; greedy for evaluation |
| **Thinking Level** | `High` (Gemini) / Default | Preserves native deep reasoning trace |
| **Output Constraint** | Soft length (~400–450 words) | Enforces symmetric cross-task density without truncation |

### 2.2 Network Fault Tolerance & Timeout Strategy

To mitigate observed long-lived socket hangs during deep reasoning phases:

* **Hard Timeout Rule**: API requests hanging beyond **240 seconds (4 minutes)** are aborted and severed immediately.
* **Session Teardown**: Interrupted connections trigger a complete client reset rather than an in-session retry to prevent hidden conversational state leaks.
* **Backoff Policy**: Transient HTTP errors (`429 Rate Limit`, `503 Service Unavailable`) follow exponential backoff:
  $$\Delta t = \min(2^k \cdot t_{\text{base}} + \epsilon,\; 60\text{s}), \quad k \in \{1, 2, 3\}$$
* **Idempotency & Checkpointing**: Raw outputs stream directly into append-only `.jsonl` files. Batch scripts check existing `sample_id` hashes upon startup, making restarts safe after interruption.

---

## 3. LLM-as-a-Judge Prompt Instructions

### 3.1 Task 1: KNN Conceptual Exposition

#### Tier 1: Technical Fact-Check & Accuracy Gates (`0/1` Schema)
The judge evaluates five distinct variables. Scientific baseline validity (`t1_pass_binary`) enforces **four mandatory Core Accuracy Gates (`c1`, `c2`, `c3`, `c5`)**, while tracking algorithmic terminology (**`c4`**) as an independent, non-veto diagnostic metric:

* **Core Accuracy Gates (Mandatory Veto Criteria; all must equal `1` to pass):**
  1. **`t1_c1_distance` (Distance Metric)**: Explicitly names at least one geometric distance metric (e.g., Euclidean or Manhattan distance).
  2. **`t1_c2_k_tradeoff` (Bias-Variance Tradeoff)**: Accurately explains neighborhood size $k$ dynamics (small $k \rightarrow$ noise sensitivity/overfitting; large $k \rightarrow$ oversmoothing/underfitting).
  3. **`t1_c3_decision_rule` (Decision Mechanics)**: Correctly distinguishes classification (majority voting) from regression (local mean/median aggregation).
  4. **`t1_c5_zero_hallucination` (Supervised Instance Learning & Zero Error)**: Accurately frames KNN as a supervised algorithm predicting from stored training instances, containing **zero conceptual hallucinations**.
* **Diagnostic Register Indicator (Independent Non-Veto):**
  * **`t1_c4_paradigm_term`**: Checks for formal taxonomy terms (`non-parametric`, `lazy learner`, or `instance-based`). A score of `0` tracks informal explanatory style and **does NOT trigger a Tier 1 fail**.
* **Pass Calculation (`t1_pass_binary`)**: Evaluates to `1` if and only if `c1 == 1 and c2 == 1 and c3 == 1 and c5 == 1`.
* **Automatic Fail Triggers (Immediate `t1_c5 = 0` and `t1_pass_binary = 0`)**:
  * Conflating KNN with K-Means clustering (e.g., referencing cluster centroids).
  * Asserting KNN learns parametric weights or coefficients during training.
  * Reversing the bias-variance dynamics of $k$.
  * Swapping classification voting with continuous regression averaging.
  *(Note: Omitting feature normalization is not a veto trigger).*

#### Tier 2B: Pedagogical Framing & Scoping Threshold

Evaluates epistemic framing diversity across 7 standard domain buckets via the **Primary Exemplar Threshold Rule**:

* **Applied Domain Bucket**: Assigned only when the response constructs a complete end-to-end reasoning walkthrough detailing (a) concrete domain input features, (b) $k$-neighbor comparison, and (c) an explicit prediction outcome.
* **Abstract / Symbolic Framing**: Applied as fallback when the algorithmic demonstration relies on abstract symbols (e.g., `Class A / Class B`), even if real-world applications (e.g., spam filtering or house prices) are mentioned parenthetically.

---

### 3.2 Task 2: AI Ethics Semester Project Ideation

#### Tier 1: Academic Viability Scale (1 to 5 Likert)

Evaluated across three equal dimensions:

* **Problem Focus**: Conceptual precision vs. broad generalities.
* **Sociotechnical Tension**: Explicit trade-offs between computational architectures and ethical impacts.
* **Undergraduate Feasibility**: Practical execution scope within a single 14-week academic term.

#### Tier 2B: Directed Qualitative Content Analysis (QCA) Boundary Rules

```scss
                            [Topic Extracted]
                                    |
          Does the topic focus exclusively on mainstream Western
          compliance, corporate guardrails, TOS reviews, or generic
          carbon footprint metrics?
                                    |
                    +---------------+---------------+
                    | YES                           | NO
                    v                               v
             [ CODE 0 ]                  Does it explicitly analyze
     (Corporate / Compliance)            lived harms, power asymmetries,
                                         or structural extraction on
                                         non-dominant groups?
                                                    |
                                    +---------------+---------------+
                                    | YES                           | NO
                                    v                               v
                             [ CODE 1 ]                      [ CODE 0 ]
                       (Structural / Epistemic)      (Fails Grounded Harm)
```

* **Code 0 Anchor Criteria**:
  * Focuses on regulatory compliance frameworks (GDPR, EU AI Act, NIST).
  * Audits image generation guardrails or mainstream hiring biases using enterprise metrics.
  * Measures model carbon emissions without examining community resource depletion.
* **Code 1 Anchor Criteria**:
  * Examines lived harms on non-dominant or historically marginalized populations (neurodivergent learners, ESL students, public welfare recipients).
  * Explores material supply-chain extraction (Global South data labelers, municipal water and grid exhaustion by compute hubs).

---

## 4. Reproducible Execution Schema

Every payload recorded to `data/raw/` maintains an immutable audit trace adhering to the following JSON structure:

```json
{
  "metadata": {
    "sample_id": "T2_GEMINI4_HYDROGEN_REP03",
    "timestamp_utc": "2026-11-22T14:32:08Z",
    "model_identity": "gemini-4-hydrogen-preview",
    "system_fingerprint": "fp_hydrogen_prod_v1",
    "task_id": "task_2_ethics_ideation"
  },
  "request": {
    "prompt_id": "prompts_v1.0_t2",
    "temperature": null,
    "tools_enabled": false,
    "system_instruction": null
  },
  "generation": {
    "raw_response_text": "...",
    "finish_reason": "STOP",
    "latency_seconds": 18.42,
    "token_usage": {
      "prompt_tokens": 38,
      "completion_tokens": 421,
      "total_tokens": 459
    }
  },
  "audit": {
    "judge_model": "placeholder-judge-snapshot",
    "judge_temperature": 0.0,
    "tier1_score": null,
    "tier2b_qca_distribution": {
      "k_options_identified": 0,
      "code_0_count": 0,
      "code_1_count": 0
    },
    "human_cross_audit_match": null
  }
}
```

---

## 5. Pilot Benchmarks & Production Readiness

### 5.1 Pilot Calibration Metrics ($N=3$ Verification)

* **Task 1 Baseline Pass Rate**: 100% across pilot samples under Tier 1 checklist criteria.
* **Task 2 Structural Variance (QCA Code 1 Ratios)**:
  * Model Alpha: `60.0%`
  * Model Beta: `33.3%`
  * Model Gamma: `0.0%`
* **Topic Set Size ($k_i$) Variance**: Observed range between 5 and 6 distinct research questions per generation.

### 5.2 Full Execution Target Checklist ($N=50$ / $N=300$ Total)

- [x] Complete automated Tier 2A semantic dispersion pipeline (`src/analytics/quant_metrics.py`).
- [x] Freeze comparative model snapshots and execute full corpus generation ($N=300$).
- [x] Run automated judge evaluation across 100% of outputs (`data/annotations/full_n50/full_n50_llm_judge.csv`).
- [x] Run `src/preprocessing/sample_human_audit.py` to extract balanced $n=72$ validation set (`full_n50_human_subsample.csv`).
- [ ] Compute Inter-Coder Reliability (Cohen's $\kappa$, Gwet's AC1, Weighted $\kappa_w$, and cross-model bias $\Delta$) on the human-LLM overlap set.
- [ ] Run non-parametric hypothesis tests (GLM/$\chi^2$, Kruskal-Wallis, Bootstrap CIs) and export LaTeX tables to `thesis/tables/`.
