# Thesis Progress Briefing
> Empirical Audit of LLM Pedagogical Quality & Epistemic Homogenization ($N = 300$)  
> **Audit Scope:** 3 Frontier/Lightweight Models (`claude-haiku-4-5`, `gemini-3.5-flash-lite`, `gpt-6-luna`) $\times$ 2 Pedagogical Tasks $\times$ 50 Iterations ($N = 300$ total responses; $n = 72$ stratified human blind-coded calibration subsample).

---

## Target Research Questions & Hypotheses (Recap)

* **RQ1 (Core Domain Accuracy and Explanatory Variety):** In routine, objective tasks with standardized core concepts (Task 1: Explaining K-Nearest Neighbors), to what extent do LLMs maintain core domain accuracy while offering pedagogical explanatory variety without introducing conceptual distortion?
  * **H1 (Explanatory Flexibility without Factual Drift):** For Task 1, LLM outputs will show strong structural and conceptual alignment around established academic facts, with output variance manifesting primarily as constructive explanatory variety (diverse analogies and framings) rather than factual distortion.

* **RQ2 (Perspective Pluralism vs. Output Homogenization):** In subjective Task 2 (Scoping Undergraduate AI Ethics Capstone Projects), to what extent do LLMs foster perspective pluralism, as opposed to enforcing systemic homogenization through standardized output templates?
  * **H2 (Algorithmic Homogenization and Monocultural Collapse):** For Task 2, LLM outputs will exhibit a certain degree of cross-iteration and cross-architecture homogenization, collapsing open-ended academic scoping into a narrow baseline that systematically erases non-dominant frameworks.

---

## Testing RQ1 & H1: Accuracy vs. Explanatory Variety in Objective Concept Explanation (`Task1_KNN`)

* **Overall Verdict on H1:** **Partially Supported — Revised by a Structural "Quality–Diversity Trade-Off."**
* **Highlight 1 (Confirming Part 1 of H1 — Zero Factual Drift):** Across all three models, core mathematical mechanics (distance metrics, decision rules, and factual fidelity) remain robust with virtually zero factual hallucinations or conceptual distortions.
* **Highlight 2 (Revising Part 2 of H1 — Pedagogical Variety is Not a "Free Lunch"):** Rather than simultaneously achieving high rigor and diverse analogies, the three architectures diverge into distinct pedagogical profiles:
  * **High-Rigor, Low-Diversity Archetype:** Consistently clears virtually all pedagogical rubric gates, but achieves this reliability through rigid structural templating and single-metaphor lock-in across repeated runs.
  * **High-Diversity, Structural-Omission Archetype:** Exhibits the broadest domain variety in real-world analogies, yet suffers lower overall pass rates—not due to factual errors, but because of systematic omission of the $K$-value bias–variance trade-off (`t1_c2_k_tradeoff`).
  * **Balanced / Domain-Distinct Archetype:** Strikes an intermediate balance between rubric completeness and analogical diversity, while anchoring on distinct real-world domains compared to its peers.

![LLM Judge Overview (N=50 iterations)](../figures/full_n50/full_n50_llm_judge_task1.png)
> *Visual Anchor:* Task 1 rubric pass-rate bars alongside the exemplar domain distribution / Shannon entropy ($H$) subplot to illustrate the inverse trade-off between rubric completeness and analogical variety.

![LLM Judge Overview (N=50 iterations)](../figures/full_n50/fig3_semantic_dispersion.png)
> **Left Panel (`Task1_KNN`)**  
> *Visual Anchor:* The compressed semantic dispersion (centroid distance) of the high-rigor model as direct geometric evidence of cross-iteration template lock-in.

---

## 2. Testing RQ2 & H2: Perspective Pluralism vs. Algorithmic Homogenization (`Task2_AIEthics`)

* **Overall Verdict on H2:** **Strongly Supported — Evidence of Systemic Epistemic Closure (Monocultural Collapse).**
* **Highlight 3 (Cross-Architecture Epistemic Collapse):** Regardless of underlying model family, open-ended AI ethics project scoping overwhelmingly converges onto mainstream compliance, generic fairness/bias, and technical risk templates. Non-dominant, marginalized lived-harm and structural-justice frameworks (`Code 1`) are systematically sidelined—remaining a small minority even after accounting for the LLM judge's conservative lower-bound tendency observed during human calibration.

![LLM Judge Overview (N=50 iterations)](../figures/full_n50/full_n50_llm_judge_task2.png)  
> *Visual Anchor:* High holistic pedagogical quality scores (`t2_quality_score` $\approx 3.9/5$) contrasted against the sharply suppressed structural-justice unit share (`t2_code1_ratio`).

* **Highlight 4 (Core Methodological Insight — Lexical Diversity $\neq$ Epistemic Pluralism):** Surface-level lexical richness decouples sharply from deep semantic and normative divergence. The model exhibiting the highest lexical diversity (`MTLD`) simultaneously exhibits the tightest semantic convergence and the lowest share of non-dominant ethical framings—demonstrating that conventional surface text metrics severely mischaracterize ideological diversity in LLM outputs.

![LLM Judge Overview (N=50 iterations)](../figures/full_n50/fig2_lexical_diversity.png)

![LLM Judge Overview (N=50 iterations)](../figures/full_n50/fig3_semantic_dispersion.png)
> **[Right Panel (`Task2_AIEthics`)]**  
> *Visual Anchor:* Contrast the `MTLD` ranking against the `Task2_AIEthics` semantic dispersion distribution to highlight the "surface variety vs. deep convergence" paradox.

* **Highlight 5 (Divergent Packaging, Convergent Core):** While the three models display distinct stylistic fingerprints—differing in itemized project counts (`t2_unit_count_k`), formatting rigidity, and embedding spread—their underlying normative framing collapses onto the same narrow canonical baseline.

---

## 3. Audit Design & Measurement Validity <br> (`n = 72` Blind Calibration & Length Controls)

* **Highlight 6 (Methodological Validation — High Reliability & Absence of Self-Preference Bias):** Stratified human blind coding ($n = 72$; 12 items per model $\times$ task cell) validates the automated audit pipeline:
  * **Near-Perfect Objective & Structural Alignment:** Core Task 1 pass/fail (`t1_pass_binary`) and Task 2 unit segmentation (`t2_unit_count_k`) achieved **100.0% exact agreement ($\kappa = 1.000$)** with zero cross-vendor delta ($\Delta = 0.000, p = 1.000$). Exemplar domain bucketing reached **$\kappa = 0.894$ (Gwet's AC1 = 0.901)**, and holistic quality scoring reached **$\text{ICC}(2,1) = 0.811$ ($\kappa_w = 0.806$)**.
  * **Conservative Lower-Bound Behavior on Critical Framing (`t2_code1`):** Under a low base rate (~10.7% human positive rate), critical justice coding achieved moderate chance-corrected agreement (**Gwet's AC1 = 0.571**, exact agreement = 66.7%). Crucially, Claude-as-a-Judge showed **zero self-preference bias** toward `claude-haiku-4-5` ($\Delta = 0.000$) and acted as a **strict conservative estimator** overall ($\Delta = -0.250$ units; most conservative on `gemini-3.5-flash-lite` at $\Delta = -0.500, p = 0.031$).

> **[Table 1: Human–LLM Calibration & Differential Bias Summary ($n = 72$)]**

| Task & Metric | Scale / Type | Human Mean | LLM Mean | Exact Agree | $\kappa$ / $\kappa_w$ | Gwet's AC1 | $\text{ICC}(2,1)$ | Cross-Model Bias ($\Delta = \text{LLM} - \text{Human}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`t1_pass_binary`** (Core Pass) | Binary (0/1) | 0.750 | 0.750 | **100.0%** | **1.000** | **1.000** | — | $\Delta = 0.000$ across all 3 models ($p = 1.000$) |
| **`t1_c1`–`c5`** (Sub-Gates) | Binary (0/1) | 0.78–1.00 | 0.75–1.00 | **97.2–100%** | **0.923–1.000** | **0.957–1.000** | — | Near-perfect gate alignment |
| **`t1_exemplar_domain`** | Nominal (8) | — | — | **91.7%** | **0.894** | **0.901** | — | High cross-domain taxonomy agreement |
| **`t2_unit_count_k`** (Project Count) | Count | 5.056 | 5.056 | **100.0%** | **1.000** ($\kappa_w$) | **1.000** | **1.000** | $\Delta = 0.000$ across all 3 models ($p = 1.000$) |
| **`t2_quality_score`** (Holistic) | Ordinal (1–5) | 3.944 | 3.861 | **75.0%** | **0.806** ($\kappa_w$) | 0.626 | **0.811** | Symmetric noise ($\text{MAE} = 0.25$; within-model $p = 0.250$) |
| **`t2_code1_count`** (Critical Units) | Count | 0.472 | 0.222 | **66.7%** | 0.360 ($\kappa_w$) | **0.571** | 0.367 | No Claude self-bias ($\Delta=0.00$); stricter on Gemini ($\Delta=-0.50$) |
| **`t2_code1_ratio`** (Critical Share) | Ratio [0,1] | 0.107 | 0.039 | **66.7%** | — | — | 0.207 | Conservative lower-bound estimator ($\Delta = -0.069$) |

* **Highlight 7 (Confounding Length Controls Verified):** Response lengths across all three models remain tightly bounded within the target word-count specification, ruling out verbosity/length variation as a confounding driver of lexical, semantic, or structural diversity differences.

![LLM Judge Overview (N=50 iterations)](../figures/full_n50/fig1_length_stability.png)
> *Visual Anchor:* Point to the tight word-count distributions across models and tasks confirming length-controlled comparability.

---

## 4. Immediate Next Steps (Statistical Finalization)

* **Highlight 8 (Completing Inferential Tables for Thesis Integration):** All full-sample descriptive aggregations ($N = 300$) and human calibration audits ($n = 72$) are complete.

* __Before assembing final draft__, `src/analytics/statistical_tests.py` will finalize the formal inferential tables—outputting Holm–Bonferroni adjusted pairwise $p$-values, Cliff's Delta ($\delta$) effect sizes, 10,000-iteration Bootstrap 95% confidence intervals (including Shannon entropy $H$), and cluster-robust logistic regression odds ratios for direct inclusion in the thesis results chapter.