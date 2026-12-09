# __A Task-Anchored Audit of Epistemic Enclosure in Higher Education LLMs__

> __Master's Thesis Project__  
> __Author:__ Mengxi (Elean) Zhong  
> __Institution:__ Boston University, Faculty of Computing & Data Sciences  
> __Advisory Board Target Defense:__ December 18, 2026

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Stage-Full%20Corpus%20N=50%20Freeze-brightgreen.svg)]()
[![Overleaf Sync](https://img.shields.io/badge/Overleaf-Git%20Subtree-orange.svg)]()
[![Project Board](https://img.shields.io/badge/Project%20Board-Live%20Sprint%20Roadmap-blue?logo=github)](https://github.com/users/mxzhelean/projects/4)


This repository hosts the computational audit pipeline, empirical corpora, evaluation benchmarks, and publication manuscript for auditing epistemic enclosure in foundation models deployed within higher education settings.

The project adopts a modular, reproducible research architecture. The design decouples empirical pipeline execution (`src/`, `data/`) from academic document synchronization (`thesis/`), ensuring reproducible data operations alongside Overleaf-integrated LaTeX compilation.

<p align="center">
  <a href="#research-roadmap--milestones-nov--dec-2026"><b>🗓️ Roadmap</b></a> •
  <a href="#interactive-project-management--sprint-views"><b>📋 Project Views</b></a> •
  <a href="#high-level-repository-architecture"><b>🏛️ Architecture</b></a>  <br>
  <a href="#cross-audit-pipeline-architecture"><b>🔬 Audit Pipeline</b></a> •
  <a href="#-end-to-end-data-lifecycle--provenance"><b>🔄 Data Lifecycle</b></a> •
  <a href="#git--overleaf-sync-workflow"><b> Overleaf Sync</b></a> •
  <a href="#quickstart--reproducibility-runbook"><b>⚡ Quickstart</b></a> 
</p>


---

## Research Roadmap & Milestones (Nov – Dec 2026)

### Sprint Planner 🗓️

```mermaid
gantt
    title Thesis Sprint Timeline
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d
    tickInterval 3day

    section Phase 1: Quantitative Core
    Pipeline Setup & Pilot Samples       :done,    2026-11-20, 2026-11-22
    Revised Draft (15 Samples)        :done,  2026-11-23, 2026-11-25
    Full Corpus Execution & Brief Report :done,         2026-11-26, 2026-11-29

    section Phase 2: Synthesis & Defense
    Results Chapter Assembly             :done,         2026-11-30, 2026-12-01
    Full Draft (Discussion & Submission) :done,    2026-12-02, 2026-12-04
    Presentation Outline & Slides        :active,         2026-12-05, 2026-12-10
    Final Thesis Assembly                :         2026-12-11, 2026-12-16
    Defense Presentation                 :milestone, 2026-12-18, 0d
    BU Digital Library ETD Submission    :milestone, 2027-01-10, 0d
```

<!-- ```mermaid
timeline
    title Thesis Sprint Roadmap (2026)
    section November
        22 : Pipeline setup report & code push
        25 : Revised draft (15-20 data examples)
        29 : Full corpus execution & results brief
    section December
        01 : Results chapter draft
        04 : Full draft submission to advisory board
        06 : Presentation outline & code freeze
        10 : Presentation slides draft
        13 : Final thesis assembly
        16 : Final slides sent out for review
        18 : Proposed thesis defense
``` -->

### Deliverables Matrix

| Target Date | Milestone / Objective | Status | Key Deliverables / Artifacts |
| :--- | :--- | :---: | :--- |
| __Nov 22__ | Pipeline setup report & pilot evaluation | ✅ Completed | `scripts/pipeline/`, pilot metric report (Issue #1) |
| __Nov 25__ | Data architecture & annotation schema v1 | ✅ Completed | Schema template, pilot $N=15$ dataset (Issue #2) |
| __Nov 30__ | Codebook v2 decoupled scoring upgrade | ✅ Completed | `docs/CODEBOOK.md` v2.0, data dictionary (Issue #3) |
| __Dec 01__ | LLM judge deployment & stratified human subsampling | ✅ Completed | `src/cross_audit/llm_judge.py`, `sample_human_audit.py` (Issue #4, #5) |
| __Dec 04__ | Statistical hypothesis tests & quality-diversity synthesis | ✅ Completed | Cohen's $\kappa$, Gwet's AC1, GLM/$\chi^2$, `fig4_2d_quality_diversity_planes.png` (Issue #6, #7) |
| __Dec 10__ | Manuscript update to Advisory Board | 🔍 Under Review | Full compiled PDF manuscript draft (Issue #9) |
| __Dec 13__ | Modular LaTeX thesis codebase sync | 🔄 In Progress | Modular chapters synchronized via Overleaf (Issue #8) |
| __Dec 16__ | Defense slide deck v1 & dry runs | ⏳ Scheduled | Presentation deck (`slides/defense_deck.pdf`, Issue #10) |
| __Dec 18__ | __Master's Thesis Oral Defense__ | 🎯 Milestone | Oral examination & committee deliberation (Issue #11) |
| __Dec 28__ | Post-defense revisions & advisor sign-off | ⏳ Scheduled | Final LaTeX revisions addressing committee edits (Issue #12) |
| __Jan 02__ | Open-science replication kit archival | ⏳ Scheduled | GitHub Release v1.0.0 & Zenodo DOI packaging (Issue #13) |
| __Jan 10__ | __BU Library Digital ETD Submission__ | 🎯 Hard Deadline | Institutional ETD repository clearance (Issue #14) |

### Interactive Project Management & Sprint Views

The research execution lifecycle is actively managed via the public **[Thesis Sprint GitHub Project Board](https://github.com/users/mxzhelean/projects/4)** across three specialized operational views:

* 🗓️ **Roadmap View**: Chronological Gantt timeline tracking Phase I–IV milestone spans, anchored by vertical deadlines for the *Pilot Freeze*, *Full Corpus Freeze*, *Oral Defense (12/18)*, and *BU Library ETD Filing (01/05)*.
* 📊 **Deliverable Matrix (Table View)**: Granular, single-source inventory mapping every task to its corresponding `Phase`, `Track` (Pipeline / Data / Manuscript / Milestone), and verified code/data artifact path.
* 🗂️ **Executive Kanban Board**: Four-column workflow tracking task progression from `Backlog / Scheduled` $\rightarrow$ `In Progress` $\rightarrow$ `Advisory / Committee Review` (for formal committee clearance) $\rightarrow$ `Done / Frozen`.

---

## Cross-Audit Pipeline Architecture

The study implements a dual-task audit comparing epistemic uniformity in foundational conceptual tasks (Task 1: KNN explanation) against sociotechnical divergent framing (Task 2: AI ethics project ideation).

To ensure measurement reliability without manual subjective bias, data collection runs through a deterministic __LLM-as-a-Judge automated cross-audit loop__ paired with blinded human qualitative validation.

### ⚡Operational Highlights

- __Stateless API Isolation:__ Each call runs as an independent session with tool grounding and synthetic personas disabled, capturing native probabilistic generation.

- __Deterministic Judge Protocol:__ The automated evaluator executes zero-temperature assessments against structured rubric schemas, decoupling core scientific accuracy gates (`c1`, `c2`, `c3`, `c5`) from non-veto stylistic terminology (`c4`) to eliminate drift across batch runs.

- __Dual-Track Verification:__ The deterministic LLM judge evaluates 100% of generated responses ($N=300$) to maximize statistical power. A *balanced, stratified random subsample* ($n=72$, 24% across 6 Model $\times$ Task strata) is blinded and annotated by human experts to benchmark Inter-Rater Reliability (Cohen's $\kappa$, Gwet's AC1) and audit systematic evaluation bias before downstream synthesis.

- __Tidy Provenance & Cryptographic Blinding__: Data flows through a namespaced master wide schema (`t1_*` vs. `t2_*`) with random SHA-based key mapping, preventing evaluation leakage and ensuring end-to-end data provenance from raw JSONL payloads to publication tables.

### Empirical Audit Workflow & Cross-Validation Protocol

```mermaid
flowchart LR
    %% %% 样式类定义
    %% classDef col1 fill:#f8fafc,stroke:#64748b,stroke-width:1.5px,color:#0f172a;
    %% classDef col2 fill:#eff6ff,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    %% classDef col3 fill:#ecfdf5,stroke:#059669,stroke-width:1.5px,color:#064e3b;
    %% classDef judge fill:#fdf4ff,stroke:#c026d3,stroke-width:2px,color:#701a75;
    %% classDef human fill:#fffbeb,stroke:#d97706,stroke-width:1.5px,color:#78350f;
    %% classDef store fill:#ffffff,stroke:#94a3b8,stroke-dasharray: 3 3,color:#334155;
%% 
    %% %% Pillar 1: Ingestion
    %% subgraph P1 ["PILLAR 1: STATELESS SAMPLING"]
        %% direction TB
        %% A([Locked Baseline Prompts]):::col1
        %% --> B[Stateless API Callers<br/>Gemini / GPT / Claude]:::col1
        %% --> C[(Append-Only Raw JSONL)]:::store
        %% --> D[Text Stripping & Metadata]:::col1
    %% end
%% 
    %% %% Pillar 2: Core Audit Loop (Highlight)
    %% subgraph P2 ["PILLAR 2: DUAL-TRACK CROSS-AUDIT"]
        %% direction TB
        %% E1[Tier 1 Checklist & Tier 2B QCA]:::col2 --> J[["Deterministic LLM Judge<br/>(temp = 0.0)"]]:::judge
        %% E2[Blinded Annotation Master Sheet]:::col2 --> H[Blinded Human Primary Coder]:::human
        %% J & H --> ICR([Inter-Coder Reliability Engine<br/>Cohen's Kappa & Agreement]):::col2
    %% end
%% 
    %% %% Pillar 3: Empirical Analytics
    %% subgraph P3 ["PILLAR 3: EMPIRICAL SYNTHESIS"]
        %% direction TB
        %% G1[In-Memory Embeddings<br/>Pairwise Cosine Dispersion]:::col3
        %% --> STAT[Non-parametric Hypothesis Tests<br/>Chi-Square & Kruskal-Wallis]:::col3
        %% --> OUT[(Publication Tables & LaTeX Artifacts)]:::col3
    %% end
%% 
    %% %% 阶段间仅保留两条简洁主干线（杜绝多线交织导致下坠）
    %% D --> E1 & E2
    %% ICR --> STAT
    %% D -.->|In-Memory Cache| G1
%% 
    %% style P1 fill:#f8fafc,stroke:#94a3b8,stroke-width:1.5px;
    %% style P2 fill:#f0f9ff,stroke:#0284c7,stroke-width:2px;
    %% style P3 fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px;
```

```mermaid
flowchart TB
    %% Styling Class Definitions
    classDef base fill:#f8fafc,stroke:#64748b,stroke-width:1.5px,color:#0f172a;
    classDef judge fill:#fdf4ff,stroke:#c026d3,stroke-width:2px,color:#701a75;
    classDef human fill:#fffbeb,stroke:#d97706,stroke-width:1.5px,color:#78350f;
    classDef out fill:#ecfdf5,stroke:#059669,stroke-width:2px,color:#064e3b;
    classDef store fill:#ffffff,stroke:#94a3b8,stroke-dasharray: 3 3,color:#334155;

    %% ================= ROW 1: INGESTION & PIPELINE ROUTING =================
    subgraph R1 ["PHASE I: DATA INGESTION & PIPELINE ROUTING"]
        direction LR
        subgraph S1 ["1. Stateless Sampling"]
            direction TB
            P([Baseline Prompts]):::base --> API[API Invocation<br/>Gemini / GPT / Claude]:::base --> RAW[(Raw JSONL Payloads)]:::store
        end
        subgraph S2 ["2. Processing & Routing"]
            direction TB
            CLEAN[Text Normalization]:::base --> BLIND[(Blinded Master Sheet)]:::store
            CLEAN --> VEC[In-Memory Dense Vectors]:::base
        end
        RAW --> CLEAN
    end

    %% ================= ROW 2: EVALUATION & EMPIRICAL OUTPUTS =================
    subgraph R2 ["PHASE II: DUAL-TRACK EVALUATION & EMPIRICAL OUTPUTS"]
        direction LR
        subgraph S3 ["3. Dual-Track Audit Loop"]
            direction TB
            JDG[["Deterministic<br/>LLM-as-a-Judge<br/>(100% Coverage, N=300)"]]:::judge
            HUM["Blinded Human Validation<br/>(Stratified Subsample, n=72)"]:::human
            JDG & HUM --> ICR([ICR & Bias Diagnostics<br/>Cohen's Kappa & Gwet's AC1]):::base
        end
        subgraph S4 ["4. Empirical Synthesis"]
            direction TB
            subgraph S4_flow [" "]
                direction LR
                HYP[Non-parametric Hypothesis Tests<br/>Chi-Square & Kruskal-Wallis]:::out
                DISP[Pairwise Cosine Dispersion<br/>& Centroid Variance]:::out
            end
            HYP & DISP --> PUB[(Publication Tables & LaTeX Artifacts)]:::out
        end
    end

    %% ================= INTER-PHASE DATA BUS (ZERO CROSSING) =================
    %% Left Bus: Blinded data flows into Dual-Track Audit
    BLIND ==>|Desensitized Evaluation Batch| JDG & HUM
    
    %% Middle-Horizontal Link: ICR results feed directly into Hypothesis Tests
    ICR -->|Adjudicated Metric Labels| HYP

    %% Right-Vertical Drop: In-memory vectors drop straight into Dispersion
    VEC -.->|Dynamic Extraction| DISP

    %% Bounding Box Styles
    style R1 fill:#f8fafc,stroke:#64748b,stroke-dasharray: 4 4;
    style R2 fill:#f8fafc,stroke:#0284c7,stroke-dasharray: 4 4;
    style S4_flow fill:transparent,stroke:none;
```

### 🔄 End-to-End Data Lifecycle & Provenance

To guarantee verifiable research auditability and prevent data leakage, each pipeline stage maps strictly to append-only, batch-partitioned data assets (`raw/` $\rightarrow$ `annotations/` $\rightarrow$ `processed/`):

```text
┌─────────────────────────────────┐       ┌─────────────────────────────────────────────────────────────┐
│ Computational Pipeline Stage    │       │ Generated Data Assets & Artifacts (per {batch} partition)   │
├─────────────────────────────────┼───────┼─────────────────────────────────────────────────────────────┤
│ 1. Stateless API Execution      │  ───► │ data/raw/{batch}/*.jsonl (Stateless payloads & token metrics)│
│ 2. Blind Desensitization Engine │  ───► │ data/annotations/{batch}/{batch}_blind.csv (Desensitized)   │
│                                 │       │ └── data/annotations/{batch}/{batch}_master.csv [GITIGNORED]│
│ 3. Dual-Track Blind Evaluation  │  ───► │ data/annotations/{batch}/{batch}_llm_judge.csv (Full N=300) │
│    (sample_human_audit.py)      │       │ └── data/annotations/{batch}/{batch}_human_subsample.csv    │
│                                 │       │     (Stratified n=72 balanced subsample, 12 per cell)       │
│ 4. Lexical & In-Memory Vectors  │  ───► │ In-memory sentence embeddings (No raw vector blobs on disk) │
│    (quant_metrics.py)           │       │ ├── data/processed/{batch}/{batch}_sample_metrics.csv       │
│                                 │       │ ├── data/processed/{batch}/{batch}_group_summary.csv        │
│                                 │       │ └── data/processed/{batch}/{batch}_pairwise_cosine.csv      │
│ 5. Unblinded Analytics & ICR    │  ───► │ data/processed/{batch}/{batch}_llm_judge_unblinded.csv      │
│    (analyze_llm_judge.py)       │       │ ├── {batch}_judge_t1_summary.csv & domain crosstab          │
│                                 │       │ ├── {batch}_judge_t2_summary.csv & unit breakdowns          │
│                                 │       │ └── {batch}_llm_judge_overview.png (Multi-panel audit plots)│
└─────────────────────────────────┘       └─────────────────────────────────────────────────────────────┘
```

> For detailed judge prompt templates, API timeout rules, and audit trail schemas, see the [Pipeline Operations Protocol](doc/pipeline_ops.md).  
> Data Provenance & Dictionary: For exact column schemas, task_id tidy namespace conventions (t1_* vs. t2_*), and unblinding protocols, see [Data Covenance Protocol](data/README.md).
---

## High-Level Repository Architecture

To maintain a clean working footprint, detailed file trees, schemas, and chapter mappings are offloaded to dedicated documentation.

- Complete File Structure & Module Responsibilities: See [Project Architect](doc/architecture.md) for the exhaustive project tree and directory manifest.
- Judge Specs & Fault Handling Runbook: See [Pipeline Operations Protocol](doc/pipeline_ops.md) for judge prompts, session resets, and retry policies. 
- Rubric & Coding Decision Trees: See [Pedagogical Audit Codebook & Scoring Protocol](doc/codebook_v2.md) for Tier 1 checklists and Tier 2B QCA boundary definitions.

```text
MSDS-Thesis-Project/
├── configs/          # Locked zero-shot prompts and model endpoint decoding parameters
├── docs/             # Protocols, detailed file manifests, and coding handbooks
├── data/             # Stateless JSONL corpora, blinded annotations, and dense embeddings
├── src/              # Python pipeline: API execution, embedding generators, LLM judge, analytics
├── notebooks/        # Exploratory workflows, dispersion plots, and ICR audit notebooks
└── thesis/           # Modular Overleaf-synchronized LaTeX dissertation source
```

---

## Quickstart & Reproducibility Runbook

### 1. Environment Setup

Clone the repository and set up the Python environment for running experiment code:

```bash
git clone [https://github.com/YOUR_USERNAME/MSDS-Thesis-Project.git](https://github.com/YOUR_USERNAME/MSDS-Thesis-Project.git)
cd MSDS-Thesis-Project

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Compiling the LaTeX Manuscript

You can edit and compile the thesis either via Overleaf or locally.

- __Option A:__ Overleaf (Recommended for Writing)

Set thesis/main.tex as the Main Document in the Overleaf project settings.

- __Option B:__ Local Compilation

The LaTeX project is decoupled for fast modular compilation. To compile locally from the CLI, navigate to the `thesis/` directory or specify the root file:

```bash
# Navigate to the thesis directory
cd thesis

# Compile using latexmk with Biber backend
latexmk -pdf -bibtex main.tex

# Clean temporary build artifacts
latexmk -c
```

If using VS Code with LaTeX Workshop, open `thesis/main.tex` and trigger `Build LaTeX project`.

> __Tip for Overleaf / Fast Iteration:__ To compile a single chapter in isolation while maintaining cross-references and page numbers, uncomment `\includeonly{chapters/ch03_methodology}` in `thesis/main.tex`.

### 3. Configuration Credentials

Copy the environment template and insert your respective developer keys:

```bash
cp .env.example .env
```

Ensure `.env` contains valid credentials:

```env
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run Pipeline Stages

Execute the collection, evaluation, and statistical pipelines sequentially:

```bash
# Step 1: Collect stateless sample batches (N=15 validation or N=50 full)
python -m src.api_execution.run_batch --config configs/models_baseline.json --batch pilot_n15

# Step 2: Run deterministic LLM-as-a-Judge cross-audit
python -m src.cross_audit.evaluate_judge --input data/raw/pilot_n15/ --rubric configs/rubric_tier1_tier2b.json

# Step 3: Extract dense embeddings and compute Tier 2A dispersion
python -m src.embeddings.generate_vectors --input data/processed/pilot_n15/
python -m src.analytics.compute_dispersion --embeddings data/embeddings/

# Step 4: Run hypothesis tests and generate manuscript artifact tables
python -m src.analytics.run_statistical_tests --output thesis/tables/
```

---

## Git & Overleaf Sync Workflow

The nested `thesis/` folder synchronizes directly with Overleaf via `git subtree`:

> Details see: [Synchronization Doc](doc/git_overleaf_workflow.md)

```text
┌─────────────────────────────────────────────────────────────┐
│                    GitHub Root Repository                   │
│  ├── data/                                                  │
│  ├── src/                                                   │
│  └── thesis/ ─── (Git Subtree) ───► Overleaf Remote (main)  │
└─────────────────────────────────────────────────────────────┘
```

### Pull Updates from Overleaf

```bash
git subtree pull --prefix=thesis overleaf main --squash
```

### Push Updates from Overleaf

```bash
git subtree push --prefix=thesis overleaf main
```

### Push Entire Project to Github

```bash
git add .
git commit -m "feat(pipeline): complete cross-audit run and update chapter 4 tables"
git push origin main
```

---

## Citation & License

This repository is maintained for academic research purposes. All source code in `src/` is open under the MIT License, while thesis text content in `thesis/` remains copyrighted by the author.

If you reference this dataset, codebase, or theoretical framework in your research, please cite:

```bibtex
@mastersthesis{Zhong2026EpistemicEnclosure,
  author  = {Zhong, Mengxi},
  title   = {A Task-Anchored Audit of Epistemic Enclosure in Higher Education {LLMs}},
  school  = {Boston University},
  department = {Faculty of Computing \& Data Science},
  year    = {2026},
  month   = {September}
}
```

---

## GIA Disclosure

Parts of this document were drafted with the help of an AI assistant and then reviewed/edited by the author. The AI was guided by the repository’s source and project context; nonetheless, technical accuracy, compliance, and suitability for your specific environment should be independently verified before use in production.
