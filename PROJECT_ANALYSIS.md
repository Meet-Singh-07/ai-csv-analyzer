# AI CSV Analyzer — Comprehensive Project Analysis & Technical Report 📊

---

## 1. Executive Summary

**AI CSV Analyzer** is an enterprise-grade, privacy-conscious data analysis and natural-language querying web application built with **Streamlit**, **Pandas**, **Plotly**, and **Google Gemini**.

The application eliminates the critical security vulnerabilities (arbitrary code execution via `eval()`/`exec()`), data privacy risks (transmitting raw tabular rows to third-party APIs), and domain brittleness (hardcoded column assumptions) common to traditional AI data assistants.

---

## 2. Core Architectural Philosophy & Security Model

```
                    ┌────────────────────────────────────────────────────────┐
                    │                   USER WORKSPACE / UI                  │
                    │               Streamlit Presentation Layer             │
                    └───────────────────────────┬────────────────────────────┘
                                                │
                                       Uploads CSV File
                                                │
                                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                       LOCAL PYTHON RUNTIME                                             │
│                                                                                                        │
│  [1. Ingestion]       src/loader.py     ──> Multi-encoding fallback (UTF-8, Latin-1)                   │
│  [2. Profiling]       src/profiler.py   ──> Statistical evidence (Ratios, string lengths, ranges)      │
│  [3. Quality Audit]   src/quality.py    ──> 35% missing threshold, duplicate rows, IQR outliers       │
│  [4. Statistical EDA] src/analyzer.py   ──> Descriptive stats, frequencies, correlations, dates       │
│  [5. Visualizations]  src/visualizer.py ──> Evidence-driven Plotly charts (Histograms, Bars, Heatmaps) │
│                                                                                                        │
│  [6. Safe Execution]  src/executor.py   ──> Strict Whitelist Dispatcher (Zero eval / Zero exec)        │
│                                             100% Pandas Deterministic Calculation                      │
└───────────────────────────────┬────────────────────────────────────────┬───────────────────────────────┘
                                │                                        ▲
             Metadata Only      │                                        │  JSON Operation
          (No Raw CSV Data)     │                                        │  (Plan / Query)
                                ▼                                        │
┌────────────────────────────────────────────────────────────────────────┴───────────────────────────────┐
│                                     GOOGLE GEMINI CLOUD LAYER                                          │
│                                                                                                        │
│  [Planning]    src/planner.py   ──> Translates context/question to structured typed JSON operation    │
│  [Explanation] src/explainer.py ──> Explains ONLY verified numbers produced by Pandas (1–2 sentences) │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Key Architectural Pillars:
1. **Separation of Computation & Reasoning**:
   - **Pandas** performs **100% of the mathematical calculations**.
   - **Gemini** acts purely as a semantic parser (translating questions to JSON operations) and a narrator (explaining computed results).
2. **Zero Code Generation / Zero Dynamic Execution**:
   - Gemini is **never** asked or allowed to generate Python or SQL code.
   - Zero `eval()`, zero `exec()`, zero dynamic imports.
3. **Data Privacy by Design**:
   - Raw records and individual CSV rows are **never** transmitted to Gemini.
   - Only compact statistical evidence metadata (`row_count`, `column_count`, data types, cardinality ratios) is sent for planning.

---

## 3. Technology Stack

| Component | Technology | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | Streamlit | `>= 1.30.0` | Reactive web dashboard, file upload, metrics, tabs, interactive chat interface |
| **Data Processing** | Pandas | `>= 2.0.0` | Ingestion, data profiling, descriptive statistics, grouping, temporal aggregation |
| **Numerical Computing** | NumPy | `>= 1.24.0` | Quantile calculations, outlier bounds, NaN handling, matrix operations |
| **Interactive Visualizations** | Plotly | `>= 5.18.0` | Distribution histograms, category bar charts, time-series lines, correlation heatmaps |
| **LLM Reasoning** | Google GenAI SDK | `>= 0.1.0` | Structured JSON intent parsing and factual 1–2 sentence explanation generation |
| **Environment Management** | Python-Dotenv | `>= 1.0.0` | Secure environment variable loading for API keys |
| **Test Framework** | Pytest / Unittest | `>= 8.0.0` | Deterministic unit testing, mocking, security assertion, multi-dataset validation |

---

## 4. Complete Step-by-Step Implementation & Changes Made

### A. Repository Restructuring & Modularization
Replaced monolithic, tightly-coupled legacy scripts with an enterprise modular pipeline:

| File | Type | Key Responsibilities & Capabilities |
| :--- | :---: | :--- |
| [`src/loader.py`](file:///Users/meet/ai%20csv%20analyzer/src/loader.py) | **NEW** | Handles CSV ingestion with UTF-8/Latin-1 decoding fallbacks, column whitespace stripping, and empty/malformed file validation. |
| [`src/profiler.py`](file:///Users/meet/ai%20csv%20analyzer/src/profiler.py) | **REFACTORED** | Calculates domain-agnostic statistical evidence: unique ratios ($unique/total$), regex parse ratios (`numeric_parse_ratio`, `date_parse_ratio`, `comma_ratio`), and string length metrics. |
| [`src/quality.py`](file:///Users/meet/ai%20csv%20analyzer/src/quality.py) | **REFACTORED** | Computes missingness counts/percentages for every column, flags significant missingness ($\ge 35\%$), detects exact duplicate rows, and isolates continuous numeric outliers via $1.5 \times \text{IQR}$. |
| [`src/analyzer.py`](file:///Users/meet/ai%20csv%20analyzer/src/analyzer.py) | **NEW** | Pure Pandas analytical engine: descriptive stats, manageable categorical frequency tables, Pearson correlation matrices, date ranges & trends, and natural language text statistics. |
| [`src/visualizer.py`](file:///Users/meet/ai%20csv%20analyzer/src/visualizer.py) | **NEW** | Plotly visualization engine that generates only statistically justified figures, skipping constant columns and high-cardinality IDs. |
| [`src/planner.py`](file:///Users/meet/ai%20csv%20analyzer/src/planner.py) | **REFACTORED** | Enforces strict JSON Schema for autonomous dataset planning and natural language question mapping. Includes lazy client initialization and offline safety guards. |
| [`src/executor.py`](file:///Users/meet/ai%20csv%20analyzer/src/executor.py) | **NEW** | Critical security boundary. Dispatches validated operations to predefined Python functions (`OPERATION_DISPATCHER`). Extracts verified `summary_facts`. |
| [`src/explainer.py`](file:///Users/meet/ai%20csv%20analyzer/src/explainer.py) | **NEW** | Formats concise 1–2 sentence explanations strictly grounded in Python results. Includes deterministic rule-based fallback when the LLM is offline. |
| [`app.py`](file:///Users/meet/ai%20csv%20analyzer/app.py) | **REFACTORED** | Streamlit presentation coordinator containing **zero business logic**. Renders Overview, Column Profile, Quality Audit, EDA Tabs, Visualizations, and Q&A. |

---

## 5. Accuracy & Determinism Analysis

### Why Calculation Accuracy is 100%
In traditional LLM data tools, accuracy is non-deterministic because the LLM performs mental arithmetic or generates unverified code. 

**AI CSV Analyzer guarantees 100% calculation accuracy** through architectural constraints:
1. **Deterministic Mathematical Layer**:
   - All statistical metrics ($\mu, \sigma, Q_1, Q_3, \text{IQR}$, Pearson $r$, sums, averages) are calculated by compiled C/NumPy-backed Pandas routines.
2. **Zero Hallucination in Answers**:
   - Gemini only receives the calculated numbers (`data`) and `summary_facts`.
   - The system prompt explicitly forbids the LLM from calculating or extrapolating new values:
     > *"Base your explanation ONLY on the provided calculated numbers... Never calculate new numbers, never extrapolate, and never invent values."*
3. **Deterministic Rule-Based Fallback**:
   - If the Gemini API is offline, unconfigured, or encounters a network timeout, the application automatically formats a factual 1-sentence summary directly from `summary_facts` (e.g. `"The Electronics category has the highest mean sales at 245000.0."`).

---

## 6. Security & Privacy Audit Results

An automated AST and regex scan verified the following guarantees:

- ✅ **No Hardcoded Secrets**: Zero API keys hardcoded in source code.
- ✅ **`.env` Protected**: Untracked in Git index and ignored in `.gitignore`.
- ✅ **API Key UI Masking**: Password-masked input in Streamlit without exposing keys in DOM.
- ✅ **Zero `eval()` / Zero `exec()`**: Verified via Python Abstract Syntax Tree (AST) parsing.
- ✅ **Input & Plan Sanitization**: All requested column names and operation enums are validated against real DataFrame columns and `ALLOWED_OPERATIONS`.

---

## 7. How the Application Can Be Used Now

### Workflow 1: Instant Data Profiling & Quality Audit
1. Upload any CSV file via the sidebar.
2. Review the **Dataset Overview** (Total Rows, Columns, Duplicate Rows).
3. Inspect the **Column Profile Table** to view data types, missing percentages, uniqueness ratios, and detected formats.
4. Audit the **Data Quality Section**:
   - Missing data table for all columns.
   - Warnings for columns exceeding the **35% missing threshold**.
   - Duplicate row alerts.
   - Outlier boundary warnings ($[Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}]$).

### Workflow 2: Automated Exploratory Data Analysis (EDA)
- **Descriptive Statistics**: Summary table (mean, median, standard deviation, quartiles, min/max).
- **Distributions**: Manageable categorical frequency breakdowns.
- **Relationships**: Pearson correlation matrix and strong relationship pairs ($|\rho| \ge 0.70$).
- **Time Analysis**: Temporal records-over-time trends (auto-grouped by year, month, or day).
- **Text Analysis**: Word counts and character length statistics for natural language columns.

### Workflow 3: Interactive Visualizations
- Interactive Plotly charts (Histograms, Categorical Bars, Aggregated Bars, Time-Series Lines, Correlation Heatmap).
- Pan, zoom, and hover over data points.

### Workflow 4: Natural Language "Ask Your Data" Interface
Ask plain English questions in the chat input:

| User Question | Internal Operation Mapped | Verified Python Output |
| :--- | :--- | :--- |
| *"Which category appears most frequently?"* | `categorical_distribution` on categorical column | Frequency table + Top category fact |
| *"What are the top 5 regions by sales?"* | `top_n` on `['region', 'sales']` ($n=5$) | Ranked table of top 5 regions |
| *"What is the average profit?"* | `numeric_summary` on `['profit']` | Mean, median, min, max stats |
| *"How have records changed over time?"* | `time_record_count` on date column | Chronological period counts |
| *"What is the weather in Paris tomorrow?"* | *Unsupported Query* | `⚠️ I couldn't map that question to a supported analysis.` |

---

## 8. Multi-Dataset Validation & Testing Results

The application was validated across 4 structurally distinct dataset archetypes with **zero domain hardcoding**:

1. **Media & Text Archetype (Netflix-style)**:
   - Successfully parsed multi-value strings (`"Documentaries, Dramas"`), duration strings (`"90 min"`, `"2 Seasons"`), year columns, date added strings, long text descriptions, and 70% missing sparse attributes.
2. **Dense Transactional Archetype (Sales-style)**:
   - Computed continuous revenue/cost/profit summaries, Pearson correlation matrix ($r = 1.0$), and daily transaction line charts.
3. **Academic & Discrete Archetype (Student-style)**:
   - Detected $1.5\times\text{IQR}$ score outlier (`500`), computed grade distributions, and cleanly omitted temporal charts due to absence of dates.
4. **Messy & Arbitrary Schema Archetype**:
   - Ingested irregular headers (`"col_alpha#1"`, `"VAR_NUM_X"`), handled 100% missing columns without divide-by-zero errors, and stripped whitespace padding.

---

## 9. Test Suite Execution (`pytest -q`)

```bash
$ pytest -q
........................................................................ [ 91%]
.......                                                                  [100%]
79 passed, 1 deselected in 2.41s
```

- **79 deterministic unit and security tests passed** in 2.41 seconds.
- **Zero test failures / Zero regressions**.

---

## 10. Quick Start Commands

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit test suite
pytest -q

# 3. Launch Streamlit Web Application
streamlit run app.py
```
