# AI CSV Analyzer 📊

A generic, privacy-conscious exploratory data analysis (EDA) and natural-language dataset querying tool powered by safe, deterministic Python execution and Google Gemini reasoning.

---

## 1. What is AI CSV Analyzer?

**AI CSV Analyzer** is an interactive web application built with Streamlit and Pandas that provides automated data profiling, data quality auditing, dynamic visualization, and natural-language Q&A for arbitrary tabular CSV files.

Unlike traditional AI data tools that rely on fragile and dangerous LLM-generated code (`eval()` / `exec()`), AI CSV Analyzer strictly isolates calculation responsibilities: **100% of calculations are executed by predefined, audited Pandas functions**, while Gemini is used exclusively for structured query planning and factual explanations.

---

## 2. Problem It Solves

Standard AI data assistants often suffer from three major issues:
1. **Security Vulnerabilities**: Allowing an LLM to generate and execute arbitrary Python or SQL code poses code injection and data corruption risks.
2. **Data Privacy Leakage**: Sending entire raw CSV files to cloud LLMs exposes sensitive user records, violates compliance, and exhausts token budgets.
3. **Domain Hardcoding & Brittleness**: Many EDA tools make hardcoded assumptions about column names (e.g. `sales`, `title`, `price`), breaking when presented with structurally different datasets.

**AI CSV Analyzer solves this by:**
- Enforcing a strict security boundary with zero dynamic code execution.
- Sending only lightweight statistical metadata (never raw CSV rows) to Gemini.
- Utilizing dynamic statistical evidence heuristics to remain 100% CSV-agnostic.

---

## 3. Version 1 Features

- **Robust CSV Ingestion**: Multi-encoding fallback (UTF-8, Latin-1) and whitespace sanitation.
- **Statistical Evidence Profiling**: Computes cardinality ratios, string length distributions, and regex parse ratios (`numeric_parse_ratio`, `date_parse_ratio`, `comma_ratio`).
- **Data Quality Audit**:
  - Full missingness report across all columns.
  - Significant missing-data problem detection using a **35% threshold**.
  - Exact duplicate row detection and percentage.
  - Statistical numeric outlier detection using the **Interquartile Range ($1.5 \times \text{IQR}$)** rule.
- **Deterministic Automated EDA**:
  - Descriptive statistics (mean, median, standard deviation, quartiles, min/max).
  - Manageable categorical frequency distributions (filters out high-cardinality IDs and free text).
  - Pearson correlation matrix and strong relationship identification ($|\rho| \ge 0.70$).
  - Temporal trend analysis for date/time columns.
  - Natural language character and word count statistics.
- **Evidence-Driven Plotly Visualizations**: Interactive histograms, categorical bar charts, aggregated category-numeric comparisons, time-series lines, and correlation heatmaps.
- **Natural Language "Ask Your Data" Interface**: Query your data in plain English with factual 1–2 sentence explanations directly grounded in calculated Pandas numbers.
- **Graceful Deterministic Fallback**: Automatic offline explanation synthesis if the Gemini API is unconfigured or unreachable.

---

## 4. Architecture

```
CSV File Upload
       ↓
[src/loader.py] ────────── Safe ingestion & encoding normalization
       ↓
[src/profiler.py] ──────── Extracts statistical evidence & cardinality metrics
       ↓
[src/quality.py] ───────── Audits missingness (35% threshold), duplicates, IQR outliers
       ↓
[src/analyzer.py] ──────── Computes descriptive stats, categories, correlations, trends
       ↓
[src/visualizer.py] ────── Generates evidence-based Plotly figures
       ↓
[src/planner.py] ───────── Maps natural language questions to typed JSON operations
       ↓
[src/executor.py] ──────── Dispatches predefined Python/Pandas operations (Zero eval/exec)
       ↓
[src/explainer.py] ─────── Factual 1–2 sentence explanation grounded in calculated results
       ↓
[app.py] ───────────────── Interactive Streamlit user interface
```

---

## 5. Python vs. Gemini Responsibilities

| Layer | Component | Responsibility |
| :--- | :--- | :--- |
| **Calculation & Execution** | **Python / Pandas** | • 100% of all calculations, aggregations, descriptive stats, and outlier bounds.<br>• All Plotly chart generation.<br>• Data filtering, grouping, and type casting. |
| **Reasoning & Planning** | **Google Gemini** | • Translates natural language questions into structured JSON operation requests.<br>• Validates semantic intent against column metadata. |
| **Narrative & Explanation** | **Google Gemini** | • Synthesizes 1–2 sentence plain English summaries based *exclusively* on verified numbers produced by Pandas.<br>• Never calculates or invents new values. |

---

## 6. Privacy Approach

```
+-------------------------------------------------------------+
|                      LOCAL ENVIRONMENT                      |
|                                                             |
|  [Raw CSV File] ──> [Pandas Profiler]                       |
|                             │                               |
|                             ▼                               |
|                  [Statistical Evidence]                     |
|                 (Types, Ratios, Bounds)                     |
+─────────────────────────────┼───────────────────────────────+
                              │ (Only metadata transmitted)
                              ▼
                +───────────────────────────+
                |     Gemini API Cloud      |
                |  (Planning & Explanation) |
                +───────────────────────────+
```

1. **Zero Raw Data Transmission**: Raw records and individual CSV rows are never sent over the network.
2. **Metadata-Only Exchange**: Gemini only receives high-level summary signals (`row_count`, `column_count`, data types, uniqueness ratios, parse ratios).
3. **Local Calculations**: All mathematical operations and aggregations execute in your local Python runtime.

---

## 7. Supported Analysis Operations

All operations are executed via predefined Python functions in `src/executor.py`:

1. `numeric_summary`: Descriptive statistics (count, mean, median, std, min, max, quartiles).
2. `categorical_distribution`: Frequency counts and proportions for low/medium cardinality columns.
3. `groupby_aggregate`: Metric aggregation (`mean`, `sum`, `count`, `median`, `min`, `max`, `std`) grouped by category.
4. `top_n`: Ranked entity list by a numeric measure or occurrence frequency.
5. `time_record_count`: Temporal record count trends across days, months, or years.
6. `year_distribution`: Chronologically sorted record distribution across years.
7. `text_statistics`: Character length percentiles and word count metrics for natural language text.

---

## 8. Installation

### Prerequisites
- Python 3.10+
- `pip` or virtual environment manager

### Setup
```bash
# Clone the repository
git clone https://github.com/<your-username>/ai-csv-analyzer.git
cd ai-csv-analyzer

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 9. Configuring GEMINI_API_KEY

Create a `.env` file in the root directory:

```bash
# .env
GEMINI_API_KEY="your-google-gemini-api-key"
```

> **Note**: The application remains fully functional even without an API key. When offline or unconfigured, the system automatically uses deterministic rule-based summary generation.

---

## 10. Running the Application

Launch the Streamlit web dashboard:

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 11. Running Tests

The test suite is organized with `pytest`:

```bash
# Run all unit tests (72+ tests, zero network dependency)
pytest -q

# Run with verbose output
pytest -v

# Run live API integration tests (requires valid GEMINI_API_KEY)
pytest -m integration
```

---

## 12. CSV-Agnostic Design

AI CSV Analyzer contains **zero hardcoded column names or domain assumptions**. It operates reliably across diverse dataset structures:

- **Media & Text Datasets** (e.g. Netflix titles, movie catalogs with descriptions, release years, mixed durations).
- **Transactional & Sales Datasets** (e.g. multi-column continuous revenue/profit, timestamps, store locations).
- **Academic & Operational Datasets** (e.g. student grades, departments, missing values, outliers, zero dates).
- **Messy & Arbitrary Schemas** (e.g. irregular column headers, 100% null columns, constant single-value columns).

---

## 13. Known Limitations

- **Single-Table Scope**: Version 1 is designed for single CSV files and does not support multi-table relational joins.
- **In-Memory Limits**: Datasets must fit within system RAM (standard Pandas in-memory limitations apply; recommended $\le 500\text{ MB}$).
- **Non-Standard Delimiters**: Assumes standard comma or common delimiter conventions.
- **Complex Multi-Condition Filtering**: Queries requiring nested boolean filters across $\ge 3$ columns simultaneously are outside the scope of Version 1 operations.

---

## License

MIT License. Free for academic, personal, and commercial use.
