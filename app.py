import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from src.loader import load_csv
from src.profiler import profile_dataframe, create_llm_metadata
from src.quality import check_data_quality
from src.analyzer import analyze_dataset
from src.visualizer import generate_all_visualizations
from src.planner import plan_user_question
from src.executor import execute_analysis_item
from src.explainer import explain_result, UNMAPPABLE_FALLBACK


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI CSV Analyzer",
    page_icon="📊",
    layout="wide"
)

# Custom CSS styling for premium look & feel
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        color: #1E293B;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .quality-flag {
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
    }
    .result-box {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 8px;
        padding: 1.25rem;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:
    st.header("⚙️ Configuration")
    
    env_has_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    api_key_input = st.text_input(
        "Gemini API Key (Optional Override)",
        type="password",
        value="",
        placeholder="Enter key to override .env" if env_has_key else "Enter GEMINI_API_KEY",
        help="Reads from .env by default. Enter a key if you wish to override."
    )
    
    # Active key selection: user override > environment variable
    active_api_key = api_key_input.strip() if api_key_input.strip() else (os.getenv("GEMINI_API_KEY") if env_has_key else None)

    if active_api_key:
        if api_key_input.strip():
            st.success("Custom API Key active")
        else:
            st.success("API Key detected from environment")
    else:
        st.info("No API Key detected. Explanations will use deterministic factual summaries.")

    st.markdown("---")
    st.caption("AI CSV Analyzer v1.0 • Pure Pandas Execution")


# ==================================================
# HEADER
# ==================================================

st.markdown('<div class="main-title">📊 AI CSV Analyzer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Generic, dataset-agnostic data profiling, quality audit, automated EDA, and natural-language querying powered by safe Python execution.</div>',
    unsafe_allow_html=True
)


# ==================================================
# FILE UPLOAD
# ==================================================

uploaded_file = st.file_uploader(
    "Choose a CSV file to inspect",
    type=["csv"],
    help="Upload any valid CSV file regardless of domain or structure."
)


# ==================================================
# MAIN APPLICATION PIPELINE
# ==================================================

if uploaded_file is not None:

    # 1. LOAD CSV
    try:
        df = load_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Could not read the CSV file: {e}")
        st.stop()

    if df.empty:
        st.error("❌ The uploaded CSV file is empty.")
        st.stop()

    # 2. RUN PROFILER & QUALITY ANALYSIS
    profile = profile_dataframe(df)
    quality = check_data_quality(df, profile, missing_threshold=35.0)
    analysis = analyze_dataset(df, profile)
    metadata = create_llm_metadata(df, profile)

    # --------------------------------------------------
    # DATASET OVERVIEW
    # --------------------------------------------------
    st.markdown("### 📌 Dataset Overview")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Rows", f"{profile['rows']:,}")
    with col2:
        st.metric("Total Columns", f"{profile['columns']:,}")
    with col3:
        st.metric("Duplicate Rows", f"{profile['duplicate_rows']:,}")

    # --------------------------------------------------
    # DATASET PREVIEW
    # --------------------------------------------------
    with st.expander("🔍 Dataset Preview (First 50 Rows)", expanded=False):
        st.dataframe(df.head(50), use_container_width=True)

    # --------------------------------------------------
    # COLUMN PROFILE TABLE
    # --------------------------------------------------
    st.markdown("### 📋 Column Profile")
    profile_rows = []
    for col, info in profile.get("column_characteristics", {}).items():
        evidence_notes = []
        if info.get("min") is not None and info.get("max") is not None:
            evidence_notes.append(f"Range: [{info['min']}, {info['max']}]")
        if info.get("average_length"):
            evidence_notes.append(f"Avg length: {info['average_length']} chars")
        if info.get("date_parse_ratio", 0) >= 0.70:
            evidence_notes.append("Date format detected")
        if info.get("comma_ratio", 0) > 0.3:
            evidence_notes.append("Multi-value comma detected")

        profile_rows.append({
            "Column Name": col,
            "Data Type": info.get("dtype"),
            "Missing Count": info.get("missing_count"),
            "Missing %": f"{info.get('missing_percent')}%",
            "Unique Values": info.get("unique_count"),
            "Unique Ratio": info.get("unique_ratio"),
            "Statistical Evidence": ", ".join(evidence_notes) if evidence_notes else "Standard"
        })

    profile_df = pd.DataFrame(profile_rows)
    st.dataframe(profile_df, use_container_width=True)

    # --------------------------------------------------
    # DATA QUALITY AUDIT
    # --------------------------------------------------
    st.markdown("### 🛡️ Data Quality Audit")
    qcol1, qcol2 = st.columns([1, 1])

    with qcol1:
        st.markdown("**1. Missing Values by Column:**")
        missing_data = [
            {"Column": c, "Missing Count": info["missing_count"], "Missing %": f"{info['missing_percent']}%"}
            for c, info in quality["missing_overview"].items()
        ]
        st.dataframe(pd.DataFrame(missing_data), use_container_width=True, height=220)

    with qcol2:
        st.markdown("**2. Significant Quality Flags:**")
        
        # Significant missing (>= 35%)
        if quality["significant_missing_columns"]:
            for col, pct in quality["significant_missing_columns"].items():
                st.warning(f"⚠️ **High Missingness**: Column `{col}` has **{pct}%** missing data (≥ 35% threshold).")
        else:
            st.success("✅ No columns exceed the 35% missing threshold.")

        # Duplicate rows
        if quality["duplicate_rows"] > 0:
            st.warning(f"⚠️ **Duplicate Rows**: Detected **{quality['duplicate_rows']}** exact duplicate rows ({quality['duplicate_percent']}%).")
        else:
            st.success("✅ Zero duplicate rows detected.")

        # Outliers
        if quality["outliers"]:
            for col, count in quality["outliers"].items():
                d = quality["outlier_details"][col]
                st.warning(f"⚠️ **Outlier Warning**: Column `{col}` has **{count}** statistical outlier(s) outside IQR bounds [{d['lower_bound']}, {d['upper_bound']}].")
        else:
            st.success("✅ No numeric outliers detected.")

    # --------------------------------------------------
    # AUTOMATIC EDA TABS
    # --------------------------------------------------
    st.markdown("### 📈 Automatic Exploratory Data Analysis")

    # Determine which tabs are meaningful
    available_tabs = []
    tab_keys = []

    if analysis["numeric_summaries"]:
        available_tabs.append("Descriptive Statistics")
        tab_keys.append("stats")

    if analysis["categorical_distributions"]:
        available_tabs.append("Distributions")
        tab_keys.append("dist")

    if analysis["correlation_analysis"]["columns"]:
        available_tabs.append("Relationships & Correlation")
        tab_keys.append("corr")

    if analysis["datetime_analyses"] or analysis["year_distributions"]:
        available_tabs.append("Time Analysis")
        tab_keys.append("time")

    if analysis["text_statistics"]:
        available_tabs.append("Text Analysis")
        tab_keys.append("text")

    if available_tabs:
        tabs = st.tabs(available_tabs)

        for i, key in enumerate(tab_keys):
            with tabs[i]:
                if key == "stats":
                    st.markdown("#### Numeric Summaries")
                    stats_list = []
                    for c, s in analysis["numeric_summaries"].items():
                        stats_list.append({
                            "Column": c,
                            "Count": s["count"],
                            "Mean": s["mean"],
                            "Median": s["median"],
                            "Std Dev": s["std"],
                            "Min": s["min"],
                            "Max": s["max"]
                        })
                    st.dataframe(pd.DataFrame(stats_list), use_container_width=True)

                elif key == "dist":
                    st.markdown("#### Categorical Frequency Distributions")
                    for c, d in analysis["categorical_distributions"].items():
                        st.markdown(f"**Column: `{c}`** ({d['unique_categories']} unique categories)")
                        cat_df = pd.DataFrame(d["top_categories"])
                        st.dataframe(cat_df, use_container_width=True)

                elif key == "corr":
                    st.markdown("#### Pearson Correlation Matrix")
                    corr_dict = analysis["correlation_analysis"]["matrix"]
                    corr_df = pd.DataFrame(corr_dict)
                    st.dataframe(corr_df, use_container_width=True)

                    if analysis["correlation_analysis"]["strong_pairs"]:
                        st.markdown("**Strong Relationships (|r| ≥ 0.70):**")
                        for pair in analysis["correlation_analysis"]["strong_pairs"]:
                            st.write(f"- `{pair['column_1']}` & `{pair['column_2']}`: **r = {pair['correlation']}**")

                elif key == "time":
                    st.markdown("#### Temporal Trends & Distributions")
                    for c, dt in analysis["datetime_analyses"].items():
                        st.write(f"**Date Range for `{c}`:** {dt['earliest_date']} → {dt['latest_date']} ({dt['total_parsed']} parsed records)")
                        st.dataframe(pd.DataFrame(dt["records_over_time"]), use_container_width=True)

                    for c, yd in analysis["year_distributions"].items():
                        st.write(f"**Year Distribution for `{c}`:** Range [{yd['min_year']} – {yd['max_year']}], Most Common: **{yd['most_common_year']}**")
                        st.dataframe(pd.DataFrame(yd["distribution"]), use_container_width=True)

                elif key == "text":
                    st.markdown("#### Natural Language Text Statistics")
                    text_rows = []
                    for c, t in analysis["text_statistics"].items():
                        text_rows.append({
                            "Column": c,
                            "Non-Empty Count": t["non_empty_count"],
                            "Avg Characters": t["avg_char_length"],
                            "Max Characters": t["max_char_length"],
                            "Avg Words": t["avg_word_count"]
                        })
                    st.dataframe(pd.DataFrame(text_rows), use_container_width=True)
    else:
        st.info("No structured EDA sections available for this dataset structure.")

    # --------------------------------------------------
    # AUTOMATIC VISUALIZATIONS
    # --------------------------------------------------
    st.markdown("### 📊 Automatic Visualizations")
    figures = generate_all_visualizations(df, profile)

    has_any_viz = False

    # Histograms
    if figures["histograms"]:
        has_any_viz = True
        st.markdown("#### Distributions (Histograms)")
        h_cols = st.columns(min(2, len(figures["histograms"])))
        for idx, (c, fig) in enumerate(figures["histograms"].items()):
            with h_cols[idx % len(h_cols)]:
                st.plotly_chart(fig, use_container_width=True)

    # Category Bar Charts
    if figures["category_charts"]:
        has_any_viz = True
        st.markdown("#### Categorical Breakdowns")
        c_cols = st.columns(min(2, len(figures["category_charts"])))
        for idx, (c, fig) in enumerate(figures["category_charts"].items()):
            with c_cols[idx % len(c_cols)]:
                st.plotly_chart(fig, use_container_width=True)

    # Aggregated Charts
    if figures["aggregated_charts"]:
        has_any_viz = True
        st.markdown("#### Aggregated Relationships")
        a_cols = st.columns(min(2, len(figures["aggregated_charts"])))
        for idx, (name, fig) in enumerate(figures["aggregated_charts"].items()):
            with a_cols[idx % len(a_cols)]:
                st.plotly_chart(fig, use_container_width=True)

    # Time Trends
    if figures["time_charts"]:
        has_any_viz = True
        st.markdown("#### Trends Over Time")
        for c, fig in figures["time_charts"].items():
            st.plotly_chart(fig, use_container_width=True)

    # Correlation Heatmap
    if figures["correlation_heatmap"] is not None:
        has_any_viz = True
        st.markdown("#### Correlation Heatmap")
        st.plotly_chart(figures["correlation_heatmap"], use_container_width=True)

    if not has_any_viz:
        st.info("No statistically meaningful visualizations could be generated for this dataset.")

    # --------------------------------------------------
    # ASK YOUR DATA (NATURAL LANGUAGE Q&A)
    # --------------------------------------------------
    st.markdown("---")
    st.markdown("### 💬 Ask Your Data")
    st.caption("Ask questions in plain English. The Gemini planner maps your question to a safe, predefined Python operation, and explains the verified calculation.")

    user_question = st.text_input(
        "Enter your question about this dataset:",
        placeholder="e.g., Which category appears most frequently? What are the top 5 regions by sales?"
    )

    if user_question:
        with st.spinner("Analyzing question and executing Python calculation..."):
            
            # Step 1: Translate Question to Structured Plan via Gemini Planner
            try:
                plan = plan_user_question(
                    user_question=user_question,
                    metadata=metadata,
                    api_key=active_api_key
                )
            except Exception as e:
                plan = None

            if plan is None:
                st.warning(f"⚠️ {UNMAPPABLE_FALLBACK}")
                st.info("💡 **Tip**: Make sure your question refers to entities, metrics, categories, or dates present in the uploaded dataset.")
            else:
                # Step 2: Safe Execution via Pure Pandas Dispatcher (Zero eval / Zero exec)
                exec_result = execute_analysis_item(df, plan)

                if exec_result.get("status") != "success":
                    st.error(f"❌ Execution error: {exec_result.get('error')}")
                else:
                    # Step 3: Factual Explanation
                    explanation = explain_result(
                        user_question=user_question,
                        calculated_result=exec_result,
                        api_key=active_api_key
                    )

                    # Step 4: Render Results
                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.markdown("#### 🎯 Analysis Result")
                    
                    st.markdown(f"**Operation Executed**: `{plan.get('operation')}` on column(s): `{plan.get('columns')}`")
                    
                    # Display result table or metric
                    data = exec_result.get("data")
                    if isinstance(data, list) and data:
                        st.dataframe(pd.DataFrame(data), use_container_width=True)
                    elif isinstance(data, dict):
                        st.json(data)
                    else:
                        st.write(data)

                    # AI Explanation
                    st.markdown("#### 💡 Explanation")
                    st.success(explanation)
                    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.info("👆 Please upload a CSV file from the file uploader above to begin your analysis.")