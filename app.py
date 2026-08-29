import streamlit as st
import pandas as pd

from src.profiler import profile_dataframe
from src.quality import check_data_quality

from src.eda import (
    get_numeric_summary,
    get_categorical_summary,
    get_correlation,
    create_histograms,
    create_category_charts,
    create_correlation_heatmap,
    create_trend_charts
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CSV AI Analyzer",
    layout="wide"
)


# ==================================================
# TITLE
# ==================================================

st.title("CSV AI Analyzer")

st.write(
    "Upload a CSV file to automatically analyze "
    "its structure, quality, statistics, and patterns."
)


# ==================================================
# FILE UPLOAD
# ==================================================

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)


# ==================================================
# MAIN APPLICATION
# ==================================================

if uploaded_file is not None:

    # ==================================================
    # LOAD DATASET
    # ==================================================

    try:
        df = pd.read_csv(uploaded_file)

    except Exception as e:

        st.error(
            f"Could not read the CSV file: {e}"
        )

        st.stop()


    # Check for empty dataset

    if df.empty:

        st.error(
            "The uploaded CSV file is empty."
        )

        st.stop()


    # ==================================================
    # PROFILE DATASET
    # ==================================================

    profile = profile_dataframe(df)


    # ==================================================
    # DATA QUALITY
    # ==================================================

    quality = check_data_quality(
        df,
        profile
    )


    # ==================================================
    # DATASET PREVIEW
    # ==================================================

    st.header("Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True
    )


    # ==================================================
    # DATASET OVERVIEW
    # ==================================================

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Rows",
            profile["rows"]
        )


    with col2:

        st.metric(
            "Columns",
            profile["columns"]
        )


    with col3:

        st.metric(
            "Duplicate Rows",
            profile["duplicate_rows"]
        )


    # ==================================================
    # COLUMN TYPES
    # ==================================================

    st.subheader("Column Types")

    col1, col2, col3 = st.columns(3)


    # -------------------------
    # Numeric
    # -------------------------

    with col1:

        st.write("### Numeric Columns")

        if profile["numeric_columns"]:

            st.write(
                profile["numeric_columns"]
            )

        else:

            st.info(
                "No numeric columns found."
            )


    # -------------------------
    # Categorical
    # -------------------------

    with col2:

        st.write("### Categorical Columns")

        if profile["categorical_columns"]:

            st.write(
                profile["categorical_columns"]
            )

        else:

            st.info(
                "No categorical columns found."
            )


    # -------------------------
    # Date
    # -------------------------

    with col3:

        st.write("### Date Columns")

        if profile["date_columns"]:

            st.write(
                profile["date_columns"]
            )

        else:

            st.info(
                "No date columns found."
            )


    # ==================================================
    # MISSING VALUES
    # ==================================================

    st.header("Missing Values")

    missing_df = pd.DataFrame({
        "Column": list(
            profile["missing_counts"].keys()
        ),

        "Missing Values": list(
            profile["missing_counts"].values()
        ),

        "Missing %": list(
            profile["missing_percentages"].values()
        )
    })


    st.dataframe(
        missing_df,
        use_container_width=True
    )


    # ==================================================
    # DATA QUALITY ISSUES
    # ==================================================

    st.header("Data Quality Issues")


    # -------------------------
    # High Missing Values
    # -------------------------

    if quality["high_missing_columns"]:

        st.warning(
            "Columns with high missing values:"
        )

        for column, percentage in quality[
            "high_missing_columns"
        ].items():

            st.write(
                f"**{column}** → "
                f"{percentage:.1f}% missing"
            )

    else:

        st.success(
            "No columns have high missing values."
        )


    # -------------------------
    # Duplicate Rows
    # -------------------------

    if quality["duplicate_rows"] > 0:

        st.warning(
            f"{quality['duplicate_rows']} "
            "duplicate row(s) detected."
        )

    else:

        st.success(
            "No duplicate rows detected."
        )


    # -------------------------
    # Outliers
    # -------------------------

    if quality["outliers"]:

        st.warning(
            "Numeric outliers detected:"
        )

        for column, count in quality[
            "outliers"
        ].items():

            st.write(
                f"**{column}** → "
                f"{count} outlier(s)"
            )

    else:

        st.success(
            "No numeric outliers detected."
        )


    # ==================================================
    # AUTOMATIC EDA
    # ==================================================

    st.header(
        "Exploratory Data Analysis"
    )


    tab1, tab2, tab3 = st.tabs([
        "Statistics",
        "Visualizations",
        "Correlation"
    ])


    # ==================================================
    # TAB 1 — STATISTICS
    # ==================================================

    with tab1:

        # -------------------------
        # Numeric Statistics
        # -------------------------

        st.subheader(
            "Numeric Statistics"
        )

        numeric_summary = get_numeric_summary(
            df,
            profile["numeric_columns"]
        )


        if numeric_summary is not None:

            st.dataframe(
                numeric_summary,
                use_container_width=True
            )

        else:

            st.info(
                "No numeric columns available."
            )


        # -------------------------
        # Categorical Statistics
        # -------------------------

        st.subheader(
            "Categorical Statistics"
        )

        categorical_summary = get_categorical_summary(
            df,
            profile["categorical_columns"]
        )


        if categorical_summary:

            for column, summary in (
                categorical_summary.items()
            ):

                st.write(
                    f"**{column}**"
                )

                st.dataframe(
                    summary,
                    use_container_width=True
                )

        else:

            st.info(
                "No categorical columns available."
            )


    # ==================================================
    # TAB 2 — VISUALIZATIONS
    # ==================================================

    with tab2:

        # -------------------------
        # Numeric Distributions
        # -------------------------

        st.subheader(
            "Numeric Distributions"
        )

        histograms = create_histograms(
            df,
            profile["numeric_columns"]
        )


        if histograms:

            for column, chart in (
                histograms.items()
            ):

                st.plotly_chart(
                    chart,
                    use_container_width=True
                )

        else:

            st.info(
                "No numeric columns available "
                "for histograms."
            )


        # -------------------------
        # Categorical Distributions
        # -------------------------

        st.subheader(
            "Categorical Distributions"
        )

        category_charts = create_category_charts(
            df,
            profile["categorical_columns"]
        )


        if category_charts:

            for column, chart in (
                category_charts.items()
            ):

                st.plotly_chart(
                    chart,
                    use_container_width=True
                )

        else:

            st.info(
                "No categorical columns available "
                "for bar charts."
            )


        # -------------------------
        # Trends Over Time
        # -------------------------

        st.subheader(
            "Trends Over Time"
        )

        trend_charts = create_trend_charts(
            df,
            profile["date_columns"],
            profile["numeric_columns"]
        )


        if trend_charts:

            for column, chart in (
                trend_charts.items()
            ):

                st.plotly_chart(
                    chart,
                    use_container_width=True
                )

        else:

            st.info(
                "No date and numeric column "
                "combination was found for "
                "trend analysis."
            )


    # ==================================================
    # TAB 3 — CORRELATION
    # ==================================================

    with tab3:

        st.subheader(
            "Correlation Matrix"
        )

        correlation = get_correlation(
            df,
            profile["numeric_columns"]
        )


        if correlation is not None:

            st.dataframe(
                correlation,
                use_container_width=True
            )


            heatmap = create_correlation_heatmap(
                df,
                profile["numeric_columns"]
            )


            st.plotly_chart(
                heatmap,
                use_container_width=True
            )

        else:

            st.info(
                "At least two numeric columns "
                "are required for correlation analysis."
            )