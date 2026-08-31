import pandas as pd


def check_data_quality(
    df: pd.DataFrame,
    profile: dict = None,
    missing_threshold: float = 35.0
) -> dict:
    """
    Perform generic, dataset-agnostic data quality analysis on any DataFrame.

    Checks:
    1. Missing value counts & percentages for EVERY column.
    2. Significant missing-data detection (default threshold >= 35%).
    3. Duplicate row detection.
    4. Numeric outlier detection using the Interquartile Range (IQR) rule:
       - Q1 = 25th percentile
       - Q3 = 75th percentile
       - IQR = Q3 - Q1
       - Outlier bounds: [Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")

    total_rows = len(df)
    total_columns = len(df.columns)

    # --------------------------------------------------
    # 1 & 2. Missing-Value Analysis (Every Column)
    # --------------------------------------------------
    missing_overview = {}
    missing_counts = {}
    missing_percentages = {}
    significant_missing_columns = {}

    for column in df.columns:
        series = df[column]
        m_count = int(series.isna().sum())
        m_pct = round((m_count / total_rows * 100), 2) if total_rows > 0 else 0.0

        missing_counts[column] = m_count
        missing_percentages[column] = m_pct
        missing_overview[column] = {
            "missing_count": m_count,
            "missing_percent": m_pct
        }

        # Significant missing-data detection
        if m_pct >= missing_threshold:
            significant_missing_columns[column] = m_pct

    # --------------------------------------------------
    # 3. Duplicate-Row Detection
    # --------------------------------------------------
    duplicate_rows = int(df.duplicated().sum()) if total_rows > 0 else 0
    duplicate_percent = (
        round((duplicate_rows / total_rows * 100), 2) if total_rows > 0 else 0.0
    )

    # --------------------------------------------------
    # 4. Numeric Outlier Detection (IQR Method)
    # --------------------------------------------------
    # Determine numeric columns from profile if supplied, else introspect DataFrame
    numeric_columns = []
    if profile and isinstance(profile, dict) and "numeric_columns" in profile:
        numeric_columns = [
            c for c in profile["numeric_columns"] if c in df.columns
        ]
    else:
        numeric_columns = [
            col for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
        ]

    outliers = {}
    outlier_details = {}

    for column in numeric_columns:
        clean_series = pd.to_numeric(df[column], errors="coerce").dropna()

        # Need at least 4 data points for meaningful quartiles
        if len(clean_series) < 4:
            continue

        q1 = float(clean_series.quantile(0.25))
        q3 = float(clean_series.quantile(0.75))
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        is_outlier = (clean_series < lower_bound) | (clean_series > upper_bound)
        outlier_count = int(is_outlier.sum())

        outlier_details[column] = {
            "outlier_count": outlier_count,
            "outlier_percent": (
                round((outlier_count / total_rows * 100), 2)
                if total_rows > 0
                else 0.0
            ),
            "lower_bound": round(lower_bound, 4),
            "upper_bound": round(upper_bound, 4),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4)
        }

        if outlier_count > 0:
            outliers[column] = outlier_count

    # --------------------------------------------------
    # 5. Structured Quality Report
    # --------------------------------------------------
    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "duplicate_rows": duplicate_rows,
        "duplicate_percent": duplicate_percent,
        "missing_overview": missing_overview,
        "missing_counts": missing_counts,
        "missing_percentages": missing_percentages,
        "significant_missing_columns": significant_missing_columns,
        "high_missing_columns": significant_missing_columns,  # Backward compatibility
        "missing_threshold": missing_threshold,
        "outliers": outliers,
        "outlier_details": outlier_details
    }