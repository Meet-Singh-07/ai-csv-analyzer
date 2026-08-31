import pandas as pd
import numpy as np

from src.profiler import profile_dataframe


# ==================================================
# 1. NUMERIC SUMMARIES
# ==================================================

def compute_numeric_summaries(df: pd.DataFrame, profile: dict) -> dict:
    """
    Compute descriptive statistics for meaningful numeric columns.
    Excludes identifier-like continuous sequences or constant columns.
    """
    summaries = {}
    characteristics = profile.get("column_characteristics", {})

    for column, info in characteristics.items():
        if column not in df.columns:
            continue

        series = df[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue

        clean = pd.to_numeric(series, errors="coerce").dropna()
        if len(clean) < 2:
            continue

        # Skip constant columns (no variation)
        if clean.nunique() <= 1:
            continue

        # Skip year columns from standard summary if flagged as year
        min_val = float(clean.min())
        max_val = float(clean.max())
        unique_cnt = int(clean.nunique())
        is_integer_like = bool((clean % 1 == 0).all())

        # If it strictly represents a year distribution, it will be handled by year_distribution
        if is_integer_like and 1800 <= min_val and max_val <= 2100 and unique_cnt < 200 and min_val >= 1800:
            # Still provide summary or allow both
            pass

        summaries[column] = {
            "count": int(clean.count()),
            "mean": round(float(clean.mean()), 2),
            "median": round(float(clean.median()), 2),
            "min": round(min_val, 2),
            "max": round(max_val, 2),
            "std": round(float(clean.std()), 2) if len(clean) > 1 else 0.0
        }

    return summaries


# ==================================================
# 2. CATEGORICAL DISTRIBUTIONS
# ==================================================

def compute_categorical_distributions(
    df: pd.DataFrame,
    profile: dict,
    max_unique_threshold: int = 40,
    max_top_n: int = 10
) -> dict:
    """
    Compute frequency tables for manageable-cardinality categorical columns.
    Avoids identifier-like columns, high-cardinality columns, and long free text.
    """
    distributions = {}
    total_rows = len(df)
    characteristics = profile.get("column_characteristics", {})

    for column, info in characteristics.items():
        if column not in df.columns:
            continue

        series = df[column]

        # Skip numeric columns from categorical distributions
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            continue

        unique_count = info.get("unique_count", 0)
        unique_ratio = info.get("unique_ratio", 0.0)
        avg_len = info.get("average_length", 0.0)
        date_ratio = info.get("date_parse_ratio", 0.0)

        # Skip date-like columns
        if date_ratio >= 0.70:
            continue

        # Skip long natural-language text
        if avg_len > 40:
            continue

        # Skip identifier-like columns (high uniqueness with > 15 rows)
        if total_rows > 15 and unique_ratio > 0.85:
            continue

        # Only include manageable cardinality (between 2 and max_unique_threshold)
        if 1 < unique_count <= max_unique_threshold:
            series = df[column].dropna().astype(str).str.strip()
            if series.empty:
                continue

            value_counts = series.value_counts().head(max_top_n)
            valid_count = len(series)

            freq_list = []
            for val, cnt in value_counts.items():
                freq_list.append({
                    "value": str(val),
                    "count": int(cnt),
                    "percentage": round((cnt / valid_count * 100), 2) if valid_count > 0 else 0.0
                })

            distributions[column] = {
                "unique_categories": unique_count,
                "top_categories": freq_list
            }

    return distributions


# ==================================================
# 3. TEXT STATISTICS
# ==================================================

def compute_text_statistics(df: pd.DataFrame, profile: dict) -> dict:
    """
    Compute text-length and word-count statistics for natural-language text columns.
    """
    text_stats = {}
    characteristics = profile.get("column_characteristics", {})

    for column, info in characteristics.items():
        if column not in df.columns:
            continue

        series = df[column]
        if not pd.api.types.is_object_dtype(series) and not pd.api.types.is_string_dtype(series):
            continue

        avg_len = info.get("average_length", 0.0)
        max_len = info.get("max_length", 0)
        date_ratio = info.get("date_parse_ratio", 0.0)
        unique_ratio = info.get("unique_ratio", 0.0)

        # Skip strong date columns
        if date_ratio >= 0.70:
            continue

        # Must have text characteristics: moderate/high length and high uniqueness
        is_text = (avg_len >= 25 or max_len >= 60) and (unique_ratio >= 0.3 or len(df) <= 10)
        if not is_text:
            continue

        clean_text = series.dropna().astype(str).str.strip()
        if clean_text.empty:
            continue

        char_lengths = clean_text.str.len()
        word_counts = clean_text.str.split().str.len()

        text_stats[column] = {
            "non_empty_count": int(clean_text.count()),
            "avg_char_length": round(float(char_lengths.mean()), 2),
            "min_char_length": int(char_lengths.min()),
            "max_char_length": int(char_lengths.max()),
            "avg_word_count": round(float(word_counts.mean()), 2)
        }

    return text_stats


# ==================================================
# 4. DATE/TIME ANALYSIS
# ==================================================

def compute_datetime_analyses(df: pd.DataFrame, profile: dict) -> dict:
    """
    Compute date range and records-over-time trend when date evidence is strong.
    """
    datetime_analyses = {}
    characteristics = profile.get("column_characteristics", {})

    for column, info in characteristics.items():
        if column not in df.columns:
            continue

        series = df[column]
        date_ratio = info.get("date_parse_ratio", 0.0)
        is_dt_dtype = pd.api.types.is_datetime64_any_dtype(series)

        if not is_dt_dtype and date_ratio < 0.70:
            continue

        parsed_dates = pd.to_datetime(series, errors="coerce", format="mixed").dropna()
        if len(parsed_dates) < 2:
            continue

        earliest = parsed_dates.min()
        latest = parsed_dates.max()

        # Decide grouping frequency based on span
        days_span = (latest - earliest).days
        if days_span > 365 * 3:
            period_str = parsed_dates.dt.to_period("Y").astype(str)
        elif days_span > 60:
            period_str = parsed_dates.dt.to_period("M").astype(str)
        else:
            period_str = parsed_dates.dt.to_period("D").astype(str)

        timeline_counts = period_str.value_counts().sort_index()
        records_over_time = [
            {"period": str(period), "count": int(cnt)}
            for period, cnt in timeline_counts.items()
        ]

        datetime_analyses[column] = {
            "earliest_date": str(earliest.date() if hasattr(earliest, "date") else earliest),
            "latest_date": str(latest.date() if hasattr(latest, "date") else latest),
            "total_parsed": int(len(parsed_dates)),
            "records_over_time": records_over_time
        }

    return datetime_analyses


# ==================================================
# 5. YEAR DISTRIBUTION
# ==================================================

def compute_year_distributions(df: pd.DataFrame, profile: dict) -> dict:
    """
    Compute year distribution when statistical evidence suggests a column represents years
    (e.g., integer values between 1800 and 2100).
    """
    year_distributions = {}
    characteristics = profile.get("column_characteristics", {})

    for column, info in characteristics.items():
        if column not in df.columns:
            continue

        series = df[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue

        clean = pd.to_numeric(series, errors="coerce").dropna()
        if len(clean) < 2:
            continue

        min_val = float(clean.min())
        max_val = float(clean.max())
        is_integer_like = bool((clean % 1 == 0).all())

        # Year criteria: integer values within realistic year span [1800, 2100]
        if is_integer_like and 1800 <= min_val and max_val <= 2100:
            year_series = clean.astype(int)
            counts = year_series.value_counts().sort_index()

            dist = [
                {"year": int(year), "count": int(cnt)}
                for year, cnt in counts.items()
            ]

            most_common = int(year_series.mode()[0]) if not year_series.empty else int(min_val)

            year_distributions[column] = {
                "min_year": int(min_val),
                "max_year": int(max_val),
                "most_common_year": most_common,
                "distribution": dist
            }

    return year_distributions


# ==================================================
# 6. CORRELATIONS
# ==================================================

def compute_correlations(df: pd.DataFrame, profile: dict) -> dict:
    """
    Compute Pearson correlation matrix when at least 2 meaningful numeric columns exist.
    """
    characteristics = profile.get("column_characteristics", {})
    numeric_cols = []

    for column, info in characteristics.items():
        if column not in df.columns:
            continue
        series = df[column]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            clean = pd.to_numeric(series, errors="coerce").dropna()
            # Must have non-trivial variation
            if clean.nunique() > 1:
                numeric_cols.append(column)

    if len(numeric_cols) < 2:
        return {
            "columns": [],
            "matrix": {},
            "strong_pairs": []
        }

    corr_df = df[numeric_cols].corr(method="pearson")
    matrix = {}
    strong_pairs = []

    for c1 in numeric_cols:
        matrix[c1] = {}
        for c2 in numeric_cols:
            val = corr_df.loc[c1, c2]
            rounded = round(float(val), 4) if pd.notna(val) else 0.0
            matrix[c1][c2] = rounded

            # Track unique strong pairs
            if c1 < c2 and pd.notna(val) and abs(val) >= 0.70:
                strong_pairs.append({
                    "column_1": c1,
                    "column_2": c2,
                    "correlation": rounded
                })

    return {
        "columns": numeric_cols,
        "matrix": matrix,
        "strong_pairs": strong_pairs
    }


# ==================================================
# MAIN ANALYZER ENTRY POINT
# ==================================================

def analyze_dataset(df: pd.DataFrame, profile: dict = None) -> dict:
    """
    Perform generic, deterministic exploratory analysis on a DataFrame using statistical evidence.
    Returns structured data (Python dictionaries & lists), strictly without UI code or LLM calls.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")

    if profile is None:
        profile = profile_dataframe(df)

    numeric_summaries = compute_numeric_summaries(df, profile)
    categorical_distributions = compute_categorical_distributions(df, profile)
    text_statistics = compute_text_statistics(df, profile)
    datetime_analyses = compute_datetime_analyses(df, profile)
    year_distributions = compute_year_distributions(df, profile)
    correlation_analysis = compute_correlations(df, profile)

    return {
        "numeric_summaries": numeric_summaries,
        "categorical_distributions": categorical_distributions,
        "text_statistics": text_statistics,
        "datetime_analyses": datetime_analyses,
        "year_distributions": year_distributions,
        "correlation_analysis": correlation_analysis
    }
