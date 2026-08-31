import pandas as pd
import numpy as np


# ==================================================
# ALLOWED AGGREGATION FUNCTIONS & LIMITS
# ==================================================

ALLOWED_AGG_FUNCS = {
    "mean": "mean",
    "sum": "sum",
    "count": "count",
    "median": "median",
    "min": "min",
    "max": "max",
    "std": "std"
}

MAX_TOP_N = 50
DEFAULT_TOP_N = 10


# ==================================================
# 1. NUMERIC SUMMARY
# ==================================================

def execute_numeric_summary(
    df: pd.DataFrame,
    columns: list[str],
    params: dict = None
) -> dict:
    """
    Execute numeric descriptive statistics on specified column(s).
    """
    col = columns[0]
    series = df[col]

    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return {
            "status": "error",
            "error": f"Column '{col}' is not a valid numeric data type."
        }

    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {
            "status": "error",
            "error": f"Column '{col}' contains no valid numeric data."
        }

    stats = {
        "count": int(clean.count()),
        "mean": round(float(clean.mean()), 2),
        "median": round(float(clean.median()), 2),
        "std": round(float(clean.std()), 2) if len(clean) > 1 else 0.0,
        "min": round(float(clean.min()), 2),
        "max": round(float(clean.max()), 2),
        "q25": round(float(clean.quantile(0.25)), 2),
        "q75": round(float(clean.quantile(0.75)), 2)
    }

    return {
        "status": "success",
        "operation": "numeric_summary",
        "columns": [col],
        "data": stats,
        "summary_facts": {
            "target_column": col,
            "mean_value": stats["mean"],
            "median_value": stats["median"],
            "min_value": stats["min"],
            "max_value": stats["max"]
        }
    }


# ==================================================
# 2. CATEGORICAL DISTRIBUTION
# ==================================================

def execute_categorical_distribution(
    df: pd.DataFrame,
    columns: list[str],
    params: dict = None
) -> dict:
    """
    Execute frequency distribution on a categorical column.
    """
    col = columns[0]
    params = params or {}
    top_n = min(MAX_TOP_N, max(1, int(params.get("top_n", DEFAULT_TOP_N))))

    series = df[col].dropna().astype(str).str.strip()
    if series.empty:
        return {
            "status": "error",
            "error": f"Column '{col}' contains no non-null values."
        }

    total_valid = len(series)
    value_counts = series.value_counts().head(top_n)

    distribution = []
    for val, count in value_counts.items():
        distribution.append({
            "category": str(val),
            "count": int(count),
            "percentage": round((count / total_valid * 100), 2)
        })

    most_frequent = distribution[0] if distribution else None

    return {
        "status": "success",
        "operation": "categorical_distribution",
        "columns": [col],
        "data": distribution,
        "summary_facts": {
            "target_column": col,
            "unique_count": int(series.nunique()),
            "most_common_category": most_frequent["category"] if most_frequent else None,
            "most_common_count": most_frequent["count"] if most_frequent else 0,
            "most_common_percentage": most_frequent["percentage"] if most_frequent else 0.0
        }
    }


# ==================================================
# 3. GROUPBY AGGREGATE
# ==================================================

def execute_groupby_aggregate(
    df: pd.DataFrame,
    columns: list[str],
    params: dict = None
) -> dict:
    """
    Aggregate a numeric target column grouped by a categorical column.
    columns: [group_col, target_col]
    """
    if len(columns) < 2:
        return {
            "status": "error",
            "error": "groupby_aggregate requires exactly 2 columns: [group_column, target_numeric_column]."
        }

    group_col, target_col = columns[0], columns[1]
    params = params or {}
    agg_func_name = str(params.get("agg_func", "mean")).lower()
    agg_func = ALLOWED_AGG_FUNCS.get(agg_func_name, "mean")
    top_n = min(MAX_TOP_N, max(1, int(params.get("top_n", DEFAULT_TOP_N))))

    if not pd.api.types.is_numeric_dtype(df[target_col]) or pd.api.types.is_bool_dtype(df[target_col]):
        return {
            "status": "error",
            "error": f"Target column '{target_col}' must be numeric for aggregation."
        }

    clean_df = df[[group_col, target_col]].dropna()
    if clean_df.empty:
        return {
            "status": "error",
            "error": f"No valid rows remaining after dropping nulls for '{group_col}' and '{target_col}'."
        }

    grouped = (
        clean_df.groupby(group_col, as_index=False)[target_col]
        .agg(agg_func)
        .sort_values(by=target_col, ascending=False)
        .head(top_n)
    )

    records = []
    for _, row in grouped.iterrows():
        val = row[target_col]
        records.append({
            group_col: str(row[group_col]),
            f"{agg_func}_{target_col}": round(float(val), 2) if pd.notna(val) else 0.0
        })

    top_group = records[0] if records else None

    return {
        "status": "success",
        "operation": "groupby_aggregate",
        "columns": [group_col, target_col],
        "data": records,
        "summary_facts": {
            "group_column": group_col,
            "target_column": target_col,
            "aggregation": agg_func,
            "highest_group": top_group[group_col] if top_group else None,
            "highest_value": top_group[f"{agg_func}_{target_col}"] if top_group else None
        }
    }


# ==================================================
# 4. TOP N RANKING
# ==================================================

def execute_top_n(
    df: pd.DataFrame,
    columns: list[str],
    params: dict = None
) -> dict:
    """
    Rank top entities by a numeric measure or occurrence count.
    columns: [entity_col, metric_col] (or [entity_col] for count ranking)
    """
    params = params or {}
    n = min(MAX_TOP_N, max(1, int(params.get("n", params.get("top_n", DEFAULT_TOP_N)))))
    ascending = bool(params.get("ascending", False))

    if len(columns) >= 2:
        entity_col, metric_col = columns[0], columns[1]
        if not pd.api.types.is_numeric_dtype(df[metric_col]):
            return {
                "status": "error",
                "error": f"Metric column '{metric_col}' must be numeric."
            }

        grouped = (
            df[[entity_col, metric_col]].dropna()
            .groupby(entity_col, as_index=False)[metric_col]
            .sum()
            .sort_values(by=metric_col, ascending=ascending)
            .head(n)
        )

        ranked = [
            {entity_col: str(r[entity_col]), metric_col: round(float(r[metric_col]), 2)}
            for _, r in grouped.iterrows()
        ]
    else:
        entity_col = columns[0]
        metric_col = "count"
        counts = df[entity_col].dropna().astype(str).str.strip().value_counts(ascending=ascending).head(n)
        ranked = [
            {entity_col: str(cat), "count": int(cnt)}
            for cat, cnt in counts.items()
        ]

    top_item = ranked[0] if ranked else None

    return {
        "status": "success",
        "operation": "top_n",
        "columns": columns,
        "data": ranked,
        "summary_facts": {
            "entity_column": entity_col,
            "metric_column": metric_col,
            "rank_1_entity": top_item[entity_col] if top_item else None,
            "rank_1_value": top_item.get(metric_col) if top_item else None
        }
    }


# ==================================================
# 5. TIME RECORD COUNT
# ==================================================

def execute_time_record_count(
    df: pd.DataFrame,
    columns: list[str],
    params: dict = None
) -> dict:
    """
    Aggregate record counts over time periods for a date/time column.
    """
    col = columns[0]
    parsed_dates = pd.to_datetime(df[col], errors="coerce", format="mixed").dropna()

    if len(parsed_dates) < 2:
        return {
            "status": "error",
            "error": f"Column '{col}' does not contain sufficient parseable date/time values."
        }

    earliest = parsed_dates.min()
    latest = parsed_dates.max()
    days_span = (latest - earliest).days

    # Select period frequency
    params = params or {}
    freq = str(params.get("freq", "")).upper()
    if freq not in ["Y", "M", "D"]:
        if days_span > 365 * 3:
            freq = "Y"
        elif days_span > 60:
            freq = "M"
        else:
            freq = "D"

    periods = parsed_dates.dt.to_period(freq).astype(str)
    counts = periods.value_counts().sort_index()

    timeline = [
        {"period": str(p), "count": int(c)}
        for p, c in counts.items()
    ]

    peak_period = max(timeline, key=lambda x: x["count"]) if timeline else None

    return {
        "status": "success",
        "operation": "time_record_count",
        "columns": [col],
        "data": timeline,
        "summary_facts": {
            "date_column": col,
            "frequency": freq,
            "earliest_date": str(earliest.date() if hasattr(earliest, "date") else earliest),
            "latest_date": str(latest.date() if hasattr(latest, "date") else latest),
            "peak_period": peak_period["period"] if peak_period else None,
            "peak_count": peak_period["count"] if peak_period else 0
        }
    }


# ==================================================
# 6. YEAR DISTRIBUTION
# ==================================================

def execute_year_distribution(
    df: pd.DataFrame,
    columns: list[str],
    params: dict = None
) -> dict:
    """
    Compute distribution of records across years.
    """
    col = columns[0]
    series = df[col]

    if pd.api.types.is_numeric_dtype(series):
        clean = pd.to_numeric(series, errors="coerce").dropna().astype(int)
    else:
        # Try extracting year from date string
        parsed = pd.to_datetime(series, errors="coerce", format="mixed").dropna()
        if parsed.empty:
            return {
                "status": "error",
                "error": f"Column '{col}' could not be parsed as year or date."
            }
        clean = parsed.dt.year

    if clean.empty:
        return {
            "status": "error",
            "error": f"No valid year data found in column '{col}'."
        }

    year_counts = clean.value_counts().sort_index()
    dist = [
        {"year": int(y), "count": int(c)}
        for y, c in year_counts.items()
    ]

    mode_year = int(clean.mode()[0]) if not clean.empty else int(clean.min())

    return {
        "status": "success",
        "operation": "year_distribution",
        "columns": [col],
        "data": dist,
        "summary_facts": {
            "year_column": col,
            "min_year": int(clean.min()),
            "max_year": int(clean.max()),
            "most_frequent_year": mode_year,
            "total_records": len(clean)
        }
    }


# ==================================================
# 7. TEXT STATISTICS
# ==================================================

def execute_text_statistics(
    df: pd.DataFrame,
    columns: list[str],
    params: dict = None
) -> dict:
    """
    Compute character length and word count metrics for a text column.
    """
    col = columns[0]
    series = df[col].dropna().astype(str).str.strip()

    if series.empty:
        return {
            "status": "error",
            "error": f"Column '{col}' contains no text values."
        }

    char_lengths = series.str.len()
    word_counts = series.str.split().str.len()

    stats = {
        "non_empty_count": int(series.count()),
        "avg_char_length": round(float(char_lengths.mean()), 2),
        "min_char_length": int(char_lengths.min()),
        "max_char_length": int(char_lengths.max()),
        "avg_word_count": round(float(word_counts.mean()), 2),
        "min_word_count": int(word_counts.min()),
        "max_word_count": int(word_counts.max())
    }

    return {
        "status": "success",
        "operation": "text_statistics",
        "columns": [col],
        "data": stats,
        "summary_facts": {
            "text_column": col,
            "average_characters": stats["avg_char_length"],
            "average_words": stats["avg_word_count"],
            "max_characters": stats["max_char_length"]
        }
    }


# ==================================================
# OPERATION DISPATCHER REGISTRY
# ==================================================

OPERATION_DISPATCHER = {
    "numeric_summary": execute_numeric_summary,
    "categorical_distribution": execute_categorical_distribution,
    "groupby_aggregate": execute_groupby_aggregate,
    "top_n": execute_top_n,
    "time_record_count": execute_time_record_count,
    "year_distribution": execute_year_distribution,
    "text_statistics": execute_text_statistics
}


# ==================================================
# SAFE EXECUTOR ENTRY POINT
# ==================================================

def execute_analysis_item(
    df: pd.DataFrame,
    analysis_item: dict
) -> dict:
    """
    Safely validate and execute a single analysis item against the DataFrame.
    Guarantees zero eval(), zero exec(), zero code execution.
    """
    if not isinstance(df, pd.DataFrame):
        return {
            "status": "error",
            "error": "Input 'df' must be a pandas DataFrame."
        }

    if not isinstance(analysis_item, dict):
        return {
            "status": "error",
            "error": "Analysis item must be a dictionary."
        }

    operation = analysis_item.get("operation")
    columns = analysis_item.get("columns", [])
    parameters = analysis_item.get("parameters", {})

    # 1. Operation Existence Check
    if not operation or operation not in OPERATION_DISPATCHER:
        return {
            "status": "error",
            "error": f"Unsupported or unknown operation: '{operation}'."
        }

    # 2. Columns Existence & Validity Check
    if not isinstance(columns, list) or len(columns) == 0:
        return {
            "status": "error",
            "error": "Operation requires a non-empty list of column names."
        }

    missing_cols = [c for c in columns if c not in df.columns]
    if missing_cols:
        return {
            "status": "error",
            "error": f"Specified column(s) not found in dataset: {missing_cols}."
        }

    # 3. Dispatch to Predefined Python Function
    handler = OPERATION_DISPATCHER[operation]
    try:
        result = handler(df, columns, parameters)
        return result
    except Exception as e:
        return {
            "status": "error",
            "error": f"Execution error in '{operation}': {str(e)}"
        }


def execute_plan(
    df: pd.DataFrame,
    plan: dict
) -> list[dict]:
    """
    Safely execute all operations in a validated plan dictionary.
    Returns a list of structured execution results.
    """
    if not isinstance(plan, dict) or "analyses" not in plan or not isinstance(plan["analyses"], list):
        return [{
            "status": "error",
            "error": "Plan must be a dictionary with an 'analyses' list."
        }]

    results = []
    for item in plan["analyses"]:
        res = execute_analysis_item(df, item)
        results.append(res)

    return results
