import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.profiler import profile_dataframe


# Modern, polished color palette for charts
PRIMARY_COLOR = "#6366F1"   # Indigo
ACCENT_COLOR = "#10B981"    # Emerald
CHART_TEMPLATE = "plotly_white"


# ==================================================
# 1. NUMERIC HISTOGRAMS
# ==================================================

def create_numeric_histogram(
    df: pd.DataFrame,
    column: str,
    profile: dict = None
) -> go.Figure | None:
    """
    Create a distribution histogram for a meaningful numeric column.
    Avoids single-value constant columns, boolean columns, and identifiers.
    """
    if column not in df.columns:
        return None

    series = df[column]
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None

    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 3 or clean.nunique() <= 1:
        return None

    # Check profile evidence if supplied
    if profile:
        info = profile.get("column_characteristics", {}).get(column, {})
        # If unique ratio is 1.0 on large datasets with sequential IDs, skip
        if len(df) > 50 and info.get("unique_ratio", 0) > 0.98:
            return None

    fig = px.histogram(
        df,
        x=column,
        nbins=min(30, max(10, clean.nunique())),
        title=f"Distribution of {column}",
        labels={column: column, "count": "Frequency"},
        template=CHART_TEMPLATE,
        color_discrete_sequence=[PRIMARY_COLOR]
    )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Count",
        bargap=0.08,
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig


# ==================================================
# 2. CATEGORICAL BAR CHARTS
# ==================================================

def create_category_barchart(
    df: pd.DataFrame,
    column: str,
    profile: dict = None,
    max_categories: int = 15
) -> go.Figure | None:
    """
    Create a sorted bar chart for manageable-cardinality categorical columns.
    Avoids high-cardinality columns, identifiers, and natural language text.
    """
    if column not in df.columns:
        return None

    series = df[column]
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return None

    total_rows = len(df)
    unique_count = int(series.nunique(dropna=True))

    # Evidence filtering: cardinality must be manageable
    if unique_count <= 1 or unique_count > 40:
        return None

    # Avoid identifier columns
    if total_rows > 15 and (unique_count / total_rows) > 0.85:
        return None

    # Avoid long text / comments
    if profile:
        info = profile.get("column_characteristics", {}).get(column, {})
        if info.get("average_length", 0) > 40 or info.get("date_parse_ratio", 0) >= 0.70:
            return None

    counts = series.dropna().astype(str).str.strip().value_counts().head(max_categories)
    if counts.empty:
        return None

    chart_df = pd.DataFrame({
        "Category": counts.index,
        "Count": counts.values
    })

    fig = px.bar(
        chart_df,
        x="Category",
        y="Count",
        title=f"Top Categories in {column}",
        template=CHART_TEMPLATE,
        color="Count",
        color_continuous_scale="Blues"
    )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Record Count",
        margin=dict(l=40, r=40, t=60, b=40),
        coloraxis_showscale=False
    )

    return fig


# ==================================================
# 3. AGGREGATED CATEGORICAL + NUMERIC BAR CHARTS
# ==================================================

def create_groupby_barchart(
    df: pd.DataFrame,
    cat_column: str,
    num_column: str,
    agg_func: str = "mean",
    profile: dict = None,
    max_categories: int = 12
) -> go.Figure | None:
    """
    Create an aggregated bar chart showing relationship between a category and a numeric measure.
    e.g. Mean sales by region, Average price by category.
    """
    if cat_column not in df.columns or num_column not in df.columns:
        return None

    cat_series = df[cat_column]
    num_series = df[num_column]

    if not pd.api.types.is_numeric_dtype(num_series) or pd.api.types.is_bool_dtype(num_series):
        return None

    cat_unique = int(cat_series.nunique(dropna=True))
    if cat_unique <= 1 or cat_unique > 30:
        return None

    # Check profile evidence
    if profile:
        cat_info = profile.get("column_characteristics", {}).get(cat_column, {})
        if cat_info.get("average_length", 0) > 40 or cat_info.get("date_parse_ratio", 0) >= 0.70:
            return None

    # Aggregate
    agg_df = (
        df.groupby(cat_column, as_index=False)[num_column]
        .agg(agg_func)
        .dropna()
        .sort_values(by=num_column, ascending=False)
        .head(max_categories)
    )

    if agg_df.empty or len(agg_df) <= 1:
        return None

    agg_label = agg_func.capitalize()
    fig = px.bar(
        agg_df,
        x=cat_column,
        y=num_column,
        title=f"{agg_label} {num_column} by {cat_column}",
        template=CHART_TEMPLATE,
        color=num_column,
        color_continuous_scale="Viridis"
    )

    fig.update_layout(
        xaxis_title=cat_column,
        yaxis_title=f"{agg_label} {num_column}",
        margin=dict(l=40, r=40, t=60, b=40),
        coloraxis_showscale=False
    )

    return fig


# ==================================================
# 4. TIME-SERIES TREND CHARTS
# ==================================================

def create_time_trend_chart(
    df: pd.DataFrame,
    date_column: str,
    num_column: str = None,
    agg_func: str = "sum",
    profile: dict = None
) -> go.Figure | None:
    """
    Create a line chart showing temporal trends when date evidence is reliable.
    Can plot record volume over time or metric aggregation over time.
    """
    if date_column not in df.columns:
        return None

    series = df[date_column]
    is_dt = pd.api.types.is_datetime64_any_dtype(series)

    if profile:
        date_ratio = profile.get("column_characteristics", {}).get(date_column, {}).get("date_parse_ratio", 0.0)
        if not is_dt and date_ratio < 0.70:
            return None
    elif not is_dt:
        # Introspect
        sample = series.dropna().astype(str)
        parsed_sample = pd.to_datetime(sample.head(50), errors="coerce", format="mixed")
        if parsed_sample.notna().mean() < 0.70:
            return None

    temp_df = df.copy()
    temp_df["__parsed_date__"] = pd.to_datetime(temp_df[date_column], errors="coerce", format="mixed")
    temp_df = temp_df.dropna(subset=["__parsed_date__"])

    if len(temp_df) < 2:
        return None

    if num_column and num_column in df.columns and pd.api.types.is_numeric_dtype(df[num_column]):
        temp_df = temp_df.dropna(subset=[num_column])
        trend_df = (
            temp_df.groupby("__parsed_date__", as_index=False)[num_column]
            .agg(agg_func)
            .sort_values("__parsed_date__")
        )
        title = f"{num_column} ({agg_func.capitalize()}) Over Time"
        y_label = f"{agg_func.capitalize()} {num_column}"
        y_col = num_column
    else:
        # Plot record counts over time
        trend_df = (
            temp_df.groupby("__parsed_date__", as_index=False)
            .size()
            .rename(columns={"size": "Record Count"})
            .sort_values("__parsed_date__")
        )
        title = f"Records Over Time ({date_column})"
        y_label = "Record Count"
        y_col = "Record Count"

    fig = px.line(
        trend_df,
        x="__parsed_date__",
        y=y_col,
        title=title,
        template=CHART_TEMPLATE,
        markers=True
    )

    fig.update_traces(line=dict(color=PRIMARY_COLOR, width=2.5))
    fig.update_layout(
        xaxis_title=date_column,
        yaxis_title=y_label,
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig


# ==================================================
# 5. CORRELATION HEATMAP
# ==================================================

def create_correlation_heatmap(
    df: pd.DataFrame,
    numeric_columns: list = None,
    profile: dict = None
) -> go.Figure | None:
    """
    Create an annotated correlation heatmap for numeric columns with non-zero variance.
    """
    if numeric_columns is None:
        numeric_columns = []
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                clean = pd.to_numeric(df[col], errors="coerce").dropna()
                if clean.nunique() > 1:
                    numeric_columns.append(col)

    if len(numeric_columns) < 2:
        return None

    corr = df[numeric_columns].corr(method="pearson").round(2)
    if corr.empty or corr.isna().all().all():
        return None

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        title="Pearson Correlation Matrix",
        template=CHART_TEMPLATE
    )

    fig.update_layout(
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig


# ==================================================
# 6. ALL MEANINGFUL VISUALIZATIONS GENERATOR
# ==================================================

def generate_all_visualizations(
    df: pd.DataFrame,
    profile: dict = None
) -> dict:
    """
    Generate all statistically meaningful visualizations for a given dataset.
    Returns a dictionary of Plotly figures. Empty dict if no meaningful visual exists.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")

    if profile is None:
        profile = profile_dataframe(df)

    figures = {
        "histograms": {},
        "category_charts": {},
        "aggregated_charts": {},
        "time_charts": {},
        "correlation_heatmap": None
    }

    characteristics = profile.get("column_characteristics", {})

    # 1. Histograms for numeric columns
    numeric_cols = []
    for col, info in characteristics.items():
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            clean = pd.to_numeric(df[col], errors="coerce").dropna()
            if clean.nunique() > 1:
                numeric_cols.append(col)
                fig = create_numeric_histogram(df, col, profile)
                if fig is not None:
                    figures["histograms"][col] = fig

    # 2. Categorical distribution bar charts
    cat_cols = []
    for col, info in characteristics.items():
        if col in df.columns:
            series = df[col]
            if not pd.api.types.is_numeric_dtype(series):
                u_cnt = info.get("unique_count", 0)
                if 1 < u_cnt <= 30:
                    fig = create_category_barchart(df, col, profile)
                    if fig is not None:
                        figures["category_charts"][col] = fig
                        cat_cols.append(col)

    # 3. Meaningful Categorical + Numeric Aggregated Bar Charts (Top 3 pairs)
    agg_pairs_count = 0
    for cat in cat_cols:
        for num in numeric_cols:
            if agg_pairs_count >= 3:
                break
            agg_fig = create_groupby_barchart(df, cat, num, agg_func="mean", profile=profile)
            if agg_fig is not None:
                figures["aggregated_charts"][f"{cat}_by_{num}"] = agg_fig
                agg_pairs_count += 1

    # 4. Time Trends
    for col, info in characteristics.items():
        if col in df.columns:
            if info.get("date_parse_ratio", 0.0) >= 0.70 or pd.api.types.is_datetime64_any_dtype(df[col]):
                # Plot metric if available
                num_target = numeric_cols[0] if numeric_cols else None
                t_fig = create_time_trend_chart(df, col, num_column=num_target, profile=profile)
                if t_fig is not None:
                    figures["time_charts"][col] = t_fig

    # 5. Correlation Heatmap
    if len(numeric_cols) >= 2:
        figures["correlation_heatmap"] = create_correlation_heatmap(df, numeric_cols, profile)

    return figures
