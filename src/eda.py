import pandas as pd
import plotly.express as px


def get_numeric_summary(df, numeric_columns):
    """
    Return descriptive statistics for numeric columns.
    """

    if not numeric_columns:
        return None

    return df[numeric_columns].describe()


def get_categorical_summary(df, categorical_columns):
    """
    Return the top 10 most common values
    for every categorical column.
    """

    summaries = {}

    for column in categorical_columns:
        summaries[column] = df[column].value_counts().head(10)

    return summaries

def create_trend_charts(
    df,
    date_columns,
    numeric_columns
):
    """
    Create line charts using a detected date column
    and every available numeric column.
    """

    charts = {}

    if not date_columns or not numeric_columns:
        return charts

    date_column = date_columns[0]

    temp_df = df.copy()

    temp_df[date_column] = pd.to_datetime(
        temp_df[date_column],
        errors="coerce"
    )

    for column in numeric_columns:

        chart_df = temp_df[
            [date_column, column]
        ].dropna()

        chart_df = chart_df.sort_values(
            date_column
        )

        charts[column] = px.line(
            chart_df,
            x=date_column,
            y=column,
            title=f"{column} over time"
        )

    return charts

def get_correlation(df, numeric_columns):
    """
    Return the correlation matrix for numeric columns.
    """

    if len(numeric_columns) < 2:
        return None

    return df[numeric_columns].corr()


def create_histograms(df, numeric_columns):
    """
    Create one histogram for every numeric column.
    """

    charts = {}

    for column in numeric_columns:

        charts[column] = px.histogram(
            df,
            x=column,
            title=f"Distribution of {column}"
        )

    return charts


def create_category_charts(df, categorical_columns):
    """
    Create a bar chart showing the top 10
    categories for every categorical column.
    """

    charts = {}

    for column in categorical_columns:

        counts = df[column].value_counts().head(10)

        charts[column] = px.bar(
            x=counts.index,
            y=counts.values,
            title=f"Top {column} categories"
        )

    return charts


def create_correlation_heatmap(df, numeric_columns):
    """
    Create a correlation heatmap for numeric columns.
    """

    if len(numeric_columns) < 2:
        return None

    correlation = df[numeric_columns].corr()

    return px.imshow(
        correlation,
        text_auto=True,
        title="Correlation Matrix"
    )