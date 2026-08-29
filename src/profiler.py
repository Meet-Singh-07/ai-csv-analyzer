import pandas as pd


def detect_date_columns(df):
    """
    Detect columns that contain date-like values.

    A column is considered a date column if at least
    80% of its non-null values can be converted to dates.
    """

    date_columns = []

    for column in df.columns:

        # Numeric columns should not be treated as dates
        if pd.api.types.is_numeric_dtype(df[column]):
            continue

        # Try converting the column to datetime
        converted = pd.to_datetime(
            df[column],
            errors="coerce"
        )

        # Number of non-null original values
        non_null_values = df[column].notna().sum()

        if non_null_values == 0:
            continue

        # Number of values successfully converted
        successful_conversions = converted.notna().sum()

        conversion_rate = (
            successful_conversions / non_null_values
        )

        # At least 80% must look like dates
        if conversion_rate >= 0.80:
            date_columns.append(column)

    return date_columns


def profile_dataframe(df):

    # -------------------------
    # Numeric columns
    # -------------------------

    numeric_columns = (
        df.select_dtypes(include="number")
        .columns
        .tolist()
    )


    # -------------------------
    # Date columns
    # -------------------------

    date_columns = detect_date_columns(df)


    # -------------------------
    # Categorical columns
    # -------------------------

    categorical_columns = [
        column
        for column in df.columns
        if column not in numeric_columns
        and column not in date_columns
    ]


    # -------------------------
    # Missing values
    # -------------------------

    missing_counts = (
        df.isnull()
        .sum()
        .astype(int)
        .to_dict()
    )


    missing_percentages = (
        df.isnull()
        .sum()
        .div(len(df))
        .mul(100)
        .to_dict()
    )


    # -------------------------
    # Duplicate rows
    # -------------------------

    duplicate_rows = int(
        df.duplicated().sum()
    )


    # -------------------------
    # Final profile
    # -------------------------

    profile = {

        "rows": df.shape[0],

        "columns": df.shape[1],

        "numeric_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "date_columns": date_columns,

        "missing_counts": missing_counts,

        "missing_percentages": missing_percentages,

        "duplicate_rows": duplicate_rows
    }


    return profile