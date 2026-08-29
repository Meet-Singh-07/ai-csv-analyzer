def check_data_quality(df, profile):

    # -------------------------
    # High missing values
    # -------------------------

    high_missing_columns = {}

    for column, percentage in profile["missing_percentages"].items():

        if percentage >= 30:
            high_missing_columns[column] = percentage

    # -------------------------
    # Duplicate rows
    # -------------------------

    duplicate_rows = profile["duplicate_rows"]

    # -------------------------
    # Numeric outliers
    # -------------------------

    outliers = {}

    for column in profile["numeric_columns"]:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = (
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ).sum()

        if outlier_count > 0:
            outliers[column] = outlier_count

    # -------------------------
    # Final quality result
    # -------------------------

    quality = {
        "high_missing_columns": high_missing_columns,
        "duplicate_rows": duplicate_rows,
        "outliers": outliers
    }

    return quality