import pandas as pd
import numpy as np


# ==================================================
# BASIC TYPE DETECTION
# ==================================================

def detect_column_types(df):

    numeric_columns = []
    categorical_columns = []
    date_columns = []
    year_columns = []
    text_columns = []
    measurement_columns = []

    for column in df.columns:

        series = df[column]

        # ------------------------------------------
        # Numeric columns
        # ------------------------------------------

        if pd.api.types.is_numeric_dtype(series):

            # Detect year-like numeric columns
            non_null = series.dropna()

            if not non_null.empty:

                if (
                    non_null.between(1900, 2100).mean()
                    >= 0.95
                    and non_null.nunique() <= 150
                ):
                    year_columns.append(column)

                else:
                    numeric_columns.append(column)

            continue


        # ------------------------------------------
        # String/object columns
        # ------------------------------------------

        if pd.api.types.is_object_dtype(series):

            non_null = (
                series
                .dropna()
                .astype(str)
                .str.strip()
            )

            if non_null.empty:
                categorical_columns.append(column)
                continue


            # --------------------------------------
            # Date detection
            # --------------------------------------

            converted = pd.to_datetime(
                non_null,
                errors="coerce"
            )

            date_ratio = converted.notna().mean()

            if date_ratio >= 0.90:

                date_columns.append(column)
                continue


            # --------------------------------------
            # Measurement detection
            # --------------------------------------

            numeric_part = pd.to_numeric(
                non_null.str.extract(
                    r"([-+]?\d*\.?\d+)"
                )[0],
                errors="coerce"
            )

            numeric_ratio = numeric_part.notna().mean()

            if numeric_ratio >= 0.90:

                measurement_columns.append(column)
                continue


            # --------------------------------------
            # Text vs categorical
            # --------------------------------------

            unique_ratio = (
                non_null.nunique()
                / len(non_null)
            )

            average_length = (
                non_null.str.len().mean()
            )

            if (
                average_length >= 50
                and unique_ratio >= 0.30
            ):
                text_columns.append(column)

            else:
                categorical_columns.append(column)


    return {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "date_columns": date_columns,
        "year_columns": year_columns,
        "text_columns": text_columns,
        "measurement_columns": measurement_columns
    }


# ==================================================
# COLUMN CHARACTERISTICS
# ==================================================

def detect_column_characteristics(df, profile):

    characteristics = {}

    total_rows = len(df)

    for column in df.columns:

        series = df[column]

        non_null = series.dropna()

        unique_count = series.nunique(
            dropna=True
        )

        unique_ratio = (
            unique_count / total_rows
            if total_rows > 0
            else 0
        )

        column_characteristics = []


        # ------------------------------------------
        # Identifier-like
        # ------------------------------------------

        if (
            unique_ratio >= 0.95
            and len(non_null) > 10
        ):
            column_characteristics.append(
                "identifier_like"
            )


        # ------------------------------------------
        # High cardinality
        # ------------------------------------------

        if unique_ratio >= 0.50:

            column_characteristics.append(
                "high_cardinality"
            )


        # ------------------------------------------
        # Low cardinality
        # ------------------------------------------

        if unique_count <= 20:

            column_characteristics.append(
                "low_cardinality"
            )


        # ------------------------------------------
        # Multi-value detection
        # ------------------------------------------

        if pd.api.types.is_object_dtype(series):

            string_values = (
                non_null
                .astype(str)
            )

            separator_ratio = (
                string_values
                .str.contains(
                    r",|;|\|",
                    regex=True
                )
                .mean()
            )

            if separator_ratio >= 0.30:

                column_characteristics.append(
                    "multi_value_like"
                )


        # ------------------------------------------
        # Long text
        # ------------------------------------------

        if pd.api.types.is_object_dtype(series):

            string_values = (
                non_null
                .astype(str)
            )

            if not string_values.empty:

                average_length = (
                    string_values
                    .str.len()
                    .mean()
                )

                if average_length >= 50:

                    column_characteristics.append(
                        "long_text"
                    )


        # ------------------------------------------
        # Store characteristics
        # ------------------------------------------

        characteristics[column] = {
            "unique_count": int(unique_count),
            "unique_ratio": round(
                unique_ratio,
                4
            ),
            "characteristics":
                column_characteristics
        }


    return characteristics


# ==================================================
# COMPLETE PROFILER
# ==================================================

def profile_dataframe(df):

    rows = len(df)

    columns = len(df.columns)


    # Detect basic types

    type_profile = detect_column_types(
        df
    )


    # Detect characteristics

    characteristics = detect_column_characteristics(
        df,
        type_profile
    )


    # Missing values

    missing_counts = (
        df.isna()
        .sum()
        .to_dict()
    )

    missing_percentages = (
        df.isna()
        .mean()
        .mul(100)
        .round(2)
        .to_dict()
    )


    # Duplicate rows

    duplicate_rows = int(
        df.duplicated().sum()
    )


    return {

        "rows": rows,

        "columns": columns,

        "numeric_columns":
            type_profile["numeric_columns"],

        "categorical_columns":
            type_profile["categorical_columns"],

        "date_columns":
            type_profile["date_columns"],

        "year_columns":
            type_profile["year_columns"],

        "text_columns":
            type_profile["text_columns"],

        "measurement_columns":
            type_profile["measurement_columns"],

        "column_characteristics":
            characteristics,

        "missing_counts":
            missing_counts,

        "missing_percentages":
            missing_percentages,

        "duplicate_rows":
            duplicate_rows
    }


# ==================================================
# LLM METADATA
# ==================================================

def create_llm_metadata(df, profile):

    columns = {}

    for column in df.columns:

        series = df[column]

        metadata = {

            "dtype":
                str(series.dtype),

            "missing_count":
                int(series.isna().sum()),

            "missing_percent":
                float(
                    round(
                        series.isna().mean() * 100,
                        2
                    )
                ),

            "unique_count":
                int(
                    series.nunique(
                        dropna=True
                    )
                ),

            "row_count":
                len(series)
        }


        # ------------------------------------------
        # Characteristics
        # ------------------------------------------

        metadata["characteristics"] = (
            profile[
                "column_characteristics"
            ][column]["characteristics"]
        )


        # ------------------------------------------
        # Cardinality
        # ------------------------------------------

        metadata["unique_ratio"] = (
            profile[
                "column_characteristics"
            ][column]["unique_ratio"]
        )


        # ------------------------------------------
        # Numeric information
        # ------------------------------------------

        if column in profile["numeric_columns"]:

            numeric_series = pd.to_numeric(
                series,
                errors="coerce"
            )

            clean = (
                numeric_series
                .dropna()
            )

            if not clean.empty:

                metadata.update({

                    "min":
                        float(clean.min()),

                    "max":
                        float(clean.max()),

                    "mean":
                        float(clean.mean())
                })


        # ------------------------------------------
        # Year information
        # ------------------------------------------

        if column in profile["year_columns"]:

            clean = (
                pd.to_numeric(
                    series,
                    errors="coerce"
                )
                .dropna()
            )

            if not clean.empty:

                metadata.update({

                    "min_year":
                        int(clean.min()),

                    "max_year":
                        int(clean.max())
                })


        # ------------------------------------------
        # Text information
        # ------------------------------------------

        if (
            column in profile["text_columns"]
            or column in profile["measurement_columns"]
        ):

            string_series = (
                series
                .dropna()
                .astype(str)
            )

            if not string_series.empty:

                metadata["average_length"] = float(
                    round(
                        string_series
                        .str.len()
                        .mean(),
                        2
                    )
                )


        columns[column] = metadata


    return {

        "row_count":
            len(df),

        "column_count":
            len(df.columns),

        "columns":
            columns
    }