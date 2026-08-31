import pandas as pd


# ==================================================
# BASIC DATASET PROFILE
# ==================================================

def profile_dataframe(df):

    profile = {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_characteristics": {}
    }

    for column in df.columns:

        series = df[column]
        non_null = series.dropna()

        row_count = len(series)

        unique_count = int(
            series.nunique(dropna=True)
        )

        unique_ratio = (
            unique_count / row_count
            if row_count > 0
            else 0
        )

        missing_count = int(
            series.isna().sum()
        )

        missing_percent = (
            missing_count / row_count * 100
            if row_count > 0
            else 0
        )

        column_info = {
            "dtype": str(series.dtype),

            "missing_count":
                missing_count,

            "missing_percent":
                round(missing_percent, 2),

            "unique_count":
                unique_count,

            "unique_ratio":
                round(unique_ratio, 4)
        }

        # ==================================================
        # NUMERIC COLUMN EVIDENCE
        # ==================================================

        if pd.api.types.is_numeric_dtype(series):

            clean = pd.to_numeric(
                series,
                errors="coerce"
            ).dropna()

            if not clean.empty:

                column_info.update({
                    "min":
                        float(clean.min()),

                    "max":
                        float(clean.max()),

                    "mean":
                        float(clean.mean()),

                    "median":
                        float(clean.median()),

                    "std":
                        float(clean.std())
                        if len(clean) > 1
                        else 0.0
                })

        # ==================================================
        # STRING COLUMN EVIDENCE
        # ==================================================

        if pd.api.types.is_object_dtype(series):

            strings = (
                non_null
                .astype(str)
                .str.strip()
            )

            if not strings.empty:

                # ------------------------------------------
                # String length evidence
                # ------------------------------------------

                lengths = strings.str.len()

                column_info.update({
                    "average_length":
                        round(
                            float(lengths.mean()),
                            2
                        ),

                    "min_length":
                        int(lengths.min()),

                    "max_length":
                        int(lengths.max())
                })

                # ------------------------------------------
                # Full numeric parse
                # ------------------------------------------

                numeric_values = pd.to_numeric(
                    strings,
                    errors="coerce"
                )

                numeric_parse_ratio = (
                    numeric_values.notna().mean()
                )

                column_info[
                    "numeric_parse_ratio"
                ] = round(
                    float(numeric_parse_ratio),
                    4
                )

                # ------------------------------------------
                # Numeric component evidence
                #
                # Examples:
                # "90 min"     -> 90
                # "2 Seasons"  -> 2
                # "65 kg"      -> 65
                # ------------------------------------------

                numeric_components = pd.to_numeric(
                    strings.str.extract(
                        r"([-+]?\d*\.?\d+)"
                    )[0],
                    errors="coerce"
                )

                numeric_component_ratio = (
                    numeric_components.notna().mean()
                )

                column_info[
                    "numeric_component_ratio"
                ] = round(
                    float(numeric_component_ratio),
                    4
                )

                # ------------------------------------------
                # Date parse evidence
                # ------------------------------------------

                date_values = pd.to_datetime(
                    strings,
                    errors="coerce",
                    format="mixed"
                )

                date_parse_ratio = (
                    date_values.notna().mean()
                )

                column_info[
                    "date_parse_ratio"
                ] = round(
                    float(date_parse_ratio),
                    4
                )

                # ------------------------------------------
                # Separator evidence
                # ------------------------------------------

                separator_ratio = (
                    strings
                    .str.contains(
                        r";|\|",
                        regex=True
                    )
                    .mean()
                )

                column_info[
                    "separator_ratio"
                ] = round(
                    float(separator_ratio),
                    4
                )

                # ------------------------------------------
                # Comma evidence
                # ------------------------------------------

                comma_ratio = (
                    strings
                    .str.contains(",")
                    .mean()
                )

                column_info[
                    "comma_ratio"
                ] = round(
                    float(comma_ratio),
                    4
                )

        profile[
            "column_characteristics"
        ][column] = column_info

    return profile


# ==================================================
# LLM METADATA
# ==================================================

def create_llm_metadata(df, profile):

    return {
        "row_count":
            profile["rows"],

        "column_count":
            profile["columns"],

        "duplicate_rows":
            profile["duplicate_rows"],

        "columns":
            profile[
                "column_characteristics"
            ]
    }