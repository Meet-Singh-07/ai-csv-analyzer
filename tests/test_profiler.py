import pandas as pd

from src.profiler import (
    profile_dataframe,
    create_llm_metadata
)


# ==================================================
# LOAD DATASET
# ==================================================

df = pd.read_csv(
    "netflix_titles.csv"
)


# ==================================================
# PROFILE
# ==================================================

profile = profile_dataframe(
    df
)


print("\n==============================")
print("PROFILE")
print("==============================")


print("\nNumeric:")
print(
    profile["numeric_columns"]
)


print("\nCategorical:")
print(
    profile["categorical_columns"]
)


print("\nDate:")
print(
    profile["date_columns"]
)


print("\nYear:")
print(
    profile["year_columns"]
)


print("\nText:")
print(
    profile["text_columns"]
)


print("\nMeasurement:")
print(
    profile["measurement_columns"]
)


print("\nCharacteristics:")

for column, info in profile[
    "column_characteristics"
].items():

    print(
        f"{column}: "
        f"{info}"
    )


# ==================================================
# LLM METADATA
# ==================================================

metadata = create_llm_metadata(
    df,
    profile
)


print("\n==============================")
print("LLM METADATA")
print("==============================")


print(metadata)