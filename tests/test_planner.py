import pandas as pd

from src.profiler import (
    profile_dataframe,
    create_llm_metadata
)

from src.planner import create_analysis_plan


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


# ==================================================
# CREATE METADATA
# ==================================================

metadata = create_llm_metadata(
    df,
    profile
)


print("\n==============================")
print("DATASET METADATA")
print("==============================")

print(metadata)


# ==================================================
# GEMINI PLANNER
# ==================================================

print("\n==============================")
print("ASKING GEMINI FOR PLAN")
print("==============================")


plan = create_analysis_plan(
    metadata
)


# ==================================================
# DISPLAY PLAN
# ==================================================

print("\n==============================")
print("ANALYSIS PLAN")
print("==============================")


print(plan)