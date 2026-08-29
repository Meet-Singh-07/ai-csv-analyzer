import pandas as pd

from src.profiler import profile_dataframe

from src.eda import (
    get_numeric_summary,
    get_categorical_summary,
    get_correlation,
    create_histograms,
    create_category_charts,
    create_correlation_heatmap
)
from src.eda import (
    get_numeric_summary,
    get_categorical_summary,
    get_correlation,
    create_histograms,
    create_category_charts,
    create_correlation_heatmap,
    create_trend_charts
)

# Load dataset
# df = pd.read_csv("messy_students.csv")
df = pd.read_csv("sales_test.csv")


# Get information about the dataset
profile = profile_dataframe(df)

numeric_columns = profile["numeric_columns"]
categorical_columns = profile["categorical_columns"]


# -------------------------
# Numeric statistics
# -------------------------

numeric_summary = get_numeric_summary(
    df,
    numeric_columns
)

print("\nNUMERIC SUMMARY")
print(numeric_summary)


# -------------------------
# Categorical statistics
# -------------------------

categorical_summary = get_categorical_summary(
    df,
    categorical_columns
)

print("\nCATEGORICAL SUMMARY")

for column, summary in categorical_summary.items():

    print(f"\n{column}")
    print(summary)


# -------------------------
# Correlation
# -------------------------

correlation = get_correlation(
    df,
    numeric_columns
)

print("\nCORRELATION")
print(correlation)


# -------------------------
# Histograms
# -------------------------

histograms = create_histograms(
    df,
    numeric_columns
)

print("\nHISTOGRAMS CREATED")
print(list(histograms.keys()))


# -------------------------
# Category charts
# -------------------------

category_charts = create_category_charts(
    df,
    categorical_columns
)

print("\nCATEGORY CHARTS CREATED")
print(list(category_charts.keys()))


# -------------------------
# Correlation heatmap
# -------------------------

heatmap = create_correlation_heatmap(
    df,
    numeric_columns
)

print("\nCORRELATION HEATMAP CREATED")
print(heatmap is not None)

trend_charts = create_trend_charts(
    df,
    profile["date_columns"],
    profile["numeric_columns"]
)

print("\nTREND CHARTS")

print(list(trend_charts.keys()))