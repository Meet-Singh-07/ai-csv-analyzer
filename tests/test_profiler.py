import pandas as pd

from src.profiler import profile_dataframe


df = pd.DataFrame({
    "date": [
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
        "2026-01-04",
        "2026-01-05"
    ],

    "sales": [
        100,
        150,
        200,
        180,
        250
    ],

    "city": [
        "Delhi",
        "Mumbai",
        "Delhi",
        "Pune",
        "Mumbai"
    ]
})


profile = profile_dataframe(df)

print("\nDATE COLUMNS")
print(profile["date_columns"])

print("\nNUMERIC COLUMNS")
print(profile["numeric_columns"])

print("\nCATEGORICAL COLUMNS")
print(profile["categorical_columns"])