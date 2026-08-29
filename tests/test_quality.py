import pandas as pd

from src.profiler import profile_dataframe
from src.quality import check_data_quality


df = pd.read_csv("messy_students.csv")

profile = profile_dataframe(df)

quality = check_data_quality(df, profile)

print("PROFILE")
print(profile)

print("\nQUALITY")
print(quality)