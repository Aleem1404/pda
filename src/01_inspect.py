"""
Stage 1 - Initial inspection.

Purpose: establish shape, dtypes, memory footprint, and an initial view of
missingness. All findings documented here feed the "Data description"
section of the report.
"""
# %% Imports
import pandas as pd
from utils import DATA_RAW, FIGURES

# %% Load the raw CSV
#    low_memory=False avoids dtype-guessing warnings across the 120k+ rows.
df = pd.read_csv(DATA_RAW / "games.csv", low_memory=False)
print(f"Shape            : {df.shape}")
print(f"Memory (deep)    : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# %% Column list and dtypes
#    Flag anything pandas guessed as `object` that is actually a list
#    (genres, categories, supported_languages, tags) - these need
#    dedicated parsing in Stage 5.
print("\nDtypes:")
print(df.dtypes)

print("\nColumns:")
print(df.columns.tolist())

# %% First rows
print("\nHead:")
print(df.head(3).to_string())

# %% Summary statistics for numeric columns
#    Large ranges / very different scales here motivate the
#    StandardScaler step used before PCA and K-Means in Stages 7-8.
print("\nNumeric summary:")
print(df.describe().T)

# %% Explicit NaN counts per column
#    Note: this only captures EXPLICIT missingness. Many columns in
#    this dataset use the value 0 to mean "missing" - that is handled
#    in Stage 2.
print("\nNaN counts (top 20):")
print(df.isna().sum().sort_values(ascending=False).head(20))

# %% Save a small summary file for the report
summary_path = FIGURES / "01_inspection_summary.txt"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(f"Shape: {df.shape}\n")
    f.write(f"Memory (deep): {df.memory_usage(deep=True).sum() / 1e6:.1f} MB\n\n")
    f.write("Dtypes:\n")
    f.write(df.dtypes.to_string())
    f.write("\n\nNaN counts (top 20):\n")
    f.write(df.isna().sum().sort_values(ascending=False).head(20).to_string())
print(f"\nSummary written to {summary_path}")
