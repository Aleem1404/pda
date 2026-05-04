"""
Stage 2 - Cleaning and sentinel-zero handling.

This is the most important cleaning step for this dataset. Several
numeric columns use 0 to mean "not recorded" rather than a true zero.
Treating them as real zeros would corrupt every downstream analysis.

Per-column rule:
  - >90% zeros  -> drop as continuous feature, keep binary `has_X` flag
  - 30-90% zeros -> keep as-is, add binary `has_X` flag
  - <30% zeros  -> replace 0 with NaN, impute downstream

These thresholds are starting points; adjust after inspecting the
printed sentinel_report and document the change in the report.
"""
# %% Imports
import pandas as pd
import numpy as np
from utils import DATA_RAW, DATA_INTERIM, FIGURES, SENTINEL_ZERO_COLS

# %% Load
df = pd.read_csv(DATA_RAW / "games.csv", low_memory=False)
print(f"Loaded: {df.shape}")

# %% Sentinel-zero audit
sentinel_report = pd.DataFrame({
    "zero_count": [(df[c] == 0).sum() for c in SENTINEL_ZERO_COLS],
    "zero_pct":   [(df[c] == 0).mean() * 100 for c in SENTINEL_ZERO_COLS],
}, index=SENTINEL_ZERO_COLS).sort_values("zero_pct", ascending=False)
print("\nSentinel-zero report:")
print(sentinel_report)
sentinel_report.to_csv(FIGURES / "02_sentinel_zero_report.csv")

# %% Presence flags for very-high-sentinel columns
#    Presence of a Metacritic / user score is ITSELF a success signal:
#    Steam only surfaces these for games with enough traction.
df["has_metacritic"] = (df["metacritic_score"] > 0).astype(int)
df["has_user_score"] = (df["user_score"] > 0).astype(int)
df["has_playtime"]   = (df["average_playtime_forever"] > 0).astype(int)

# %% Drop rows representing games that were never meaningfully played
#    (no recorded playtime AND no reviews). These contribute no
#    target signal for either classification or regression.
before = len(df)
df = df[~((df["average_playtime_forever"] == 0) &
          ((df["positive"] + df["negative"]) == 0))]
print(f"\nDropped {before - len(df)} never-played games "
      f"({(before - len(df)) / before * 100:.1f}%)")

# %% Drop non-predictive / leakage-prone / very-high-cardinality columns
drop_cols = [
    "appID",                    # unique id, no signal
    "detailed_description",     # free text, would need NLP
    "short_description",        # free text
    "reviews",                  # post-launch text
    "header_image",             # URL
    "website", "support_url", "support_email",
    "metacritic_url",           # URL, captured by has_metacritic flag
    "score_rank",               # >99% missing
    "notes",
    "screenshots", "movies", "packages",
    "full_audio_languages",     # largely redundant with supported_languages
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
print(f"\nAfter column drops: {df.shape}")

# %% Parse release_date -> days_since_release
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
# Use dataset-max date as reference to avoid "now drift" issues on re-runs
reference_date = df["release_date"].max()
df["days_since_release"] = (reference_date - df["release_date"]).dt.days

# Drop the handful of unparseable dates
before = len(df)
df = df.dropna(subset=["release_date"])
print(f"Dropped {before - len(df)} rows with unparseable release_date")

# %% Save interim output
out = DATA_INTERIM / "cleaned.parquet"
df.to_parquet(out, index=False)
print(f"\nSaved cleaned data -> {out}")
print(f"Final shape: {df.shape}")
