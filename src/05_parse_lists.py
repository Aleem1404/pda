"""
Stage 5 - Parse list-type columns into modelling features.

CSV stores list fields as comma-separated strings. We:
  1. Parse each list column into a Python list.
  2. Derive cardinality features (num_genres, num_languages, num_platforms).
  3. Multi-hot encode the top-N most frequent genres and categories.
     Top-N is chosen empirically by cumulative coverage; default N=15.
"""
# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from utils import DATA_INTERIM, FIGURES

TOP_N_GENRES = 15
TOP_N_CATEGORIES = 15

# %% Load
df = pd.read_parquet(DATA_INTERIM / "with_targets.parquet")
print(f"Loaded: {df.shape}")

# %% Safe list splitter
def safe_split(x):
    if pd.isna(x) or x == "":
        return []
    return [s.strip() for s in str(x).split(",") if s.strip()]

list_cols = ["genres", "categories", "supported_languages",
             "tags", "developers", "publishers"]
for col in list_cols:
    if col in df.columns:
        df[col + "_list"] = df[col].map(safe_split)

# %% Cardinality features
df["num_genres"]    = df["genres_list"].str.len()
df["num_languages"] = df["supported_languages_list"].str.len()
df["num_platforms"] = df[["windows", "mac", "linux"]].sum(axis=1)
df["num_categories"] = df["categories_list"].str.len()
df["num_developers"] = df["developers_list"].str.len()

# %% Genre coverage plot - motivates top-N choice
genre_counts = Counter(g for gs in df["genres_list"] for g in gs)
genre_series = pd.Series(genre_counts).sort_values(ascending=False)
total_occurrences = genre_series.sum()

cum_coverage = genre_series.cumsum() / total_occurrences
fig, ax = plt.subplots(figsize=(10, 4))
cum_coverage.head(30).plot(ax=ax, marker="o", color="steelblue")
ax.axhline(0.95, color="r", linestyle="--", label="95% coverage")
ax.axvline(TOP_N_GENRES - 1, color="g", linestyle="--",
           label=f"Top-{TOP_N_GENRES} cutoff")
ax.set_title("Cumulative genre coverage vs. top-N")
ax.set_ylabel("Cumulative share of genre occurrences")
plt.xticks(rotation=45, ha="right")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES / "05_genre_coverage.png", dpi=120)
plt.close()

top_genres = genre_series.head(TOP_N_GENRES).index.tolist()
print(f"\nTop {TOP_N_GENRES} genres (coverage: "
      f"{cum_coverage.iloc[TOP_N_GENRES - 1] * 100:.1f}%):")
print(top_genres)

# Multi-hot encode
for g in top_genres:
    safe = g.replace(" ", "_").replace("-", "_").replace("&", "and")
    df[f"genre_{safe}"] = df["genres_list"].map(lambda gs, g=g: int(g in gs))

# %% Same for categories
cat_counts = Counter(c for cs in df["categories_list"] for c in cs)
cat_series = pd.Series(cat_counts).sort_values(ascending=False)
top_cats = cat_series.head(TOP_N_CATEGORIES).index.tolist()
print(f"\nTop {TOP_N_CATEGORIES} categories: {top_cats}")
for c in top_cats:
    safe = (c.replace(" ", "_").replace("-", "_")
            .replace("&", "and").replace("/", "_"))
    df[f"cat_{safe}"] = df["categories_list"].map(lambda cs, c=c: int(c in cs))

# %% Quick plot of top genres and categories
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
genre_series.head(15).plot(kind="barh", ax=axes[0], color="steelblue")
axes[0].set_title("Top 15 genres (frequency)")
axes[0].invert_yaxis()
cat_series.head(15).plot(kind="barh", ax=axes[1], color="seagreen")
axes[1].set_title("Top 15 categories (frequency)")
axes[1].invert_yaxis()
plt.tight_layout()
plt.savefig(FIGURES / "05_top_lists.png", dpi=120)
plt.close()

# %% Save
out = DATA_INTERIM / "featurised.parquet"
df.to_parquet(out, index=False)
print(f"\nSaved -> {out}")
print(f"Final shape: {df.shape}")
print(f"Added {TOP_N_GENRES + TOP_N_CATEGORIES} multi-hot columns "
      f"+ 5 cardinality features.")
