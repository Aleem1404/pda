"""
Stage 6 - Bivariate analysis against classification and regression targets.

Outputs:
  - Boxplots of each numeric feature grouped by owner_class (classification)
  - Hexbin scatter of each numeric feature vs. sentiment_ratio (regression)
  - Correlation heatmap (log-transformed numeric + owners_mid)

Findings here justify:
  * feature selection choices in the modelling section
  * PCA / dimensionality reduction in Stage 7 (visible multicollinearity)
  * any features flagged as potential post-launch leakage
"""
# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils import DATA_INTERIM, FIGURES

# %% Load
df = pd.read_parquet(DATA_INTERIM / "featurised.parquet")

numeric_cols = [
    "price", "peak_ccu", "dlc_count", "achievements", "recommendations",
    "positive", "negative",
    "num_genres", "num_languages", "num_platforms",
    "days_since_release", "average_playtime_forever",
]

# %% Boxplots: numeric feature (log1p) by owner_class
fig, axes = plt.subplots(4, 3, figsize=(15, 16))
for ax, col in zip(axes.flat, numeric_cols):
    data = df[[col, "owner_class"]].copy()
    data[col] = np.log1p(data[col].clip(lower=0))
    sns.boxplot(
        data=data, x="owner_class", y=col, ax=ax,
        showfliers=False, color="steelblue",
    )
    ax.set_title(f"log1p({col}) by owner class")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig(FIGURES / "06_boxplots_by_class.png", dpi=120)
plt.close()

# %% Correlation heatmap (log-transformed)
corr_df = df[numeric_cols].apply(lambda x: np.log1p(x.clip(lower=0)))
corr_df["owners_mid_log"] = np.log1p(df["owners_mid"])
corr = corr_df.corr()

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, ax=ax, vmin=-1, vmax=1,
)
ax.set_title("Correlation heatmap (log1p features)")
plt.tight_layout()
plt.savefig(FIGURES / "06_correlation_heatmap.png", dpi=120)
plt.close()

# Persist correlation table for the report
corr.to_csv(FIGURES / "06_correlation_matrix.csv")

# Report high-correlation pairs (|r| > 0.7) - potential multicollinearity
high_corr = (
    corr.abs().where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    .stack().sort_values(ascending=False)
)
high_corr = high_corr[high_corr > 0.7]
print("\nHigh-correlation pairs (|r| > 0.7):")
print(high_corr)

# %% Hexbin scatter vs. regression target
reg_df = df.dropna(subset=["sentiment_ratio"])
print(f"\nRegression subset size: {len(reg_df):,}")

fig, axes = plt.subplots(3, 4, figsize=(16, 11))
for ax, col in zip(axes.flat, numeric_cols):
    x = np.log1p(reg_df[col].clip(lower=0))
    hb = ax.hexbin(x, reg_df["sentiment_ratio"],
                   gridsize=30, cmap="viridis", mincnt=1)
    ax.set_xlabel(f"log1p({col})")
    ax.set_ylabel("sentiment_ratio")
plt.tight_layout()
plt.savefig(FIGURES / "06_scatter_vs_sentiment.png", dpi=120)
plt.close()

# %% Correlations with regression target
reg_corr = pd.Series({
    col: np.log1p(reg_df[col].clip(lower=0)).corr(reg_df["sentiment_ratio"])
    for col in numeric_cols
}).sort_values(key=abs, ascending=False)
print("\nCorrelation with sentiment_ratio:")
print(reg_corr)
reg_corr.to_csv(FIGURES / "06_sentiment_correlations.csv")

print(f"\nFigures written to {FIGURES}")
