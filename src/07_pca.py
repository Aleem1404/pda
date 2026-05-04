"""
Stage 7 - PCA (first unsupervised method, for B-grade rubric).

PCA is applied to the standardised, log-transformed feature matrix to:
  * quantify dimensionality / redundancy  (scree plot)
  * visualise class separability           (PC1 vs PC2 scatter)
  * identify latent factors                (loadings table)

StandardScaler is essential here - PCA is scale-sensitive, and features
span wildly different ranges.
"""
# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from utils import DATA_INTERIM, FIGURES, LOG_CANDIDATES

# %% Load
df = pd.read_parquet(DATA_INTERIM / "featurised.parquet")

# %% Build feature matrix
base_numeric = [
    "price", "peak_ccu", "dlc_count", "achievements", "recommendations",
    "positive", "negative",
    "num_genres", "num_languages", "num_platforms", "num_categories",
    "days_since_release", "average_playtime_forever",
    "has_metacritic", "has_user_score", "has_playtime",
]
multi_hot = [c for c in df.columns if c.startswith("genre_") or c.startswith("cat_")]
feature_cols = base_numeric + multi_hot
print(f"Feature matrix width: {len(feature_cols)}")

X = df[feature_cols].copy()
for c in LOG_CANDIDATES:
    if c in X.columns:
        X[c] = np.log1p(X[c].clip(lower=0))
X = X.fillna(0)

y = df["owner_class"]

# %% Scale
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

# %% Full PCA for scree
pca_full = PCA().fit(Xs)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n80 = int(np.argmax(cum_var >= 0.80) + 1)
n95 = int(np.argmax(cum_var >= 0.95) + 1)
print(f"\nComponents for 80% variance: {n80}")
print(f"Components for 95% variance: {n95}")
print(f"Total features: {len(feature_cols)}  "
      f"=> dimensionality reduction factor "
      f"{len(feature_cols) / n80:.1f}x at 80%")

# %% Scree + 2D projection side by side
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(range(1, len(cum_var) + 1), cum_var, marker="o",
             color="steelblue")
axes[0].axhline(0.8, color="r", linestyle="--", label="80% variance")
axes[0].axhline(0.95, color="orange", linestyle="--", label="95% variance")
axes[0].axvline(n80, color="g", linestyle=":", label=f"n={n80} (80%)")
axes[0].set_xlabel("Number of components")
axes[0].set_ylabel("Cumulative explained variance")
axes[0].set_title("Scree plot")
axes[0].legend()
axes[0].grid(alpha=0.3)

pca2 = PCA(n_components=2).fit_transform(Xs)
colours = {"Low": "#4C72B0", "Medium": "#55A868",
           "High": "#C44E52", "Very High": "#8172B2"}
for cls in y.cat.categories:
    m = (y == cls).values
    axes[1].scatter(pca2[m, 0], pca2[m, 1],
                    s=2, alpha=0.3, label=cls,
                    color=colours.get(cls))
axes[1].set_xlabel(f"PC1 ({pca_full.explained_variance_ratio_[0] * 100:.1f}%)")
axes[1].set_ylabel(f"PC2 ({pca_full.explained_variance_ratio_[1] * 100:.1f}%)")
axes[1].set_title("PCA projection coloured by owner class")
axes[1].legend(markerscale=4, loc="best")
plt.tight_layout()
plt.savefig(FIGURES / "07_pca.png", dpi=120)
plt.close()

# %% Loadings - which features drive each PC?
loadings = pd.DataFrame(
    pca_full.components_[:5].T,
    columns=[f"PC{i+1}" for i in range(5)],
    index=feature_cols,
)
loadings.to_csv(FIGURES / "07_pca_loadings.csv")

print("\nTop features by |PC1|:")
print(loadings.reindex(loadings["PC1"].abs().sort_values(ascending=False).index).head(10))
print("\nTop features by |PC2|:")
print(loadings.reindex(loadings["PC2"].abs().sort_values(ascending=False).index).head(10))

# %% Save scaled matrix + chosen n_components for Stage 8
np.save(DATA_INTERIM / "Xs_scaled.npy", Xs)
pd.Series(feature_cols).to_csv(DATA_INTERIM / "feature_cols.csv", index=False)
with open(DATA_INTERIM / "pca_n80.txt", "w") as f:
    f.write(str(n80))

print(f"\nSaved scaled matrix and feature list to {DATA_INTERIM}")
