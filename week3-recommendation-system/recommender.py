"""
Personalized Recommendation System using Collaborative Filtering & Matrix Factorization.

Supports:
  1. User-Based Collaborative Filtering (cosine similarity between user rating profiles)
  2. Item-Based Collaborative Filtering (cosine similarity between item rating vectors)
  3. Matrix Factorization via TruncatedSVD (latent factor approximation)
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity

from data.generate_ratings import generate_interactions

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "interactions.csv"


def load_data(data_path: Path) -> pd.DataFrame:
    """Load interaction CSV, generating sample data automatically if missing."""
    if not data_path.exists():
        print(f"[Info] Dataset not found at '{data_path}'. Generating sample ratings...")
        return generate_interactions(output_path=data_path)
    return pd.read_csv(data_path)


def build_rating_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot interaction logs into a User x Item rating matrix (0 for unrated)."""
    return df.pivot_table(
        index="user_id", columns="item_id", values="rating", fill_value=0.0
    )


def recommend_user_based(
    matrix: pd.DataFrame, user_id: str, top_n: int = 5
) -> List[Tuple[str, float]]:
    """Recommend unseen items using User-Based Collaborative Filtering."""
    user_sim = cosine_similarity(matrix.values)
    sim_df = pd.DataFrame(user_sim, index=matrix.index, columns=matrix.index)

    target_ratings = matrix.loc[user_id]
    unseen_items = target_ratings[target_ratings == 0].index
    similarities = sim_df.loc[user_id].drop(index=user_id)

    scores: List[Tuple[str, float]] = []
    for item_id in unseen_items:
        item_ratings = matrix[item_id].drop(index=user_id)
        rated_mask = item_ratings > 0
        if not rated_mask.any():
            continue

        weights = similarities[rated_mask]
        ratings = item_ratings[rated_mask]
        denom = float(np.abs(weights).sum())
        pred = float(np.dot(weights, ratings) / denom) if denom > 0 else 0.0
        scores.append((item_id, round(pred, 3)))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


def recommend_item_based(
    matrix: pd.DataFrame, user_id: str, top_n: int = 5
) -> List[Tuple[str, float]]:
    """Recommend unseen items using Item-Based Collaborative Filtering."""
    item_sim = cosine_similarity(matrix.T.values)
    sim_df = pd.DataFrame(item_sim, index=matrix.columns, columns=matrix.columns)

    user_ratings = matrix.loc[user_id]
    seen_items = user_ratings[user_ratings > 0]
    unseen_items = user_ratings[user_ratings == 0].index

    scores: List[Tuple[str, float]] = []
    for item_id in unseen_items:
        sims = sim_df.loc[item_id, seen_items.index]
        denom = float(np.abs(sims).sum())
        pred = float(np.dot(sims, seen_items.values) / denom) if denom > 0 else 0.0
        scores.append((item_id, round(pred, 3)))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


def recommend_svd(
    matrix: pd.DataFrame, user_id: str, top_n: int = 5, n_components: int = 8
) -> Tuple[List[Tuple[str, float]], float]:
    """
    Recommend unseen items using TruncatedSVD Matrix Factorization.
    Returns (top_recommendations, reconstruction_rmse_on_observed_ratings).
    """
    k = min(n_components, min(matrix.shape) - 1)
    svd = TruncatedSVD(n_components=max(2, k), random_state=42)
    user_factors = svd.fit_transform(matrix.values)
    reconstructed = np.dot(user_factors, svd.components_)

    # Compute reconstruction RMSE on observed (non-zero) ratings
    mask = matrix.values > 0
    rmse = float(root_mean_squared_error(matrix.values[mask], reconstructed[mask]))

    user_idx = matrix.index.get_loc(user_id)
    user_preds = pd.Series(reconstructed[user_idx], index=matrix.columns)
    unseen_items = matrix.loc[user_id][matrix.loc[user_id] == 0].index

    ranked = [
        (item_id, round(float(np.clip(user_preds[item_id], 1.0, 5.0)), 3))
        for item_id in unseen_items
    ]
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked[:top_n], round(rmse, 4)


def print_recommendations(
    df: pd.DataFrame, user_id: str, method: str, top_n: int
) -> None:
    """Display user history and ranked Top-N recommendations."""
    matrix = build_rating_matrix(df)
    if user_id not in matrix.index:
        raise ValueError(
            f"User '{user_id}' not found. Available sample IDs: {list(matrix.index[:5])}"
        )

    item_meta = df[["item_id", "title", "genre"]].drop_duplicates().set_index("item_id")

    print(f"\n=== Active User: {user_id} ===")
    history = df[df["user_id"] == user_id].sort_values("rating", ascending=False)
    print("Top Rated History:")
    for _, row in history.head(5).iterrows():
        print(f"  - {row['title']} ({row['genre']}): {row['rating']:.1f}/5")

    if method == "user":
        recs = recommend_user_based(matrix, user_id, top_n)
        label = "User-Based Collaborative Filtering"
    elif method == "item":
        recs = recommend_item_based(matrix, user_id, top_n)
        label = "Item-Based Collaborative Filtering"
    else:
        recs, rmse = recommend_svd(matrix, user_id, top_n)
        label = f"Matrix Factorization (TruncatedSVD, Observed RMSE={rmse:.4f})"

    print(f"\nTop-{top_n} Recommendations [{label}]:")
    for rank, (item_id, score) in enumerate(recs, start=1):
        meta = item_meta.loc[item_id]
        print(f"  {rank}. {meta['title']} ({meta['genre']}) — Predicted Score: {score:.2f}/5")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the recommendation engine."""
    parser = argparse.ArgumentParser(
        description="Personalized Recommendation System (CF & Matrix Factorization)."
    )
    parser.add_argument("--user", type=str, default="U001", help="Target user ID (default: U001).")
    parser.add_argument(
        "--method",
        choices=("user", "item", "svd", "all"),
        default="all",
        help="Recommendation algorithm to run (default: all).",
    )
    parser.add_argument("--top-n", type=int, default=5, help="Number of items to recommend.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV.")
    return parser.parse_args()


def main() -> None:
    """Entry point for the Recommendation System."""
    args = parse_args()
    df = load_data(args.data)

    methods = ("user", "item", "svd") if args.method == "all" else (args.method,)
    for m in methods:
        print_recommendations(df, args.user, m, args.top_n)


if __name__ == "__main__":
    main()
