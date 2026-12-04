"""
Generate a realistic user-item interaction dataset (`data/interactions.csv`)
for collaborative filtering and matrix factorization recommendation testing.
"""

from pathlib import Path
import random
from typing import List, Tuple

import pandas as pd

OUTPUT_PATH = Path(__file__).resolve().parent / "interactions.csv"

CATALOG: List[Tuple[str, str, str]] = [
    ("M01", "Inception", "Sci-Fi"),
    ("M02", "Interstellar", "Sci-Fi"),
    ("M03", "The Matrix", "Sci-Fi"),
    ("M04", "Arrival", "Sci-Fi"),
    ("M05", "Blade Runner 2049", "Sci-Fi"),
    ("M06", "The Dark Knight", "Action"),
    ("M07", "Mad Max: Fury Road", "Action"),
    ("M08", "John Wick", "Action"),
    ("M09", "Gladiator", "Action"),
    ("M10", "Top Gun: Maverick", "Action"),
    ("M11", "The Shawshank Redemption", "Drama"),
    ("M12", "Forrest Gump", "Drama"),
    ("M13", "The Social Network", "Drama"),
    ("M14", "Whiplash", "Drama"),
    ("M15", "Parasite", "Drama"),
    ("M16", "Toy Story", "Animation"),
    ("M17", "Spider-Man: Into the Spider-Verse", "Animation"),
    ("M18", "Spirited Away", "Animation"),
    ("M19", "WALL-E", "Animation"),
    ("M20", "Coco", "Animation"),
    ("M21", "Knives Out", "Mystery"),
    ("M22", "Gone Girl", "Mystery"),
    ("M23", "Shutter Island", "Mystery"),
    ("M24", "Se7en", "Mystery"),
    ("M25", "The Prestige", "Mystery"),
]

GENRES = ["Sci-Fi", "Action", "Drama", "Animation", "Mystery"]


def generate_interactions(
    output_path: Path = OUTPUT_PATH, num_users: int = 40, seed: int = 42
) -> pd.DataFrame:
    """Create synthetic user ratings with genre preferences so CF finds real structure."""
    rng = random.Random(seed)
    rows = []

    for u_idx in range(1, num_users + 1):
        user_id = f"U{u_idx:03d}"
        fav_genre = GENRES[(u_idx - 1) % len(GENRES)]
        n_ratings = rng.randint(10, 16)
        chosen_items = rng.sample(CATALOG, n_ratings)

        for item_id, title, genre in chosen_items:
            if genre == fav_genre:
                rating = rng.choices([4, 5], weights=[0.35, 0.65])[0]
            else:
                rating = rng.choices([1, 2, 3, 4, 5], weights=[0.1, 0.2, 0.35, 0.25, 0.1])[0]

            rows.append(
                {
                    "user_id": user_id,
                    "item_id": item_id,
                    "title": title,
                    "genre": genre,
                    "rating": float(rating),
                }
            )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    df = generate_interactions()
    print(f"Generated {len(df)} user-item interactions -> {OUTPUT_PATH}")
    print(f"Users: {df['user_id'].nunique()} | Items: {df['item_id'].nunique()}")
