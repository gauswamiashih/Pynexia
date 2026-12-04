# Project 1: Recommendation System

A collaborative-filtering and matrix-factorization recommendation engine that analyzes user-item rating histories and generates ranked Top-N personalized recommendations.

## Techniques Implemented
- **User-Based Collaborative Filtering:** Finds similar users via cosine similarity on the user-item rating matrix.
- **Item-Based Collaborative Filtering:** Computes item-to-item cosine similarity to score unseen items from a user's past preferences.
- **Matrix Factorization (`TruncatedSVD`):** Learns latent user/item factors and reports reconstruction RMSE on observed ratings.

## How to Run

```powershell
cd week3-recommendation-system
pip install -r requirements.txt

# Generate sample dataset (optional, auto-generated if missing)
python data/generate_ratings.py

# Run all 3 recommendation methods for user U001
python recommender.py --user U001 --method all --top-n 5
```

## Demo Preview

![Recommendation System Demo](./demo.png)
