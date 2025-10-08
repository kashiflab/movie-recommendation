import pandas as pd
import kagglehub
import os

def load_data():
    print("📦 Downloading dataset from KaggleHub...")
    path = kagglehub.dataset_download("grouplens/movielens-20m-dataset")

    print(f"✅ Dataset downloaded to: {path}")

    # Identify actual CSV names
    files = os.listdir(path)
    print("📁 Files in dataset:", files)

    ratings_path = os.path.join(path, "rating.csv")
    movies_path = os.path.join(path, "movie.csv")

    # Load CSVs with headers explicitly
    ratings = pd.read_csv(ratings_path, header=0)
    movies = pd.read_csv(movies_path, header=0)

    print("✅ Ratings columns:", ratings.columns.tolist())
    print("✅ Movies columns:", movies.columns.tolist())

    # Validate expected columns
    required_cols = {"userId", "movieId", "rating"}
    if not required_cols.issubset(ratings.columns):
        raise ValueError(f"❌ Ratings file missing required columns: {required_cols - set(ratings.columns)}")

    return ratings, movies
