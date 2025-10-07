"""
recommender.py
---------------
Collaborative Filtering Recommender using KNN (cosine similarity).
No C++ build tools required.
"""

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
import sys


class MovieRecommender:
    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        """
        Initialize recommender with ratings and movies data.
        """
        self.ratings = ratings
        self.movies = movies
        self.model = None
        self.movie_user_matrix = None
        self.movie_mapper = None
        self.movie_inverse_mapper = None

    def _normalize_columns(self):
        """Normalize DataFrame column names to avoid case/whitespace issues."""
        self.ratings.columns = [col.strip().lower() for col in self.ratings.columns]
        self.movies.columns = [col.strip().lower() for col in self.movies.columns]

    def train(self, k: int = 10):
        """
        Train the recommendation model using KNN on movie-user sparse matrix.
        """
        self._normalize_columns()

        # Validate expected columns exist
        required_cols = {"userid", "movieid", "rating"}
        if not required_cols.issubset(set(self.ratings.columns)):
            print(f"❌ Missing required columns: {required_cols - set(self.ratings.columns)}")
            sys.exit(1)

        print("🔄 Preparing sparse matrix (this may take a moment)...")

        # Encode user and movie IDs to continuous indices
        user_ids = self.ratings["userid"].astype("category").cat.codes
        movie_ids = self.ratings["movieid"].astype("category").cat.codes
        ratings = self.ratings["rating"].astype(float)

        # Build sparse movie-user matrix
        self.movie_user_matrix = csr_matrix(
            (ratings, (movie_ids, user_ids)), 
            shape=(len(self.ratings["movieid"].unique()), len(self.ratings["userid"].unique()))
        )

        # Mappers between index and IDs
        movie_categories = self.ratings["movieid"].astype("category")
        self.movie_mapper = {movie_id: i for i, movie_id in enumerate(movie_categories.cat.categories)}
        self.movie_inverse_mapper = {i: movie_id for i, movie_id in enumerate(movie_categories.cat.categories)}

        # Fit KNN model
        self.model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=k, n_jobs=-1)
        self.model.fit(self.movie_user_matrix)

        print(f"✅ Model trained with {self.movie_user_matrix.shape[0]} movies and {self.movie_user_matrix.shape[1]} users.")

    def recommend_movies(self, movie_id: int, n: int = 5):
        """Recommend top N movies similar to a given movie."""
        if self.model is None:
            raise Exception("Model not trained. Call train() before recommending.")

        if movie_id not in self.movie_mapper:
            raise ValueError(f"Movie ID {movie_id} not found in dataset.")

        movie_idx = self.movie_mapper[movie_id]

        distances, indices = self.model.kneighbors(
            self.movie_user_matrix[movie_idx], n_neighbors=n + 1
        )

        similar_indices = indices.flatten()[1:]
        similar_movie_ids = [self.movie_inverse_mapper[i] for i in similar_indices]

        recommendations = self.movies[self.movies["movieid"].isin(similar_movie_ids)]
        return recommendations[["movieid", "title"]]
