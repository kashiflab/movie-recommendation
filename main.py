"""
main.py
-------
Entry point for the movie recommendation system using KNN.
"""

from src.data_loader import load_data
from src.recommender import MovieRecommender


def main():
    # Step 1: Load data
    ratings, movies = load_data()

    # Step 2: Initialize recommender
    recommender = MovieRecommender(ratings, movies)

    # Step 3: Train model
    recommender.train(k=10)

    # Step 4: Example recommendation
    movie_id = 1  # Example movieId
    recommendations = recommender.recommend_movies(movie_id, n=5)

    print("\nTop 5 similar movies:")
    print(recommendations)


if __name__ == "__main__":
    main()
