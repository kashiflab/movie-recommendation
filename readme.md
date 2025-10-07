# 🎬 Movie Recommendation System (KNN-Based)

A simple **Collaborative Filtering Movie Recommender System** built using **Python**, **pandas**, **scikit-learn**, and **sparse matrices (CSR)** — without requiring any C++ build tools or heavy dependencies like LightFM or TensorFlow.

---

## 🚀 Overview

This project demonstrates how to build a **memory-efficient, collaborative filtering-based recommender** using the [MovieLens Dataset](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset).

It uses **K-Nearest Neighbors (KNN)** with **cosine similarity** to recommend movies similar to a given title.

---

## 🧠 Features

✅ Loads dataset directly from **KaggleHub**  
✅ Uses **sparse matrices (CSR)** for efficiency (no 27GB memory issue!)  
✅ Fully implemented in **pure Python** (no C++ build tools needed)  
✅ Easy-to-understand modular structure  
✅ Recommends top N similar movies  

---

## 🗂️ Project Structure

```

movie-recommendation/
│
├── main.py                  # Entry point of the app
├── requirements.txt         # Project dependencies
│
└── src/
├── data_loader.py       # Handles dataset loading from KaggleHub
├── recommender.py       # Core recommendation logic using KNN
└── **init**.py

````

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/kashiflab/movie-recommendation.git
cd movie-recommendation
````

### 2. Create and activate a virtual environment

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# or
source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Dependencies

| Package        | Purpose                          |
| -------------- | -------------------------------- |
| `pandas`       | Data manipulation                |
| `scikit-learn` | NearestNeighbors model           |
| `scipy`        | Sparse matrix representation     |
| `kagglehub`    | Load datasets from Kaggle easily |

---

## 📊 Dataset

This project uses the **MovieLens 20M Dataset** from Kaggle:

* **movies.csv** → `movieId`, `title`, `genres`
* **ratings.csv** → `userId`, `movieId`, `rating`, `timestamp`

If KaggleHub cannot load the dataset, the program will display a clear error message and exit (no fallback to local CSVs).

---

## ▶️ Usage

Run the recommender system:

```bash
python main.py
```

Example workflow:

1. Load `movies` and `ratings` from KaggleHub
2. Train the KNN recommender
3. Recommend top similar movies for a given movie ID

---

## 🧩 Example Output

```
🔄 Preparing sparse matrix (this may take a moment)...
✅ Model trained with 26744 movies and 138493 users.
Top 5 recommendations for movie ID 1:
----------------------------------------------------
movieId   |   title
----------------------------------------------------
296       |   Pulp Fiction (1994)
593       |   Silence of the Lambs, The (1991)
318       |   Shawshank Redemption, The (1994)
2571      |   Matrix, The (1999)
480       |   Jurassic Park (1993)
```

---

## 🧱 How It Works

1. Convert ratings into a **movie-user sparse matrix**
2. Train a **KNN (cosine distance)** model
3. For any given movie, find **nearest neighbors** (similar movies)
4. Return top N recommended titles

---

## ⚡ Future Improvements

* Add user-based collaborative filtering
* Integrate with Streamlit for a simple UI
* Hybrid recommender combining content + collaborative methods
* Optimize model persistence using joblib

---

## 👨‍💻 Author

**Kashif Ali Bhatti**
💼 [Portfolio](https://kashifali.dev) | 📧 [Email](mailto:kashif.alib42@gmail.com)

---
