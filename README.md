# Fashion Product Recommender (Myntra Catalog)
 
A content-based recommendation system for fashion products, built on the Myntra products catalog. Given a product, the system suggests similar items using two approaches, **cosine similarity** and **K-Means clustering**, and compares them with **MAP@K**.
 
## Table of Contents
 
- [Overview](#overview)
- [How It Works](#how-it-works)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Code Structure](#code-structure)
- [Evaluation](#evaluation)
- [Known Limitations and Future Work](#known-limitations-and-future-work)
- [Author](#author)
## Overview
 
The project covers the full pipeline of a small recommender system:
 
1. Load and clean the product catalog
2. Split the data into train and test sets (80/20)
3. Build a combined feature matrix from text, categories, brand, color, gender, price and image count
4. Generate recommendations with two algorithms
5. Evaluate and compare them with MAP@K
6. Visualize the results (confusion matrix and similarity heatmap)
## How It Works
 
```mermaid
flowchart LR
    A[Myntra catalog CSV] --> B[Clean and deduplicate]
    B --> C[80/20 train/test split]
    C --> D[Feature engineering]
    D --> E[Cosine similarity]
    D --> F[K-Means clustering]
    E --> G[Top-K recommendations]
    F --> G
    G --> H[MAP@K evaluation]
```
 
### Feature engineering
 
Four blocks of features are built and stacked horizontally into one sparse matrix:
 
| Block | Source columns | Method |
|---|---|---|
| Text | `Description`, `ProductName`, `ProductBrand`, `PrimaryColor` | Lowercased, stripped of non-letters, concatenated, then TF-IDF (English stop words, max 5000 features) |
| Category | `ProductName` | Category keyword extracted from the name (e.g. "Jeans", "Sneakers", "Kurtas"), with the last two words as fallback, then TF-IDF (max 1000 features) |
| Categorical | `Gender`, `PrimaryColor`, `ProductBrand` | One-hot encoding (unseen values ignored) |
| Numeric | `Price (INR)`, `NumImages` | Standardized with `StandardScaler` (missing values filled with the training mean) |
 
All encoders and scalers are fitted on the **training set only** and then applied to the test set to avoid data leakage.
 
### Recommendation algorithms
 
**1. Cosine similarity (content-based filtering)**
Computes the pairwise cosine similarity between product feature vectors and returns the top-K most similar products.
 
**2. K-Means clustering**
Groups products into clusters (150 by default) and recommends K products from the same cluster as the query product.
 
## Dataset
 
The project uses the Myntra fashion products catalog.

Columns used by the code:
 
| Column | Description |
|---|---|
| `ProductName` | Name of the product (also used to infer the category) |
| `Description` | Product description |
| `ProductBrand` | Brand |
| `PrimaryColor` | Main color |
| `Gender` | Target gender |
| `Price (INR)` | Price in Indian rupees |
| `NumImages` | Number of product images |
 
## Installation
 
**Requirements:** Python 3.9+ and scikit-learn 1.2 or newer (the code uses `OneHotEncoder(sparse_output=...)`).
 
```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
 
# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
 
# 3. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn scipy umap-learn
```
 
Notes:
- `umap-learn` is imported by the script but not used yet. You can install it, or remove the `import umap` line.
- `nltk` is only needed if you call `preprocess_text(..., use_simple_tokenization=False)` to enable lemmatization.
## Usage
 
1. Put `myntra_products_catalog.csv.zip` in the project folder.
2. Check the extraction path in `main()`. The script currently extracts the CSV to `/mnt/data/`. On Windows or macOS, change it to a folder that exists on your machine, for example `data/`.
3. Run the script:
```bash
python main.py
```
 
The script will:
 
- Load the data and print its size and first rows
- Print the shapes of the train and test feature matrices
- Compute the cosine similarity matrix
- Print 10 recommendations for the first test product using **cosine similarity**
- Train K-Means, then print 10 recommendations using **K-Means**
- Compute and print MAP@K for both methods
- Display two plots (close each window to continue): a confusion matrix of real categories vs. clusters, and a heatmap of the product similarity matrix
- Print a final comparison telling you which method performed better
## Configuration
 
Main parameters you can change in the code:
 
| Parameter | Location | Default | Meaning |
|---|---|---|---|
| `test_size` | `train_test_split` in `main()` | `0.2` | Share of data used for testing |
| `random_state` | `train_test_split`, `KMeans` | `42` | Seed for reproducibility |
| `k` | recommendation and evaluation calls | `10` | Number of recommendations |
| `n_clusters` | `cluster_with_kmeans` | `150` | Number of K-Means clusters |
| `max_features` | `TfidfVectorizer` | `5000` / `1000` | Vocabulary size for text / category TF-IDF |
| `use_simple_tokenization` | `preprocess_text` | `True` | Set to `False` to enable NLTK lemmatization |
 
## Code Structure
 
```
.
├── main.py                          # Full pipeline (functions + entry point)
├── myntra_products_catalog.csv.zip  # Dataset (not included)
└── README.md
```
 
| Function | Purpose |
|---|---|
| `extract_categories` | Finds a category keyword in the product name |
| `preprocess_text` | Cleans text (lowercase, removes special characters, optional lemmatization) |
| `prepare_features_train_test` | Builds the combined feature matrices for train and test |
| `compute_cosine_similarity` | Computes the cosine similarity matrix |
| `recommend_top_k_cosine` | Returns the top-K most similar products |
| `cluster_with_kmeans` | Trains the K-Means model |
| `recommend_kmeans` | Recommends products from the same cluster |
| `calculate_map_k` | MAP@K for the cosine similarity approach |
| `evaluate_kmeans` | MAP@K for the K-Means approach |
| `main` | Runs the whole pipeline |
 
## Evaluation
 
Recommendations are scored with **Mean Average Precision at K (MAP@K)**, with K = 10 by default.
 
A recommended product counts as **relevant** if it:
 
- has the **same brand** as the query product, **or**
- shares at least one **category word** with the query product.
The score is the mean of the average precision over all products.
 
| Method | MAP@10 |
|---|---|
| Cosine similarity | _add your result_ |
| K-Means | _add your result_ |
 
## Known Limitations and Future Work
 
- **Train/test consistency:** the category (x3) and one-hot (x2) weights are currently applied to the test features only. Applying them to the training features too would keep both sets on the same scale.
- **Evaluation scope:** MAP@K is computed on the training set (each product against the others). The test set is only used for a single demo query. Evaluating test products against the training catalog would give a more realistic score.
- **Relevance definition:** relevance is based on brand and category, which are also used as model features, so scores may be optimistic.
- **K-Means ranking:** recommendations are picked at random inside the cluster. Ranking them by distance to the query product would likely improve results.
- **Memory usage:** the code converts sparse matrices to dense arrays (`toarray()`), which can use a lot of RAM on large catalogs.
- **Hard-coded path:** the extraction path `/mnt/data/` should be made configurable.
- **Ideas:** try sentence embeddings (e.g. SentenceTransformers) instead of TF-IDF, use UMAP for cluster visualization, and tune the number of clusters.
## Author
 
**Fatma mbarki>**


 
