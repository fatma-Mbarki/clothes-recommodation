import zipfile
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import scipy.sparse as sp
import re
import warnings
import umap


# Suppress all warnings to keep the output clean
warnings.filterwarnings("ignore")

def extract_categories(product_name):
    """
    Extract category information from the product name.

    Parameters:
    - product_name (str): The name of the product.

    Returns:
    - str: Extracted category text or an empty string if not found.
    """
    if not isinstance(product_name, str):
        return ""

        # List of common category keywords
    categories = [
        # Men's Clothing
        "T-Shirts", "Shirts", "Casual Shirts", "Formal Shirts", "Dress Shirts", "Polos", "Tank Tops",
        "Henleys", "Hoodies", "Sweatshirts", "Jackets", "Coats", "Blazers", "Suits", "Vests",
        "Jeans", "Trousers", "Formal Trousers", "Chinos", "Shorts", "Track Pants", "Joggers",
        "Boxers", "Briefs", "Trunks", "Undershirts", "Kurtas", "Sherwanis", "Dhoti Pants",
        "Gym Wear", "Sports Shorts", "Compression Wear", "Overalls", "Suspenders", "Sleepwear",

        # Women's Clothing
        "Dresses", "Tops", "Blouses", "T-Shirts", "Tunics", "Tank Tops", "Camisoles", "Hoodies",
        "Sweatshirts", "Jackets", "Coats", "Blazers", "Cardigans", "Shrugs", "Kurtis", "Anarkalis",
        "Lehenga Cholis", "Sarees", "Salwar Suits", "Patiala Pants", "Palazzos", "Skirts",
        "Leggings", "Jeggings", "Jeans", "Trousers", "Shorts", "Jumpsuits", "Rompers", "Nightgowns",
        "Nightwear Sets", "Lingerie", "Sportswear", "Swimwear", "Maternity Wear",

        # Kid's Clothing
        "T-Shirts", "Shirts", "Dresses", "Skirts", "Shorts", "Jeans", "Track Pants", "Sweatshirts",
        "Hoodies", "Jackets", "Coats", "Dungarees", "Ethnic Wear", "Sleepwear", "School Uniforms",

        # Footwear
        "Sneakers", "Running Shoes", "Casual Shoes", "Formal Shoes", "Loafers", "Sandals",
        "Flip Flops", "Boots", "Ballet Flats", "Heels", "Wedges", "Slippers", "Sports Shoes",

        # Accessories
        "Belts", "Caps", "Hats", "Scarves", "Gloves", "Socks", "Ties", "Cufflinks",
        "Pocket Squares", "Sunglasses", "Watches", "Handbags", "Backpacks", "Clutches"
    ]

    # Check for category keywords in the product name
    for word in product_name.split():
        if word.lower() in [cat.lower() for cat in categories]:
            return word

    # Fallback: return the last two words as a guess
    return " ".join(product_name.split()[-2:])
def preprocess_text(text, use_simple_tokenization=True):
    """
    Preprocess text by converting to lowercase, removing special characters, and tokenizing.
    Optionally performs lemmatization if NLTK is available.

    Parameters:
    - text (str): The text to preprocess.
    - use_simple_tokenization (bool): Flag to use simple tokenization without lemmatization.

    Returns:
    - str: The preprocessed text.
    """
    if not isinstance(text, str):
        return ""

    # Convert text to lowercase
    text = text.lower()
    # Remove special characters using regular expressions
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    if use_simple_tokenization:
        # Simple tokenization: split by whitespace
        return " ".join(text.split())
    else:
        try:
            import nltk
            from nltk.stem import WordNetLemmatizer

            # Download required NLTK data silently
            try:
                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
            except Exception as e:
                print(f"Warning: NLTK download failed, using simple tokenization: {str(e)}")
                return " ".join(text.split())

            # Initialize lemmatizer
            lemmatizer = WordNetLemmatizer()
            # Split text into tokens
            tokens = text.split()
            # Lemmatize each token
            tokens = [lemmatizer.lemmatize(token) for token in tokens]
            # Rejoin tokens into a single string
            return " ".join(tokens)
        except Exception as e:
            print(f"Warning: NLTK processing failed, using simple tokenization: {str(e)}")
            return " ".join(text.split())


def prepare_features_train_test(df_train, df_test):
    """
    Prépare les caractéristiques à partir des ensembles d'entraînement et de test.
    Assure que les transformations sont appliquées de manière cohérente.

    Parameters:
    - df_train (DataFrame): Les données d'entraînement.
    - df_test (DataFrame): Les données de test.

    Returns:
    - csr_matrix: La matrice de caractéristiques combinées pour l'entraînement et le test.
    """
    # Traitement des catégories et du texte
    df_train["category_text"] = df_train["ProductName"].apply(extract_categories)
    df_train["processed_category"] = df_train["category_text"].apply(preprocess_text)

    df_train["processed_text"] = (
        df_train["Description"].fillna("").apply(preprocess_text)
        + " " + df_train["ProductName"].fillna("").apply(preprocess_text)
        + " " + df_train["ProductBrand"].fillna("").apply(preprocess_text)
        + " " + df_train["PrimaryColor"].fillna("").apply(preprocess_text)
    )

    # Même traitement pour l'ensemble de test
    df_test["category_text"] = df_test["ProductName"].apply(extract_categories)
    df_test["processed_category"] = df_test["category_text"].apply(preprocess_text)

    df_test["processed_text"] = (
        df_test["Description"].fillna("").apply(preprocess_text)
        + " " + df_test["ProductName"].fillna("").apply(preprocess_text)
        + " " + df_test["ProductBrand"].fillna("").apply(preprocess_text)
        + " " + df_test["PrimaryColor"].fillna("").apply(preprocess_text)
    )
    df_test=df_test.drop_duplicates(subset=["ProductName"])
    df_train=df_train.drop_duplicates(subset=["ProductName"])

    # TF-IDF pour les textes
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf.fit(df_train["processed_text"])  # Ajuster sur l'entraînement
    train_desc_features = tfidf.transform(df_train["processed_text"])
    test_desc_features = tfidf.transform(df_test["processed_text"])

    # TF-IDF pour les catégories
    category_tfidf = TfidfVectorizer(stop_words="english", max_features=1000)
    category_tfidf.fit(df_train["processed_category"])  # Ajuster sur l'entraînement
    train_category_features = category_tfidf.transform(df_train["processed_category"])
    test_category_features = category_tfidf.transform(df_test["processed_category"])
    test_category_features = test_category_features.multiply(3)  # Appliquer le même facteur

    # One-Hot Encoding pour les catégories
    encoder = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
    encoder.fit(df_train[["Gender", "PrimaryColor", "ProductBrand"]].fillna("unknown"))  # Ajuster sur l'entraînement
    train_cat_encoded = encoder.transform(df_train[["Gender", "PrimaryColor", "ProductBrand"]].fillna("unknown"))
    test_cat_encoded = encoder.transform(df_test[["Gender", "PrimaryColor", "ProductBrand"]].fillna("unknown"))
    test_cat_encoded = test_cat_encoded.multiply(2)  # Appliquer le même facteur

    # StandardScaler pour les caractéristiques numériques
    scaler = StandardScaler()
    scaler.fit(df_train[["Price (INR)", "NumImages"]].fillna(df_train[["Price (INR)", "NumImages"]].mean()))  # Ajuster sur l'entraînement
    train_num_features_sparse = sp.csr_matrix(scaler.transform(df_train[["Price (INR)", "NumImages"]].fillna(df_train[["Price (INR)", "NumImages"]].mean())))
    test_num_features_sparse = sp.csr_matrix(scaler.transform(df_test[["Price (INR)", "NumImages"]].fillna(df_train[["Price (INR)", "NumImages"]].mean())))

    # Combiner les caractéristiques
    final_train_features = sp.hstack([train_desc_features, train_category_features, train_cat_encoded, train_num_features_sparse])
    final_test_features = sp.hstack([test_desc_features, test_category_features, test_cat_encoded, test_num_features_sparse])

    return final_train_features, final_test_features


def calculate_map_k(similarities, df, train_idx, k=10):
    """
    Calculate Mean Average Precision at K (MAP@K) for the recommendation system.

    Parameters:
    - similarities (ndarray): Array of cosine similarity scores between validation and training samples.
    - df (DataFrame): The original DataFrame containing product data.
    - train_idx (ndarray): Indices of training samples.
    - k (int): Number of top recommendations to consider.

    Returns:
    - float: The MAP@K score.
    """
    maps = []
    for i in range(len(similarities)):
        # Copy similarity scores for the current validation sample
        sim_scores = similarities[i].copy()
        # Exclude self-similarity by setting it to -1
        sim_scores[i] = -1
        # Get indices of the top K similar training samples
        top_k_items = np.argsort(sim_scores)[-k:][::-1]

        # Original index of the current validation sample
        orig_idx = train_idx[i]
        # Indices of the top K recommended items
        rec_orig_idx = train_idx[top_k_items]

        # Get the actual brand and category of the original item
        actual_brand = df.iloc[orig_idx]["ProductBrand"]
        actual_category = set(df.iloc[orig_idx]["category_text"].split())

        precisions = []
        num_relevant = 0

        # Iterate over the recommended items to calculate precision
        for pos, idx in enumerate(rec_orig_idx, 1):
            rec_brand = df.iloc[idx]["ProductBrand"]
            rec_category = set(df.iloc[idx]["category_text"].split())

            # Determine if the recommended item is relevant
            is_relevant = (rec_brand == actual_brand) or bool(rec_category & actual_category)
            if is_relevant:
                num_relevant += 1
                # Calculate precision at the current position
                precisions.append(num_relevant / pos)

        # Calculate Average Precision for the current validation sample
        ap = sum(precisions) / len(precisions) if precisions else 0
        maps.append(ap)

    # Return the mean of all Average Precisions
    return np.mean(maps)

def compute_cosine_similarity(features):
    """
    Compute the cosine similarity matrix for all products.

    Parameters:
    - features (csr_matrix): Sparse matrix of product features.

    Returns:
    - ndarray: Cosine similarity matrix.
    """
    # Compute the pairwise cosine similarity
    similarity_matrix = cosine_similarity(features)
    return similarity_matrix

def recommend_top_k_cosine(similarity_matrix, product_idx, df, k=10):
    """
    Recommend the top-k similar products using cosine similarity.

    Parameters:
    - similarity_matrix (ndarray): Precomputed cosine similarity matrix.
    - product_idx (int): Index of the product to find recommendations for.
    - df (DataFrame): Original DataFrame containing product information.
    - k (int): Number of recommendations to return.

    Returns:
    - list: List of recommended product indices.
    """
    # Get similarity scores for the given product
    sim_scores = similarity_matrix[product_idx]
    # Exclude the product itself by setting its similarity to -1
    sim_scores[product_idx] = -1
    # Get the indices of the top-k similar products
    top_k_indices = np.argsort(sim_scores)[-k:][::-1]
    return top_k_indices

def evaluate_kmeans(kmeans_model, train_features, train_df, k=10):
    """
    Évalue les recommandations basées sur K-Means en utilisant MAP@K.

    Parameters:
    - kmeans_model (KMeans): Le modèle K-Means entraîné.
    - train_features (csr_matrix): Matrice des caractéristiques d'entraînement.
    - train_df (DataFrame): Les données des produits d'entraînement.
    - k (int): Nombre de recommandations à considérer.

    Returns:
    - float: Le score MAP@K.
    """
    # Obtenir les clusters attribués pour chaque produit
    train_clusters = kmeans_model.predict(train_features)
    # Initialiser la liste des scores MAP
    maps = []

    for idx in range(len(train_df)):
        # Cluster du produit actuel
        product_cluster = train_clusters[idx]
        # Recommandations pour ce produit
        recommendations = recommend_kmeans(train_clusters, product_cluster, train_df, k=k)

        # Informations sur le produit actuel
        actual_brand = train_df.iloc[idx]["ProductBrand"]
        actual_category = set(train_df.iloc[idx]["category_text"].split())

        precisions = []
        num_relevant = 0

        # Évaluer les recommandations
        for pos, rec_idx in enumerate(recommendations, 1):
            rec_brand = train_df.iloc[rec_idx]["ProductBrand"]
            rec_category = set(train_df.iloc[rec_idx]["category_text"].split())

            # Vérifier si la recommandation est pertinente
            is_relevant = (rec_brand == actual_brand) or bool(rec_category & actual_category)
            if is_relevant:
                num_relevant += 1
                precisions.append(num_relevant / pos)

        # Calculer la précision moyenne pour cet élément
        ap = sum(precisions) / len(precisions) if precisions else 0
        maps.append(ap)

    # Retourner le score moyen MAP@K
    return np.mean(maps)

def cluster_with_kmeans(train_features, n_clusters=10):
    """
    Effectue le clustering des données d'entraînement avec K-Means.

    Parameters:
    - train_features (csr_matrix): Matrice de caractéristiques d'entraînement.
    - n_clusters (int): Nombre de clusters à créer.

    Returns:
    - kmeans_model (KMeans): Le modèle K-Means entraîné.
    - train_clusters (ndarray): Le cluster attribué à chaque produit de l'ensemble d'entraînement.
    """
    print(f"Clustering des données avec {n_clusters} clusters...")
    # Initialisation du modèle K-Means
    kmeans_model = KMeans(n_clusters=n_clusters, random_state=42)
    # Ajustement du modèle aux caractéristiques d'entraînement
    train_clusters = kmeans_model.fit_predict(train_features)
    return kmeans_model, train_clusters

def recommend_kmeans(train_clusters, test_product_cluster, train_df, k=10):
    """
    Recommande les produits appartenant au même cluster que le produit testé.

    Parameters:
    - train_clusters (ndarray): Clusters attribués aux produits d'entraînement.
    - test_product_cluster (int): Le cluster auquel appartient le produit testé.
    - train_df (DataFrame): Les données des produits d'entraînement.
    - k (int): Nombre de recommandations à fournir.

    Returns:
    - list: Les indices des produits recommandés.
    """
    # Trouver tous les indices des produits dans le même cluster
    same_cluster_indices = np.where(train_clusters == test_product_cluster)[0]
    # Si le cluster contient moins de k produits, retourner tous les produits
    if len(same_cluster_indices) <= k:
        return same_cluster_indices
    # Sinon, sélectionner k produits au hasard dans le cluster
    return np.random.choice(same_cluster_indices, size=k, replace=False)


def main():
        try:
            # ---------------------------------------------------
            # Eape 0: Load the Dataset
            # ---------------------------------------------------

            # Load the fashion clothing products catalog from the specified CSV file
            print("Loading data...")
            # Extract the CSV file from the ZIP archive
            csv_file_path = 'myntra_products_catalog.csv.zip'

            # Load the CSV file into a DataFrame
            with zipfile.ZipFile(csv_file_path, 'r') as zip_ref:
                zip_ref.extract('myntra_products_catalog.csv', '/mnt/data/')

            # Load the extracted CSV into a pandas DataFrame
            df = pd.read_csv('/mnt/data/myntra_products_catalog.csv')
            print(f"Taille totale des données : {len(df)}")
            print(df.head())

            # ---------------------------------------------------
            # Étape 1 : Division des données en ensembles d'entraînement et de test
            #           Préparation des caractéristiques
            # ---------------------------------------------------
            # Étape 1 :
             # Préparation globale pour garantir la cohérence
            train_df_, test_df_ = train_test_split(df, test_size=0.2, random_state=42)
            train_df_=train_df_.drop_duplicates(subset=["ProductName"])
            test_df_= test_df_.drop_duplicates(subset=["ProductName"])
            train_features,test_features=prepare_features_train_test(train_df_,test_df_)
            # Préparez les caractéristiques de manière cohérente

            # Vérifiez les formes finales
            print(f"train_features shape: {train_features.shape}")
            print(f"test_features shape: {test_features.shape}")

            # ---------------------------------------------------
            # Algorithme 1 : Filtrage basé sur le contenu  avec Similarité Cosinus
            # ---------------------------------------------------
            print("\n==> Test du Filtrage Collaboratif basé sur la Similarité Cosinus...")
            cosine_sim_matrix = compute_cosine_similarity(train_features)

            print("Matrice de similarité cosinus calculée pour l'entraînement.")
            print(cosine_sim_matrix)

            # Test sur un produit de l'ensemble de test
            test_idx = 0  # Exemple de produit dans le test
            test_product_features = test_features[test_idx]
            test_similarities = cosine_similarity(test_product_features, train_features)

            # Recommandations pour le produit testé
            recommendations_cosine = recommend_top_k_cosine(test_similarities, test_idx, train_df_, k=10)
            print(
                f"Recommandations basées sur Similarité Cosinus pour le produit '{test_df_.iloc[test_idx]['ProductName']}':")
            for rec_idx in recommendations_cosine:
                print(f"- {train_df_.iloc[rec_idx]['ProductName']}(Index: {rec_idx})")

            # Évaluation MAP@K pour Similarité Cosinus
            train_idx = np.arange(len(train_df_))  # Indices des données d'entraînement
            map_k_cosine = calculate_map_k(cosine_sim_matrix, train_df_, train_idx, k=10)
            print(f"\nMAP@K pour Similarité Cosinus : {map_k_cosine:.4f}")

            # ---------------------------------------------------
            # Algorithme 2 : Recommandation par Clustering K-Means
            # ---------------------------------------------------
            print("\n==> Test de la Recommandation basée sur K-Means...")
            kmeans_model, train_clusters = cluster_with_kmeans(train_features, n_clusters=150)
            print("Clustering K-Means terminé. Les produits ont été regroupés en clusters.")
            true_labels = train_df_['processed_category']
            train_clusters = kmeans_model.fit_predict(train_features)

            # Calcul de la matrice de confusion
            conf_matrix = confusion_matrix(true_labels, train_clusters)

            # Visualisation de la matrice de confusion
            plt.figure(figsize=(10, 8))
            sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=train_df_['processed_category'].unique(),
                        yticklabels=train_df_['processed_category'].unique())
            plt.title('Matrice de Confusion entre Catégories Réelles et Clusters KMeans')
            plt.xlabel('Cluster ID')
            plt.ylabel('Catégories Réelles')
            plt.show()
            # ---------------------------------------------------------
            # Visualisation
            #-------------------------------------
            # Ajouter les labels des clusters aux caractéristiques

            train_features_dense = train_features.toarray()
            data_with_labels = pd.DataFrame(train_features_dense,columns=[f"Feature_{i}" for i in range(train_features_dense.shape[1])])
            print(data_with_labels.head())
            data_with_labels['Cluster'] = kmeans_model.labels_





            # Tester sur un produit de l'ensemble de test
            test_product_cluster = kmeans_model.predict(test_features[test_idx])[0]
            cluster_recommendations = recommend_kmeans(train_clusters, test_product_cluster, train_df_, k=10)
            print(f"Recommandations basées sur K-Means pour le produit '{test_df_.iloc[test_idx]['ProductName']}':")
            for rec_idx in cluster_recommendations:
                print(f"- {train_df_.iloc[rec_idx]['ProductName']} (Index: {rec_idx})")

            # Évaluation MAP@K pour K-Means
            map_k_kmeans = evaluate_kmeans(kmeans_model, train_features, train_df_, k=10)
            print(f"\nMAP@K pour K-Means : {map_k_kmeans:.4f}")



            # Supposons que 'train_df_['Price']' contient les prix des produits
            train_df_['Cluster'] = kmeans_model.labels_


            #matrice de similarite
            similarity_matrix = cosine_similarity(train_features.toarray())

            plt.figure(figsize=(8, 6))
            plt.imshow(similarity_matrix, cmap='hot', interpolation='nearest')
            plt.title("Matrice de distance entre les produits")
            plt.colorbar()
            plt.show()



            # ---------------------------------------------------
            # Comparaison des algorithmes
            # ---------------------------------------------------
            print("\n==> Résumé des performances :")
            print(f"MAP@K pour Similarité Cosinus : {map_k_cosine:.4f}")
            print(f"MAP@K pour K-Means           : {map_k_kmeans:.4f}")

            if map_k_cosine > map_k_kmeans:
                print("La Similarité Cosinus donne de meilleures recommandations pour ce problème.")
            else:
                print("Le K-Means donne de meilleures recommandations pour ce problème.")

        except Exception as e:
            # Print any errors that occur during execution
            print(f"Error in main execution: {str(e)}")
            raise
# Entry point of the script
if __name__ == "__main__":
    main()
