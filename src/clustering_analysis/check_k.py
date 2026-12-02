import sys, os
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from dataproc.extract_data import load_data_for_clustering
from dataproc.pre_proc import preprocess_data_for_clustering

def check_k(X, n_clusters=12):
    """
    Check the optimal number of clusters using the elbow method and silhouette score.
    
    Args:
        X (np.ndarray): Features array.
        n_clusters (int): Number of clusters to form.
    """
    inertias, sils = [], []
    ks = range(2, 21)
    for k in ks:
        kmeans = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        sils.append(silhouette_score(X, labels))

    # Plot inertia and silhouette scores
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(ks, inertias, marker='o')
    plt.title('Elbow Method')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Inertia')

    plt.subplot(1, 2, 2)
    plt.plot(ks, sils, marker='o')
    plt.title('Silhouette Score')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.show()

def train_kmeans(X, n_clusters=12):
    """
    Train a KMeans model on the data.
    
    Args:
        X (np.ndarray): Features array.
        n_clusters (int): Number of clusters to form.
    
    Returns:
        kmeans: Trained KMeans model.
        labels: Cluster labels for each point in the dataset.
    """
    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    labels = kmeans.fit_predict(X)
    return kmeans, labels

if __name__ == "__main__":
    X = load_data_for_clustering()
    X_processed = preprocess_data_for_clustering(X)
    check_k(X_processed, n_clusters=12)