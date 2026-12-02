import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from dataproc.extract_data import load_data_for_clustering
from dataproc.pre_proc import preprocess_data_for_clustering
from src.clustering_analysis.train_cluster import train_kmeans, train_kmeans_constrained
from src.clustering_analysis.interpret_cluster import analyze_clusters

def main():
    """
    Main function to load data, preprocess it, train cluster and interpret results.
    """
    # Load and preprocess the data
    X = load_data_for_clustering()
    X_processed = preprocess_data_for_clustering(X)

    # Train KMeans model
    kmeans, labels, centroids = train_kmeans(X_processed)
    kmeans_constrained, labels_constrained, centroids_constrained = train_kmeans_constrained(X_processed)

    # Analyze clusters
    print("Analyzing KMeans clusters:")
    analyze_clusters(X_processed, labels)
    
    print("Analyzing Constrained KMeans clusters:")
    analyze_clusters(X_processed, labels_constrained)

if __name__ == "__main__":
    main()
   