import pandas as pd

def analyze_clusters(X, labels):
    """
    Analyze the clusters formed by KMeans and print the top 5 features for each cluster.
    """
    
    # Create a DataFrame with features and cluster labels
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    df['cluster'] = labels
    
    # Calculate the mean of each feature for each cluster
    profile = df.groupby('cluster').mean()
    
    # Calculate the global mean of features
    global_mean = df.drop(columns='cluster').mean()

    # Print the indices of example points for each cluster and the number of points in each cluster
    for c in range(12):
        print(f"Cluster {c}: {sum(labels==c)} points")
        example_indices = df[df['cluster'] == c].index.tolist()[:5]  # Get indices of first 5 points in the cluster
        print(f"  Example points: {example_indices}")
        
    # Print the top 5 features for each cluster
    for c in range(12):
        diff = (profile.loc[c] - global_mean).sort_values()
        print(f"\nCluster {c} (n={sum(labels==c)})")
        print("  LOW :", diff.head(5).index.tolist())
        print("  HIGH:", diff.tail(5).index.tolist())