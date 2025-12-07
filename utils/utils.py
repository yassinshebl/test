import numpy as np

def kmeans(X, k, max_iters=100, tol=1e-4, seed=42):
    """
    K-Means clustering implementation.
    Works for both 1D (if reshaped to 2D) and ND data.
    
    Parameters:
    - X: data array (n_samples, n_features) or (n_samples,)
    - k: number of clusters
    - max_iters: maximum number of iterations
    - tol: tolerance for convergence
    - seed: random seed for reproducibility
    
    Returns:
    - centroids: final centroids
    - labels: cluster assignment for each point
    - wcss: within-cluster sum of squares
    """
    n_samples = X.shape[0]
    
    # Ensure X is at least 2D
    if X.ndim == 1:
        X = X.reshape(-1, 1)
        
    np.random.seed(seed)
    random_indices = np.random.choice(n_samples, k, replace=False)
    centroids = X[random_indices]
    
    labels = np.zeros(n_samples)
    
    for i in range(max_iters):
        # Broadcasting: X[:, np.newaxis] is (N, 1, D), centroids is (k, D)
        # Difference is (N, k, D)
        distances_sq = np.sum((X[:, np.newaxis] - centroids)**2, axis=2)
        
        new_labels = np.argmin(distances_sq, axis=1)
        
        new_centroids = np.zeros_like(centroids)
        for j in range(k):
            cluster_points = X[new_labels == j]
            if len(cluster_points) > 0:
                new_centroids[j] = np.mean(cluster_points, axis=0)
            else:
                new_centroids[j] = centroids[j]
        
        # Check convergence
        shift = np.sum(np.abs(new_centroids - centroids))
        if shift < tol:
            centroids = new_centroids
            labels = new_labels
            break
            
        centroids = new_centroids
        labels = new_labels
        
    # Calculate WCSS
    dists_sq = np.sum((X[:, np.newaxis] - centroids)**2, axis=2)
    min_dists = np.min(dists_sq, axis=1)
    wcss = np.sum(min_dists)
            
    return centroids, labels, wcss

def silhouette_score(X, labels, sample_size=10000, seed=42):
    """
    Calculate Silhouette Score.
    
    Parameters:
    - X: data array
    - labels: cluster labels
    - sample_size: maximum number of samples to use for calculation
    - seed: random seed for sampling
    
    Returns:
    - score: mean silhouette score
    """
    N = X.shape[0]
    
    # Ensure X is at least 2D
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    if N > sample_size:
        np.random.seed(seed)
        indices = np.random.choice(N, sample_size, replace=False)
        X_sample = X[indices]
        labels_sample = labels[indices]
    else:
        X_sample = X
        labels_sample = labels
        
    n_sample = X_sample.shape[0]
    unique_labels = np.unique(labels_sample)
    
    # Pairwise distances
    # (N, 1, D) - (1, N, D) -> (N, N, D) -> norm -> (N, N)
    dist_matrix = np.sqrt(np.sum((X_sample[:, np.newaxis] - X_sample[np.newaxis, :])**2, axis=2))
    
    scores = []
    
    for i in range(n_sample):
        own_cluster = labels_sample[i]
        
        # a_i: mean distance to own cluster
        same_cluster_mask = (labels_sample == own_cluster)
        same_cluster_mask[i] = False 
        
        if np.sum(same_cluster_mask) == 0:
            a_i = 0
        else:
            a_i = np.mean(dist_matrix[i, same_cluster_mask])
            
        # b_i: min mean distance to other clusters
        b_i = np.inf
        
        for label in unique_labels:
            if label == own_cluster:
                continue
                
            other_cluster_mask = (labels_sample == label)
            if np.sum(other_cluster_mask) > 0:
                dist_other = np.mean(dist_matrix[i, other_cluster_mask])
                if dist_other < b_i:
                    b_i = dist_other
        
        if b_i == np.inf:
            s_i = 0
        else:
            s_i = (b_i - a_i) / max(a_i, b_i)
            
        scores.append(s_i)
        
    return np.mean(scores)

def corr_coef(x, y):
    """
    Pearson Correlation Coefficient.
    """
    n = len(x)
    if n < 2: return 0
    mx, my = np.mean(x), np.mean(y)
    num = np.sum((x - mx) * (y - my))
    den = np.sqrt(np.sum((x - mx)**2)) * np.sqrt(np.sum((y - my)**2))
    return num / den if den != 0 else 0

def mean_centered_cosine_weighted(u1_id, u2_id, common_items, rating_map, beta):
    """
    Weighted Mean Centered Cosine Similarity.
    """
    r1 = np.array([rating_map[u1_id][i] for i in common_items])
    r2 = np.array([rating_map[u2_id][i] for i in common_items])
    
    r1_bar = np.mean(r1)
    r2_bar = np.mean(r2)
    
    num = np.sum((r1 - r1_bar) * (r2 - r2_bar))
    den = np.sqrt(np.sum((r1 - r1_bar)**2)) * np.sqrt(np.sum((r2 - r2_bar)**2))
    
    if den == 0: return 0.0
    raw_sim = num / den
    
    df = min(len(common_items), beta) / beta
    return raw_sim * df
