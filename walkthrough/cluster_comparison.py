import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
X = np.vstack([
    rng.normal([2, 100], [0.3, 5], size=(20, 2)),
    rng.normal([8, 300], [0.3, 5], size=(20, 2)),
    [[15, 20]],
])
scaled = StandardScaler().fit_transform(X)
for name, model in [
    ('kmeans', KMeans(n_clusters=2, n_init=10, random_state=42)),
    ('hierarchical', AgglomerativeClustering(n_clusters=2)),
    ('dbscan', DBSCAN(eps=.35, min_samples=3)),
]:
    labels = model.fit_predict(scaled)
    print(name, dict(zip(*np.unique(labels, return_counts=True))))
pca = PCA(n_components=2).fit(scaled)
print('PCA variance ratios:', pca.explained_variance_ratio_)
