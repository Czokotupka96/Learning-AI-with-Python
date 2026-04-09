import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

np.random.seed(42)
X = np.random.randn(200, 2)
X[:, 1] = X[:, 0] * 0.8 + np.random.randn(200) * 0.2

pca = PCA(n_components=2)
pca.fit(X)

print("Explained variance ratio:", pca.explained_variance_ratio_)

plt.scatter(X[:, 0], X[:, 1], alpha=0.5)

origin = pca.mean_

for length, vector in zip(pca.explained_variance_, pca.components_):
    
    v = vector * 3 * np.sqrt(length)
    plt.quiver(origin[0], origin[1], v[0], v[1], angles='xy', scale_units='xy', scale=1, color='red', width=0.008)

plt.axis('equal')
plt.title('PCA Directions with plt.quiver')
plt.show()

#output
'''
Explained variance ratio: [0.98499139 0.01500861]
'''
#plus rysunek