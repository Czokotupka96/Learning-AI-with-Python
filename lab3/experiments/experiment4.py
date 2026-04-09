from tensorflow.keras.datasets import mnist
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

(X_train, _), (_, _) = mnist.load_data()
X = X_train.reshape(X_train.shape[0], -1) / 255.0

components_list = [10, 20, 50, 100]
explained_variances = []

for n in components_list:
    pca = PCA(n_components=n)
    pca.fit(X)
    
    total_variance = np.sum(pca.explained_variance_ratio_)
    explained_variances.append(total_variance)
    
    print(f"{n} components -> {total_variance:.4f}")

plt.plot(components_list, explained_variances, marker='o')
plt.xlabel("Number of components")
plt.ylabel("Explained variance")
plt.grid()
plt.show()


print("Optimal Components:")
optimal_pca = PCA(n_components=0.95)
optimal_pca.fit(X)

print(f"To preserve 95% of the information, you need a minimum of: {optimal_pca.n_components_} components.")


#output
'''
10 components -> 0.4881
20 components -> 0.6436
50 components -> 0.8246
100 components -> 0.9146
Optimal Components:
To preserve 95% of the information, you need a minimum of: 154 components.
'''