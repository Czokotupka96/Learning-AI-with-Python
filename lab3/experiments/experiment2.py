from tensorflow.keras.datasets import mnist
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

(X_train, y_train), (_, _) = mnist.load_data()
X = X_train.reshape(X_train.shape[0], -1) / 255.0

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

plt.scatter(X_reduced[:,0], X_reduced[:,1], c=y_train, cmap='tab10', s=5)
plt.colorbar()
plt.show()

#opturpu - tylko rysunek