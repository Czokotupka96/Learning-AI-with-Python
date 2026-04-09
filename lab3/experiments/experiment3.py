from tensorflow.keras.datasets import mnist
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

(X_train, y_train), (_, _) = mnist.load_data()
X = X_train.reshape(X_train.shape[0], -1) / 255.0

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

pca = PCA(n_components=50)
X_50 = pca.fit_transform(X)
X_recon = pca.inverse_transform(X_50)

fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(12, 5))
for i in range(5):
    axes[0, i].imshow(X[i].reshape(28, 28), cmap='gray')
    axes[0, i].set_title("Original")
    axes[0, i].axis('off')
    
    axes[1, i].imshow(X_recon[i].reshape(28, 28), cmap='gray')
    axes[1, i].set_title("Reconstructed")
    axes[1, i].axis('off')

plt.tight_layout()
plt.show()

#output - tylko rysunek