import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from tensorflow.keras.datasets import mnist

(X_train, _), (_, _) = mnist.load_data()
X = X_train.reshape(X_train.shape[0], -1) / 255.0

pca = PCA(n_components=10)
pca.fit(X)

eigen_digits = pca.components_


fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(12, 5))
plt.suptitle("First 10 Principal Components (Eigen-digits) of MNIST", fontsize=16)

for i, ax in enumerate(axes.flatten()):

    eigen_img = eigen_digits[i].reshape(28, 28)
    
    ax.imshow(eigen_img, cmap='gray')
    ax.set_title(f"Component {i+1}")
    ax.axis('off')

plt.tight_layout()
plt.show()

#output - tylko rysunek