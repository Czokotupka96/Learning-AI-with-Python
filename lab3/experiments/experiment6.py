import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from tensorflow.keras.datasets import mnist

(X_train, _), (_, _) = mnist.load_data()
X = X_train.reshape(X_train.shape[0], -1) / 255.0

noise_factor = 0.3
X_noisy = X + noise_factor * np.random.randn(*X.shape)
X_noisy = np.clip(X_noisy, 0.0, 1.0)

pca = PCA(n_components=40)

X_reduced = pca.fit_transform(X_noisy)

X_reconstructed = pca.inverse_transform(X_reduced)

n_images = 5
fig, axes = plt.subplots(nrows=3, ncols=n_images, figsize=(12, 7))
plt.suptitle("PCA Noise Reduction (40 Components)", fontsize=16)

for i in range(n_images):
    axes[0, i].imshow(X[i].reshape(28, 28), cmap='gray')
    if i == 0: axes[0, i].set_title("1. Original Clean")
    axes[0, i].axis('off')
    
    axes[1, i].imshow(X_noisy[i].reshape(28, 28), cmap='gray')
    if i == 0: axes[1, i].set_title("2. With Added Noise")
    axes[1, i].axis('off')
    
    axes[2, i].imshow(X_reconstructed[i].reshape(28, 28), cmap='gray')
    if i == 0: axes[2, i].set_title("3. PCA Reconstructed")
    axes[2, i].axis('off')

plt.tight_layout()
plt.show()

#output
'''
tzn troche wypiusje, ale to usune, zeby bylo tylko jako output rysunki i tyle
'''