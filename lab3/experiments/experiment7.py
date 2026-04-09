import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from tensorflow.keras.datasets import mnist, fashion_mnist

def prepare_data(dataset_module, num_samples=5000):
    (X_train, y_train), (_, _) = dataset_module.load_data()
    
    np.random.seed(42)
    indices = np.random.choice(X_train.shape[0], num_samples, replace=False)
    X_subset = X_train[indices]
    y_subset = y_train[indices]
    
    X_flat = X_subset.reshape(num_samples, -1) / 255.0
    return X_flat, y_subset

X_mnist, y_mnist = prepare_data(mnist)
X_fashion, y_fashion = prepare_data(fashion_mnist)

pca_mnist = PCA(n_components=2)
X_mnist_2d = pca_mnist.fit_transform(X_mnist)

pca_fashion = PCA(n_components=2)
X_fashion_2d = pca_fashion.fit_transform(X_fashion)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

scatter1 = axes[0].scatter(X_mnist_2d[:, 0], X_mnist_2d[:, 1], c=y_mnist, cmap='tab10', alpha=0.6, s=10)
axes[0].set_title('MNIST (Digits) - 2D PCA')
axes[0].set_xlabel('First Principal Component')
axes[0].set_ylabel('Second Principal Component')
fig.colorbar(scatter1, ax=axes[0], ticks=range(10), label='Digit Class')

scatter2 = axes[1].scatter(X_fashion_2d[:, 0], X_fashion_2d[:, 1], c=y_fashion, cmap='tab10', alpha=0.6, s=10)
axes[1].set_title('Fashion-MNIST (Clothing) - 2D PCA')
axes[1].set_xlabel('First Principal Component')
axes[1].set_ylabel('Second Principal Component')

fashion_labels = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
cbar = fig.colorbar(scatter2, ax=axes[1], ticks=range(10))
cbar.ax.set_yticklabels(fashion_labels)

plt.tight_layout()
plt.show()

#output
'''
tzn troche wypiusje, ale to usune, zeby bylo tylko jako output rysunki i tyle
'''