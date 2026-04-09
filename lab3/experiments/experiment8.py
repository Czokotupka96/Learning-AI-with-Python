import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from tensorflow.keras.datasets import mnist

(X_train_full, y_train_full), (X_test_full, y_test_full) = mnist.load_data()

X_train_full = X_train_full.reshape(X_train_full.shape[0], -1) / 255.0
X_test_full = X_test_full.reshape(X_test_full.shape[0], -1) / 255.0

n_train, n_test = 10000, 2000
X_train, y_train = X_train_full[:n_train], y_train_full[:n_train]
X_test, y_test = X_test_full[:n_test], y_test_full[:n_test]

print(f"Training on {n_train} samples, testing on {n_test} samples.\n")

print("1. Original Features (784 Dimensions):")
lr_orig = LogisticRegression(max_iter=1000)

start_time = time.time()
lr_orig.fit(X_train, y_train)
y_pred_orig = lr_orig.predict(X_test)
time_orig = time.time() - start_time

acc_orig = accuracy_score(y_test, y_pred_orig)
print(f"Time taken (Train + Predict): {time_orig:.2f} seconds")
print(f"Accuracy: {acc_orig:.2%}\n")

print("2. PCA-Reduced Features (50 Dimensions):")
pca = PCA(n_components=50)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

lr_pca = LogisticRegression(max_iter=1000)

start_time = time.time()
lr_pca.fit(X_train_pca, y_train)
y_pred_pca = lr_pca.predict(X_test_pca)
time_pca = time.time() - start_time

acc_pca = accuracy_score(y_test, y_pred_pca)
print(f"Time taken (Train + Predict): {time_pca:.2f} seconds")
print(f"Accuracy: {acc_pca:.2%}\n")

print("3. Comparison Summary:")
print(f"Speedup: PCA pipeline was {time_orig / time_pca:.1f}x faster")
print(f"Accuracy change: {(acc_pca - acc_orig) * 100:.2f} percentage points")

#output
'''
Training on 10000 samples, testing on 2000 samples.

1. Original Features (784 Dimensions):
Time taken (Train + Predict): 10.91 seconds
Accuracy: 87.00%

2. PCA-Reduced Features (50 Dimensions):
Time taken (Train + Predict): 1.61 seconds
Accuracy: 87.55%

3. Comparison Summary:
Speedup: PCA pipeline was 6.8x faster
Accuracy change: 0.55 percentage points
'''