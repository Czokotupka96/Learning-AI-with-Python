import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.svm import SVC

def plot_decision_boundary(model, X, y, title, ax):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm')
    ax.set_title(title)

X, y = make_moons(n_samples=300, noise=0.2, random_state=42)

kernels = ['linear', 'poly', 'rbf']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, kernel_type in enumerate(kernels):
    svm_model = SVC(kernel=kernel_type, gamma='scale')
    svm_model.fit(X, y)
    
    acc = svm_model.score(X, y)
    print(f"SVM ({kernel_type} kernel) Accuracy: {acc:.4f}")
    
    title = f"Kernel: {kernel_type}\nAccuracy: {acc:.2f}"
    plot_decision_boundary(svm_model, X, y, title, axes[i])

plt.tight_layout()
plt.show()

''' Output(console + figure)
Console:
SVM (linear kernel) Accuracy: 0.8633
SVM (poly kernel) Accuracy: 0.9067
SVM (rbf kernel) Accuracy: 0.9600
'''