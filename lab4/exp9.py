import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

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

X, y = make_circles(n_samples=300, noise=0.15, factor=0.5, random_state=42)

classifiers = {
    "Logistic Regression": LogisticRegression(),
    "SVM (RBF Kernel)": SVC(kernel='rbf', gamma='scale'),
    "k-Nearest Neighbors (k=7)": KNeighborsClassifier(n_neighbors=7)
}

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for i, (name, model) in enumerate(classifiers.items()):
    model.fit(X, y)
    
    acc = model.score(X, y)
    print(f"{name} Accuracy: {acc:.4f}")
    
    plot_decision_boundary(model, X, y, f"{name}\nAcc: {acc:.2f}", axes[i])

plt.tight_layout()
plt.show()

'''
Output(console + figure)
Console:
Logistic Regression Accuracy: 0.4900
SVM (RBF Kernel) Accuracy: 0.9400
k-Nearest Neighbors (k=7) Accuracy: 0.9433
'''