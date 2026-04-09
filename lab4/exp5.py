import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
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

noise_levels = [0.05, 0.2, 0.4]

fig, axes = plt.subplots(3, 2, figsize=(12, 12))

for i, noise in enumerate(noise_levels):
    X, y = make_moons(n_samples=300, noise=noise, random_state=42)
    
    lr_model = LogisticRegression()
    lr_model.fit(X, y)
    lr_acc = lr_model.score(X, y)
    
    svm_model = SVC(kernel='rbf', gamma='scale')
    svm_model.fit(X, y)
    svm_acc = svm_model.score(X, y)
    
    print(f"Noise Level: {noise}")
    print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
    print(f"SVM (RBF) Accuracy: {svm_acc:.4f}\n")

    plot_decision_boundary(lr_model, X, y, f"LR (Noise: {noise}, Acc: {lr_acc:.2f})", axes[i, 0])
    
    plot_decision_boundary(svm_model, X, y, f"SVM (Noise: {noise}, Acc: {svm_acc:.2f})", axes[i, 1])

plt.tight_layout()
plt.show()

'''
Output (console + figure):
Console:
Noise Level: 0.05
Logistic Regression Accuracy: 0.8900
SVM (RBF) Accuracy: 1.0000

Noise Level: 0.2
Logistic Regression Accuracy: 0.8633
SVM (RBF) Accuracy: 0.9600

Noise Level: 0.4
Logistic Regression Accuracy: 0.8333
SVM (RBF) Accuracy: 0.8533
'''