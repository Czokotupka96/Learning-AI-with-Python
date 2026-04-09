import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

X, y = make_moons(n_samples=300, noise=0.2, random_state=42)

linear_model = LogisticRegression()
linear_model.fit(X, y)

svm_model = SVC(kernel='rbf', gamma='scale')
svm_model.fit(X, y)

def plot_decision_boundary(model, X, y, title, subplot_index):
    plt.subplot(1, 2, subplot_index)
    
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),  np.arange(y_min, y_max, 0.02))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm')
    plt.title(title)


plt.figure(figsize=(12, 5))

plot_decision_boundary(linear_model, X, y, "Logistic Regression (Linear)", 1)
plot_decision_boundary(svm_model, X, y, "SVM RBF (Nonlinear)", 2)

plt.tight_layout()
plt.show()

'''
Output(only figure)
'''