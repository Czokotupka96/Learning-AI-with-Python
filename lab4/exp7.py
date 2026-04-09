import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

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

linear_model = LogisticRegression()
linear_model.fit(X, y)
acc_linear = linear_model.score(X, y)

poly_model = make_pipeline(PolynomialFeatures(degree=3), LogisticRegression())
poly_model.fit(X, y)
acc_poly = poly_model.score(X, y)

print(f"Original Linear Model Accuracy: {acc_linear:.4f}")
print(f"Polynomial (Degree 3) Model Accuracy: {acc_poly:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

plot_decision_boundary(linear_model, X, y, f"Original Linear\nAcc: {acc_linear:.2f}", axes[0])
plot_decision_boundary(poly_model, X, y, f"Polynomial Features + Linear\nAcc: {acc_poly:.2f}", axes[1])

plt.tight_layout()
plt.show()

'''
Output(figure+console)
Console:
Original Linear Model Accuracy: 0.8633
Polynomial (Degree 3) Model Accuracy: 0.9267
'''