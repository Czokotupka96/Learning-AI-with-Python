from sklearn.datasets import make_moons
import matplotlib.pyplot as plt
X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm')
plt.title("Moons Dataset")
plt.show()

'''
Output (only figure)
'''