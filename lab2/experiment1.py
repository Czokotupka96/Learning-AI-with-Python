from sklearn.datasets import make_classification
import matplotlib.pyplot as plt

X, y = make_classification(
n_features=2,
n_redundant=0,
n_informative=2,
n_clusters_per_class=1,
n_classes=2
) 

plt.scatter(X[:,0], X[:,1], c=y)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()