from sklearn.datasets import make_classification
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np


def evaluate_line(slope, offset, X, y):

    line = slope * X[:,0] + offset

    labels_above = (X[:,1] > line).astype(int)
    acc_above = accuracy_score(y, labels_above)
    
    labels_below = (X[:,1] < line).astype(int)
    acc_below = accuracy_score(y, labels_below)
    
    if acc_above > acc_below:
        best_labels = labels_above
        acc = acc_above
    else:
        best_labels = labels_below
        acc = acc_below
    prec = precision_score(y, best_labels, zero_division=0)
    rec = recall_score(y, best_labels, zero_division=0)
    f1 = f1_score(y, best_labels, zero_division=0)
    return acc, prec, rec, f1


X, y = make_classification(
n_features=2,
n_redundant=0,
n_informative=2,
n_clusters_per_class=1,
n_classes=2
) 

slope = 1
offset = 0

acc, prec, rec, f1 = evaluate_line(slope, offset, X, y)

print(f"Accuracy:  {acc:.2f}")
print(f"Precision: {prec:.2f}")
print(f"Recall:    {rec:.2f}")
print(f"F1 Score:  {f1:.2f}")

plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', edgecolor='k', label='Dane')

x_range = np.array([X[:, 0].min() - 1, X[:, 0].max() + 1])
y_line = slope * x_range + offset

plt.plot(x_range, y_line, color='green', linewidth=3, 
         label=f'Linia decyzyjna: $y = {slope:.2f}x + {offset:.2f}$')

plt.xlim(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5)
plt.ylim(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title(f"Klasyfikacja liniowa (Accuracy: {acc:.2f})")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()