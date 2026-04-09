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

slopes = np.linspace(-5,5,100)
offsets = np.linspace(-5,5,100)

best_score = 0
best_params = (0, 0)
m_best = 0
b_best = 0
best_metrics = (0, 0, 0)

for m in slopes:
    for b in offsets:
        acc, prec, rec, f1 = evaluate_line(m, b, X, y)
        if acc > best_score:
            best_score = acc
            best_params = (m,b)
            best_metrics = (prec, rec, f1)

m_best, b_best = best_params
prec_best, rec_best, f1_best = best_metrics

print(f"Najlepsze parametry: slope (a) = {m_best:.2f}, offset (b) = {b_best:.2f}")
print("-" * 30)
print(f"Accuracy:  {best_score:.2f}")
print(f"Precision: {prec_best:.2f}")
print(f"Recall:    {rec_best:.2f}")
print(f"F1 Score:  {f1_best:.2f}")

plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', edgecolor='k', label='Dane')

x_range = np.array([X[:, 0].min() - 1, X[:, 0].max() + 1])
y_line = m_best * x_range + b_best

plt.plot(x_range, y_line, color='green', linewidth=3, 
         label=f'Linia decyzyjna: $y = {m_best:.2f}x + {b_best:.2f}$')

plt.xlim(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5)
plt.ylim(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title(f"Klasyfikacja liniowa (Accuracy: {best_score:.2f})")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()