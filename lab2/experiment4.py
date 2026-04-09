from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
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

def optimize_line(X, y):
    slopes = np.linspace(-5, 5, 100)
    offsets = np.linspace(-5, 5, 100)
    best_score = 0
    best_params = (0, 0)
    best_metrics = (0, 0, 0)

    for m in slopes:
        for b in offsets:
            acc, prec, rec, f1 = evaluate_line(m, b, X, y)
            if acc > best_score:
                best_score = acc
                best_params = (m, b)
                best_metrics = (prec, rec, f1)
                
    return best_score, best_params, best_metrics

# --- 1. GENEROWANIE I OPTYMALIZACJA ---

# Zbiór 1
X1, y1 = make_classification(n_features=2, n_redundant=0, n_informative=2, 
                             n_clusters_per_class=1, n_classes=2, random_state=42)
X1 = StandardScaler().fit_transform(X1)
acc1, (m1, b1), metrics1 = optimize_line(X1, y1)

# Zbiór 2
X2, y2 = make_classification(n_features=2, n_redundant=0, n_informative=2, 
                             n_clusters_per_class=1, n_classes=2, random_state=123)
X2 = StandardScaler().fit_transform(X2)
acc2, (m2, b2), metrics2 = optimize_line(X2, y2)

# Test Robustness (Linia 1 na Zbiorze 2)
acc_test, prec_test, rec_test, f1_test = evaluate_line(m1, b1, X2, y2)

# --- 2. RYSOWANIE WYKRESÓW ---

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# --- WYKRES 1: Zbiór 1 ---
ax1.scatter(X1[:, 0], X1[:, 1], c=y1, cmap='bwr', edgecolor='k')
x_range1 = np.array([X1[:, 0].min() - 1, X1[:, 0].max() + 1])
y_line1 = m1 * x_range1 + b1

ax1.plot(x_range1, y_line1, color='green', linewidth=3, 
         label=f'Linia 1 (Idealna dla Zbioru 1)')
ax1.set_xlim(X1[:, 0].min() - 0.5, X1[:, 0].max() + 0.5)
ax1.set_ylim(X1[:, 1].min() - 0.5, X1[:, 1].max() + 0.5)
ax1.set_title(f"ZBIÓR 1\nAccuracy: {acc1:.2f} | F1: {metrics1[2]:.2f}")
ax1.set_xlabel("Feature 1")
ax1.set_ylabel("Feature 2")
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)

# --- WYKRES 2: Zbiór 2 ---
ax2.scatter(X2[:, 0], X2[:, 1], c=y2, cmap='bwr', edgecolor='k')
x_range2 = np.array([X2[:, 0].min() - 1, X2[:, 0].max() + 1])

# Linia 1 (Stara) przeniesiona na Zbiór 2
y_line1_on_2 = m1 * x_range2 + b1
ax2.plot(x_range2, y_line1_on_2, color='red', linewidth=3, linestyle='--', 
         label=f'Linia 1 (Test Robustness)\nAcc: {acc_test:.2f}')

# Linia 2 (Nowa, idealna dla Zbioru 2)
y_line2 = m2 * x_range2 + b2
ax2.plot(x_range2, y_line2, color='green', linewidth=3, 
         label=f'Linia 2 (Idealna dla Zbioru 2)\nAcc: {acc2:.2f}')

ax2.set_xlim(X2[:, 0].min() - 0.5, X2[:, 0].max() + 0.5)
ax2.set_ylim(X2[:, 1].min() - 0.5, X2[:, 1].max() + 0.5)
ax2.set_title(f"ZBIÓR 2\nPorównanie starej linii z nową")
ax2.set_xlabel("Feature 1")
ax2.set_ylabel("Feature 2")
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()