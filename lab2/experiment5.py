from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np

def evaluate_circle(xc, yc, r, X, y):
    # Obliczamy kwadrat odległości każdego punktu od środka (xc, yc)
    # Używamy kwadratu (r^2), żeby uniknąć wolniejszego pierwiastkowania
    distances_sq = (X[:, 0] - xc)**2 + (X[:, 1] - yc)**2
    r_sq = r**2
    
    # Opcja 1: Klasa 1 jest WEWNĄTRZ okręgu
    labels_inside = (distances_sq < r_sq).astype(int)
    acc_inside = accuracy_score(y, labels_inside)
    
    # Opcja 2: Klasa 1 jest NA ZEWNĄTRZ okręgu
    labels_outside = (distances_sq > r_sq).astype(int)
    acc_outside = accuracy_score(y, labels_outside)
    
    # Wybieramy lepszy scenariusz
    if acc_inside > acc_outside:
        best_labels = labels_inside
        acc = acc_inside
    else:
        best_labels = labels_outside
        acc = acc_outside
        
    prec = precision_score(y, best_labels, zero_division=0)
    rec = recall_score(y, best_labels, zero_division=0)
    f1 = f1_score(y, best_labels, zero_division=0)
    
    return acc, prec, rec, f1

# 1. Generowanie i skalowanie danych
X, y = make_classification(n_features=2, n_redundant=0, n_informative=2, 
                           n_clusters_per_class=1, n_classes=2)

scaler = StandardScaler()
X = scaler.fit_transform(X)

# 2. Definiowanie siatki poszukiwań (Brute-force)
# Używamy 30 kroków, co daje 30 * 30 * 30 = 27,000 iteracji (szybkie do policzenia)
xc_vals = np.linspace(-3, 3, 30)
yc_vals = np.linspace(-3, 3, 30)
r_vals = np.linspace(0.1, 4.0, 30)

best_score = 0
best_params = (0, 0, 0)
best_metrics = (0, 0, 0)

# 3. Optymalizacja
for xc in xc_vals:
    for yc in yc_vals:
        for r in r_vals:
            acc, prec, rec, f1 = evaluate_circle(xc, yc, r, X, y)
            
            if acc > best_score:
                best_score = acc
                best_params = (xc, yc, r)
                best_metrics = (prec, rec, f1)

xc_best, yc_best, r_best = best_params
prec_best, rec_best, f1_best = best_metrics

# 4. Drukowanie wyników
print(f"Najlepsze parametry okręgu:")
print(f"Środek (xc, yc) = ({xc_best:.2f}, {yc_best:.2f})")
print(f"Promień (r) = {r_best:.2f}")
print("-" * 30)
print(f"Accuracy:  {best_score:.2f}")
print(f"Precision: {prec_best:.2f}")
print(f"Recall:    {rec_best:.2f}")
print(f"F1 Score:  {f1_best:.2f}")

# 5. Rysowanie wykresu
fig, ax = plt.subplots(figsize=(8, 8)) # Kwadratowy rozmiar figury pomaga zachować proporcje okręgu

ax.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', edgecolor='k', label='Dane')

# Dodawanie okręgu do wykresu
circle = plt.Circle((xc_best, yc_best), r_best, color='green', fill=False, 
                    linewidth=3, label=f'Okrąg decyzyjny (r={r_best:.2f})')
ax.add_patch(circle)

# Ustawienie "równej" skali dla osi X i Y!
# Bez tego okrąg wyglądałby na wykresie jak spłaszczona elipsa.
ax.set_aspect('equal', adjustable='datalim')

plt.xlabel("Feature 1 (Scaled)")
plt.ylabel("Feature 2 (Scaled)")
plt.title(f"Klasyfikacja kołowa (Accuracy: {best_score:.2f})")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()