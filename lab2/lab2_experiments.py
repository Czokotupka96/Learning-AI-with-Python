import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_circles
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


#Function to help with plotting data
def plot_dataset(ax, X, y, title):
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k', s=30, cmap='viridis')
    ax.set_title(title)
    ax.set_xlim(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5)
    ax.set_ylim(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)

#Experiment 1
#---------------------------------------------------------------------
print("EXPERIMENT 1: Plot the dataset")
X, y = make_classification(n_samples=500, n_features=2, n_redundant=0, random_state=12,
                           n_informative=2, n_clusters_per_class=1, n_classes=2)

#plotting results
plt.figure(figsize=(6, 5))
ax = plt.gca()
plot_dataset(ax, X, y, 'Experiment 1: Synthetic Dataset')
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
plt.show()

#Experiment 2
#---------------------------------------------------------------------
#evaluate line function (above/below line)
def evaluate_line(slope, offset, X, y):
    line = slope * X[:, 0] + offset
    label = (X[:, 1] > line).astype(int)

    acc1 = accuracy_score(y, label)
    acc2 = accuracy_score(y, 1 - label)

    if acc2 > acc1:
        label = 1 - label
        acc = acc2
    else:
        acc = acc1

    prec = precision_score(y, label, zero_division=0)
    rec = recall_score(y, label, zero_division=0)
    f1 = f1_score(y, label, zero_division=0)

    return acc, prec, rec, f1


print("\nEXPERIMENT 2: Implement linear decision boundary")
#running the evaluate line function
chosen_slope = -2.5
chosen_offset = 0.5
acc_chosen, prec_chosen, rec_chosen, f1_chosen = evaluate_line(chosen_slope, chosen_offset, X, y)

#printing results
print(f"Chosen Line: y = {chosen_slope}x + {chosen_offset}")
print(f"Accuracy: {acc_chosen:.4f}, Precision: {prec_chosen:.4f}, Recall: {rec_chosen:.4f}, F1: {f1_chosen:.4f}")

#plotting results
plt.figure(figsize=(6, 5))
ax = plt.gca()
plot_dataset(ax, X, y, f'Experiment 2: Manually Chosen Cut (Acc: {acc_chosen:.2f})')
x_vals = np.array([X[:, 0].min() - 1, X[:, 0].max() + 1])
ax.plot(x_vals, chosen_slope * x_vals + chosen_offset, '--r', label=f'Chosen Cut')
ax.legend()
plt.show()


#Experiment 3
#---------------------------------------------------------------------
#function for brute force optimization (evaluate line)
def optimize_line_bruteforce(X, y):
    slopes = np.linspace(-5, 5, 100)
    offsets = np.linspace(-5, 5, 100)

    best_acc, best_prec, best_rec, best_f1 = 0, 0, 0, 0
    best_m, best_b = 0, 0

    for m in slopes:
        for b in offsets:
            acc, prec, rec, f1 = evaluate_line(m, b, X, y)
            if acc > best_acc:
                best_acc, best_prec, best_rec, best_f1 = acc, prec, rec, f1
                best_m, best_b = m, b

    return best_acc, best_prec, best_rec, best_f1, best_m, best_b


print("\nEXPERIMENT 3: Implement brute-force optimization")

#running brute force optimization
best_acc, best_prec, best_rec, best_f1, best_m, best_b = optimize_line_bruteforce(X, y)

#printing results
print(f"Best Line Found: y = {best_m:.2f}x + {best_b:.2f}")
print(f"Metrics -> Accuracy: {best_acc:.4f}, Precision: {best_prec:.4f}, Recall: {best_rec:.4f}, F1: {best_f1:.4f}")

#plotting results
plt.figure(figsize=(6, 5))
ax = plt.gca()
plot_dataset(ax, X, y, f'Experiment 3: Best Optimized Cut (Acc: {best_acc:.2f})')
ax.plot(x_vals, best_m * x_vals + best_b, '--g', linewidth=2, label=f'Best Cut')
ax.legend()
plt.show()

#Experiment 4
#---------------------------------------------------------------------
print("\nEXPERIMENT 4: Test robustness")

# PART A: testing the best line from experiment 3 on 3 new datasets
print("\nPart A: Testing Exp 3 Line on 3 new datasets")
random_states_test = [10, 55, 99]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle(f"Applying Exp 3 Line (y = {best_m:.2f}x + {best_b:.2f}) to New Datasets")

#evaluating line for 3 new datasets + printing results + plotting results
for i, rs in enumerate(random_states_test):
    X_new, y_new = make_classification(n_samples=500, n_features=2, n_redundant=0, random_state=rs,
                                       n_informative=2, n_clusters_per_class=1, n_classes=2)
    new_acc, new_prec, new_rec, new_f1 = evaluate_line(best_m, best_b, X_new, y_new)
    print(f"Dataset RS={rs} : Acc: {new_acc:.4f}, Prec: {new_prec:.4f}, Rec: {new_rec:.4f}, F1: {new_f1:.4f}")

    plot_dataset(axes[i], X_new, y_new, f'RS: {rs} | Acc: {new_acc:.2f}')
    x_new_vals = np.array([X_new[:, 0].min() - 1, X_new[:, 0].max() + 1])
    axes[i].plot(x_new_vals, best_m * x_new_vals + best_b, '--g', label='Exp 3 Cut')
plt.show()

# PART B: running brute force optimization on 2 new datasets
print("\nPart B: Full Brute-Force Otimization on 2 new dataset")
random_states_opt = [77, 88]
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle("New optimal lines for different datasets")

#running brute force optimization for 3 new datasets + printing results + plotting results
for i, rs in enumerate(random_states_opt):
    X_opt, y_opt = make_classification(n_samples=500, n_features=2, n_redundant=0, random_state=rs,
                                       n_informative=2, n_clusters_per_class=1, n_classes=2)

    opt_acc, opt_prec, opt_rec, opt_f1, opt_m, opt_b = optimize_line_bruteforce(X_opt, y_opt)
    print(f"Dataset RS={rs} Optimized : y = {opt_m:.2f}x + {opt_b:.2f}")
    print(f"Acc: {opt_acc:.4f}, Prec: {opt_prec:.4f}, Rec: {opt_rec:.4f}, F1: {opt_f1:.4f}")

    plot_dataset(axes2[i], X_opt, y_opt, f'RS: {rs} | Best Acc: {opt_acc:.2f}')
    x_opt_vals = np.array([X_opt[:, 0].min() - 1, X_opt[:, 0].max() + 1])
    axes2[i].plot(x_opt_vals, opt_m * x_opt_vals + opt_b, '--r', linewidth=2, label=f'y={opt_m:.1f}x+{opt_b:.1f}')
    axes2[i].legend()
plt.show()


#Experiment 5
#---------------------------------------------------------------------
#evalueate circle function (inside/outside circle)
def evaluate_circle(xc, yc, r, X, y):
    distances_sq = (X[:, 0] - xc) ** 2 + (X[:, 1] - yc) ** 2
    label = (distances_sq < r ** 2).astype(int)

    acc1 = accuracy_score(y, label)
    acc2 = accuracy_score(y, 1 - label)

    if acc2 > acc1:
        label = 1 - label
        acc = acc2
    else:
        acc = acc1

    prec = precision_score(y, label, zero_division=0)
    rec = recall_score(y, label, zero_division=0)
    f1 = f1_score(y, label, zero_division=0)

    return acc, prec, rec, f1

#function for brute force optimization but using circle evaluation instead of line evaluation
def optimize_circle_bruteforce(X, y, x_centers, y_centers, radii):
    best_acc, best_prec, best_rec, best_f1 = 0, 0, 0, 0
    best_xc, best_yc, best_r = 0, 0, 0

    for xc in x_centers:
        for yc in y_centers:
            for r in radii:
                acc, prec, rec, f1 = evaluate_circle(xc, yc, r, X, y)
                if acc > best_acc:
                    best_acc, best_prec, best_rec, best_f1 = acc, prec, rec, f1
                    best_xc, best_yc, best_r = xc, yc, r

    return best_acc, best_prec, best_rec, best_f1, best_xc, best_yc, best_r


print("\nEXPERIMENT 5: Circular decision boundary")

# PART A: circular cut on circular data
X_circ, y_circ = make_circles(n_samples=500, noise=0.15, factor=0.5, random_state=1)

x_centers = np.linspace(-0.5, 0.5, 20)
y_centers = np.linspace(-0.5, 0.5, 20)
radii = np.linspace(0.3, 1.2, 20)

best_acc_circ, best_prec_circ, best_rec_circ, best_f1_circ, best_xc, best_yc, best_r = optimize_circle_bruteforce(
    X_circ, y_circ, x_centers, y_centers, radii
)

# PART B: circular cut on linear data (the same data from experiment 1)
x_centers_lin = np.linspace(-2.0, 2.0, 20)
y_centers_lin = np.linspace(-2.0, 2.0, 20)
radii_lin = np.linspace(0.5, 4.0, 20)

best_acc_circ_lin, best_prec_circ_lin, best_rec_circ_lin, best_f1_circ_lin, best_xc_lin, best_yc_lin, best_r_lin = optimize_circle_bruteforce(
    X, y, x_centers_lin, y_centers_lin, radii_lin
)

#printing results
print(f"Optimized Circle (Circular Data): Center: ({best_xc:.2f}, {best_yc:.2f}), Radius: {best_r:.2f}")
print(f"Acc: {best_acc_circ:.4f}, Prec: {best_prec_circ:.4f}, Rec: {best_rec_circ:.4f}, F1: {best_f1_circ:.4f}")

print(f"\nOptimized Circle (Linear Data): Center: ({best_xc_lin:.2f}, {best_yc_lin:.2f}), Radius: {best_r_lin:.2f}")
print(f"Acc: {best_acc_circ_lin:.4f}, Prec: {best_prec_circ_lin:.4f}, Rec: {best_rec_circ_lin:.4f}, F1: {best_f1_circ_lin:.4f}")

#plotting results
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

#plotting results for circular data
plot_dataset(ax1, X_circ, y_circ, f'Optimized Circle on Circular Data (Acc: {best_acc_circ:.2f})')
circle_best = plt.Circle((best_xc, best_yc), best_r, color='green', fill=False, linestyle='--', linewidth=2)
ax1.add_patch(circle_best)

#plotting results for linear data
plot_dataset(ax2, X, y, f'Optimized Circle on Linear Data (Acc: {best_acc_circ_lin:.2f})')
circle_lin = plt.Circle((best_xc_lin, best_yc_lin), best_r_lin, color='red', fill=False, linestyle='--', linewidth=2)
ax2.add_patch(circle_lin)

plt.show()