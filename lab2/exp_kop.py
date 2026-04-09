
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score

# Generate synthetic 2D data with two areas
X, y = make_classification(n_features=2, n_redundant=0, random_state=118,
                           n_informative=2, n_clusters_per_class=1, n_classes=2)

######################################
# EX1: Plot the data using scatter
######################################

plt.figure(figsize=(9,9))
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.show()

######################################
# EX2: modify the example below for a single linear curve (y = slope*x + offset) cut
# use the following ranges in search for the parameters:
slopes = np.linspace(-5, 5, 200)
offsets = np.linspace(X[:, 1].min()-5, X[:, 1].max()+5, 200)

# Define a function to calculate accuracy of the cuts
def evaluate_cuts(threshold_x, threshold_y, X, y):
    # Here we have four options, how to apply the cuts and we choose
    # the best one
    acc = np.zeros(4)

    cuts_x = X[:, 0] > threshold_x
    cuts_y = X[:, 1] > threshold_y
    labels = np.where(cuts_x & cuts_y, 0, 1)
    acc[0] = accuracy_score(y, labels)

    cuts_x = X[:, 0] < threshold_x
    cuts_y = X[:, 1] < threshold_y
    labels = np.where(cuts_x & cuts_y, 0, 1)
    acc[1] = accuracy_score(y, labels)

    cuts_x = X[:, 0] > threshold_x
    cuts_y = X[:, 1] < threshold_y
    labels = np.where(cuts_x & cuts_y, 0, 1)
    acc[2] = accuracy_score(y, labels)

    cuts_x = X[:, 0] < threshold_x
    cuts_y = X[:, 1] > threshold_y
    labels = np.where(cuts_x & cuts_y, 0, 1)
    acc[3] = accuracy_score(y, labels)

    return np.max(acc)

# Perform grid search to find the best thresholds
best_score = 0
best_thresholds = (0, 0)
for tx in np.linspace(X[:, 0].min(), X[:, 0].max(), 100):
    for ty in np.linspace(X[:, 1].min(), X[:, 1].max(), 100):
        score = evaluate_cuts(tx, ty, X, y)
        if score > best_score:
            best_score = score
            #print("Best score: ",score)
            best_thresholds = (tx, ty)

# Get the best thresholds
threshold_x, threshold_y = best_thresholds

plt.figure(figsize=(9,9))
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.axvline(threshold_x)
plt.axhline(threshold_y)
plt.show()

######################################

best_score = 0
best_thresholds = (0, 0)

for a in slopes:
    for b in offsets:
        acc = np.zeros(2)
        labels = np.where(a*X[:, 0] + b > X[:, 1], 0, 1)
        acc[0] = accuracy_score(y, labels)
        labels = np.where(a*X[:, 0] + b < X[:, 1], 0, 1)
        acc[1] = accuracy_score(y, labels)

        if (acc[0] > best_score or acc[1] > best_score):
            best_score = max(acc[0], acc[1])
            best_thresholds = (a, b)

a, b = best_thresholds

######################################
# EX3: Print the line equation + plot the optimized linear cut on the scatter plot
######################################

x_line = np.linspace(min(X[:, 0]), max(X[:, 0]), 100)
y_line = [a * i + b for i in x_line]

plt.figure(figsize=(9,9))
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.plot(x_line, y_line, '-', label=f'y = {a:2f} x + {b:2f}, acc = {best_score}')
plt.legend()
plt.show()
plt.savefig("linear.png")

######################################
# EX4: Test your code against other datasets (change random_state number in make_classification func)
######################################

X, y = make_classification(n_features=2, n_redundant=0, random_state=122,
                           n_informative=2, n_clusters_per_class=1, n_classes=2, n_samples=200)

best_score = 0
best_thresholds = (0, 0)

for a in slopes:
    for b in offsets:
        acc = np.zeros(2)
        labels = np.where(a*X[:, 0] + b > X[:, 1], 0, 1)
        acc[0] = accuracy_score(y, labels)
        labels = np.where(a*X[:, 0] + b < X[:, 1], 0, 1)
        acc[1] = accuracy_score(y, labels)

        if (acc[0] > best_score or acc[1] > best_score):
            best_score = max(acc[0], acc[1])
            best_thresholds = (a, b)

a, b = best_thresholds

x_line = np.linspace(min(X[:, 0]), max(X[:, 0]), 100)
y_line = [a * i + b for i in x_line]

plt.figure(figsize=(9,9))
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.plot(x_line, y_line, '-', label=f'y = {a:2f} x + {b:2f}, acc = {best_score}')
plt.legend()
plt.show()
plt.savefig("linear_new.png")

######################################
# EX5*: Try to implement circular cut with three parameters: radius + x and y positions of the centre of the circle
######################################

X, y = make_classification(n_features=2, n_redundant=0, random_state=110,
                           n_informative=2, n_clusters_per_class=1, n_classes=2)

radius = np.linspace(0, 5, 20)
center_x = np.linspace(-5, 5, 20)
center_y = np.linspace(-5, 5, 20)

best_score = 0
best_thresholds = (0, 0, 0)

for r in radius:
    for Sx in center_x:
        for Sy in center_y:
            acc = np.zeros(2)
            labels = np.where(np.sqrt((Sx - X[:, 0])**2 + (Sy - X[:, 1])**2) < r, 0, 1)
            acc[0] = accuracy_score(y, labels)
            labels = np.where(np.sqrt((Sx - X[:, 0])**2 + (Sy - X[:, 1])**2) > r, 0, 1)
            acc[1] = accuracy_score(y, labels)

            if (acc[0] > best_score or acc[1] > best_score):
                best_score = max(acc[0], acc[1])
                best_thresholds = (r, Sx, Sy)

R, Sx, Sy =  best_thresholds

print('radius = ', R, " (x, y) = ", Sx, Sy)
print("acc = ", best_score)

plt.figure(figsize=(12,12))
plt.scatter(X[:, 0], X[:, 1], c=y)
c = plt.Circle((Sx, Sy), R, alpha=0.3)
plt.gca().add_artist(c)
plt.show()
plt.savefig("circle.png")
