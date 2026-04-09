from sklearn.datasets import make_moons
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
linear_model = LogisticRegression()

X, y = make_moons(n_samples=300, noise=0.2, random_state=42)

linear_model.fit(X, y)
print("Training accuracy:", linear_model.score(X, y))

'''
Output (only console):
Training accuracy: 0.8633333333333333
'''