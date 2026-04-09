from sklearn.svm import SVC
from sklearn.datasets import make_moons

X, y = make_moons(n_samples=300, noise=0.2, random_state=42)

svm_model = SVC(kernel='rbf', gamma='scale')
svm_model.fit(X, y)
print("Training accuracy:", svm_model.score(X, y))

'''
Output(only console):
Training accuracy: 0.96
'''