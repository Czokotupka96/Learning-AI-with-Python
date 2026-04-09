from tensorflow.keras.datasets import cifar10
import matplotlib.pyplot as plt
import numpy as np

(Xc_train, yc_train), (Xc_test, yc_test) = cifar10.load_data()
print("CIFAR-10 train shape:", Xc_train.shape)
print("CIFAR-10 label shape:", yc_train.shape)

fig, axes = plt.subplots(5, 5, figsize=(15, 15))
axes = axes.flatten()

num = 25
offset = 0 

for i in range(num):
    img = Xc_train[i + offset]
    label = yc_train[i + offset][0]
    
    axes[i].imshow(img)
    axes[i].set_title(f"Class: {label}")
    axes[i].axis('off')


plt.tight_layout()
plt.show()