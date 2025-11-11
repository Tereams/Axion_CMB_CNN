import matplotlib.pyplot as plt
import numpy as np

def show_sample(path):
    img = np.load(path)
    plt.imshow(img, cmap='inferno')
    plt.title("Synthetic Birefringence Map")
    plt.colorbar()
    plt.show()
