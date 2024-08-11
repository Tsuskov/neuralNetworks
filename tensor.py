import numpy as np
import matplotlib.pyplot as plt

# Erstelle einen Beispiel-Tensor
tensor = np.array([
    [
        [[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]],
        [[255, 255, 0], [0, 255, 255], [255, 0, 255], [128, 128, 128]],
        [[128, 0, 0], [0, 128, 0], [0, 0, 128], [128, 128, 0]],
        [[0, 128, 128], [128, 0, 128], [128, 128, 128], [255, 255, 255]]
    ],
    [
        [[0, 0, 0], [255, 255, 255], [128, 128, 128], [0, 0, 0]],
        [[0, 0, 0], [128, 128, 128], [255, 255, 255], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [255, 255, 255], [128, 128, 128], [0, 0, 0]]
    ],
    [
        [[128, 0, 0], [128, 0, 0], [128, 0, 0], [128, 0, 0]],
        [[128, 128, 0], [128, 128, 0], [128, 128, 0], [128, 128, 0]],
        [[0, 128, 0], [0, 128, 0], [0, 128, 0], [0, 128, 0]],
        [[0, 0, 128], [0, 0, 128], [0, 0, 128], [0, 0, 128]]
    ]
])

def visualize_tensor(tensor):
    batch_size, height, width, channels = tensor.shape
    
    fig, axes = plt.subplots(1, batch_size, figsize=(batch_size * 5, 5))
    
    for i in range(batch_size):
        axes[i].imshow(tensor[i])
        axes[i].set_title(f'Bild {i+1}')
        axes[i].axis('off')
    
    plt.show()

visualize_tensor(tensor)
