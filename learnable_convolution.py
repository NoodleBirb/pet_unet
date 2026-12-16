from pet_dataset import PetDataset as PD
import torch
from torch import nn
import matplotlib.pyplot as plt

def visualize_feature_maps(image, conv_layer):
    """
    Visualize the feature maps produced by a convolutional layer for a given input image in a 2x4 grid.
    
    Args:
        image (torch.Tensor): The input image.
        conv_layer (torch.nn.Conv2d): The convolutional layer.
    """
    # assumes 8 feature maps
    feature_maps = conv_layer(image)
    fig, axs = plt.subplots(2, 4, figsize=(12, 6))
    for i in range(8):
        axs[i // 4, i % 4].imshow(feature_maps[0, i].detach().numpy(), cmap='gray')
        axs[i // 4, i % 4].set_title(f"Feature Map {i+1}")
        axs[i // 4, i % 4].axis('off')

    plt.show()
    
def main():
    dataset = PD()

    abyssinian_photo, abyssinian_mask = dataset[0]  # Retrieve the first photo and mask from the dataset

    # add batch dimension to abyssinian_photo and abyssinian_mask
    abyssinian_photo = abyssinian_photo.unsqueeze(0)
    abyssinian_mask = abyssinian_mask.unsqueeze(0)

    print("Abyssinian Photo:")
    print(f"Shape: {abyssinian_photo.shape}, Dtype: {abyssinian_photo.dtype}")

    print("Abyssinian Mask:")
    print(f"Shape: {abyssinian_mask.shape}, Dtype: {abyssinian_mask.dtype}, Unique values: {torch.unique(abyssinian_mask)}")

    conv_layer = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1, bias=True)

    # print the input shape, output shape, weight tensor shape, bias tensor shape, # learnable parameters, and weights belonging to the first filter
    print("Convolution Layer:")
    print(f"Input Shape: {abyssinian_photo.shape}, Output Shape: {conv_layer(abyssinian_photo).shape}, weight tensor Shape: {conv_layer.weight.shape}, Bias tensor Shape: {conv_layer.bias.shape}, Learnable Parameters: {sum(p.numel() for p in conv_layer.parameters())}")
    print(f"Weights of the first filter: \n{conv_layer.weight[0].detach().numpy()}")

    visualize_feature_maps(abyssinian_photo, conv_layer)  # Visualize the feature maps produced by the convolutional layer

if __name__ == "__main__":
    main()