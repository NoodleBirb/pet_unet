from matplotlib.colors import ListedColormap

from pet_dataset import PetDataset as PD
from torch.utils.data import DataLoader
import torch
from torch import nn
from unet import UNet
from matplotlib import pyplot as plt
import numpy as np


def visualize_unet_output(batch_size, batch, output_tensor):
    # create 4 x 3 matplotlib figure to visualize the input images, ground-truth masks, and output logits
    fig, axs = plt.subplots(batch_size, 3, figsize=(12, 4 * batch_size))
    for i in range(batch_size):
        axs[i, 0].imshow(batch[0][i].permute(1, 2, 0).numpy())
        axs[i, 0].set_title("Input Image")
        axs[i, 0].axis('off')

        axs[i, 1].imshow(batch[1][i].squeeze().numpy(), cmap=ListedColormap(["green", "black", "yellow"]), vmin=1, vmax=3)
        axs[i, 1].set_title("Ground-truth Mask")
        axs[i, 1].axis('off')
    
        print("Output logit shape: ", output_tensor[i].shape)
        output_prediction = torch.argmax(output_tensor[i], dim=0).detach().numpy()
        print("Output prediction shape: ", output_prediction.shape)
        print("Unique values in output prediction: ", np.unique(output_prediction))
        axs[i, 2].imshow(output_prediction, cmap=ListedColormap(["green", "black", "yellow"]), vmin=0, vmax=2)
        axs[i, 2].set_title("Output Prediction")
        axs[i, 2].axis('off')

    plt.show()

def main():
    dataset = PD()
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    model = UNet(in_channels=3, out_channels=3)
    
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad(): # Disable gradient computation for inference

        dataiterator = iter(dataloader)
        first_batch = next(dataiterator)
        
        print("Input: ", first_batch[0].shape) # 4, 3, 128, 128
        output_tensor = model(first_batch[0])
        print("Output: ", output_tensor.shape) # 4, 3, 128, 128
        print("Learnable Parameters: ", sum(p.numel() for p in model.parameters() if p.requires_grad))
        
        # print input shape, ground-truth mask shape, output logit shape, minimum logit, maximum logit, and whether gradients are tracked
        print("Input shape: ", first_batch[0].shape)
        print("Ground-truth mask shape: ", first_batch[1].shape)
        print("Output logit shape: ", output_tensor.shape)
        print("Minimum logit: ", output_tensor.min().item())
        print("Maximum logit: ", output_tensor.max().item())
        print("Gradients tracked: ", output_tensor.requires_grad)
        
        visualize_unet_output(4, first_batch, output_tensor)

if __name__ == "__main__":
    main()