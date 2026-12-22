import numpy as np

from pet_dataset import PetDataset as PD
from unet import UNet
from torch.utils.data import DataLoader
import torch
from torch import nn
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def visualize_loss_heatmap(batch, batch_size, output_tensor, loss_tensor):
    # use inferno colormop for the heatmap
    inferno = ListedColormap(plt.cm.inferno(np.linspace(0, 1, 256)))
    
    # create batch_size x 4 matplotlib figure to visualize the input images, ground-truth masks, output logits, and loss heatmaps
    fig, axs = plt.subplots(batch_size, 4, figsize=(16, 4 * batch_size))
    for i in range(batch_size):
        axs[i, 0].imshow(batch[0][i].permute(1, 2, 0).numpy())
        axs[i, 0].set_title("Input Image")
        axs[i, 0].axis('off')

        axs[i, 1].imshow(batch[1][i].squeeze().numpy(), cmap=ListedColormap(["green", "black", "yellow"]), vmin=0, vmax=2)
        axs[i, 1].set_title("Ground-truth Mask")
        axs[i, 1].axis('off')
    
        output_prediction = torch.argmax(output_tensor[i], dim=0).detach().numpy()
        axs[i, 2].imshow(output_prediction, cmap=ListedColormap(["green", "black", "yellow"]), vmin=0, vmax=2)
        axs[i, 2].set_title("Output Prediction")
        axs[i, 2].axis('off')

        # visualize the loss heatmap with color bar without automatically scaling the color bar to the min and max of the loss heatmap, but instead use the min and max of the entire loss_tensor
        loss_min = loss_tensor.min().item()
        loss_max = loss_tensor.max().item()
        loss_heatmap = loss_tensor[i].detach().numpy()
        im = axs[i, 3].imshow(loss_heatmap, cmap=inferno, vmin=loss_min, vmax=loss_max)
        axs[i, 3].set_title("Loss Heatmap")
        axs[i, 3].axis('off')
        # add color bar to the right of the heatmap
        cbar = fig.colorbar(im, ax=axs[i, 3], fraction=0.046, pad=0.04)
    
    plt.show()  
    

def main():
    dataset = PD()
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    model = UNet(in_channels=3, out_channels=3)
    
    dataiterator = iter(dataloader)
    first_batch = next(dataiterator)
    
    model.eval()  # Set the model to evaluation mode
    output_tensor = model(first_batch[0])
    
    print("Input shape: ", first_batch[0].shape)
    print("Ground-truth mask shape: ", first_batch[1].shape)
    print("Output logit shape: ", output_tensor.shape)
    print("Logit dtype: ", output_tensor.dtype)
    print("Gradients tracked: ", output_tensor.requires_grad)
    
    loss = nn.CrossEntropyLoss()(output_tensor, first_batch[1])
    print("Loss Shape: ", loss.shape)
    print("Cross-entropy loss: ", loss.item())
    
    loss_none = nn.CrossEntropyLoss(reduction='none')(output_tensor, first_batch[1])
    print("Loss None Shape: ", loss_none.shape)
    print("Cross-entropy loss (none): ", loss_none)
    
    assert torch.allclose(loss, loss_none.mean()), f"Expected loss {loss.item()} to equal mean of loss_none {loss_none.mean().item()}"

    visualize_loss_heatmap(first_batch, 4, output_tensor, loss_none)

if __name__ == "__main__":
    main()
