from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import pet_dataset as pd
import torch
from torch.utils.data import DataLoader

def display_batch(batch):
    """
    Display a batch of pet images and their corresponding masks.
    
    Args:
        batch (tuple): A tuple containing a batch of pet images and masks.
    """
    images, masks = batch
    batch_size = images.size(0)
    
    fig, axs = plt.subplots(batch_size, 2, figsize=(10, 5 * batch_size))
    for i in range(batch_size):
        axs[i, 0].imshow(images[i].permute(1, 2, 0).numpy())
        axs[i, 0].set_title("Pet Image")
        axs[i, 0].axis('off')
        
        axs[i, 1].imshow(masks[i].numpy(), cmap=ListedColormap(["green", "black", "yellow"]))
        axs[i, 1].imshow(images[i].permute(1, 2, 0).numpy(), alpha=0.5)  # Overlay the pet image with some transparency
        axs[i, 1].set_title("Mask")
        axs[i, 1].axis('off')
        
    plt.show()

def main():
    image_dir = "data/images"
    mask_dir = "data/annotations/trimaps"
    training_path = "data/annotations"
    resize_width = 128
    resize_height = 128

    dataset = pd.PetDataset(image_dir, mask_dir, training_path, resize_width, resize_height)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)  # Set num_workers to 0 for Windows compatibility

    dataiterator = iter(dataloader)
    first_batch = next(dataiterator)
    print("Dataset Length:", len(dataset))
    print("DataLoader Length:", len(dataloader))
    
    print("Images:")
    print(f"Shape: {first_batch[0].shape}, Dtype: {first_batch[0].dtype}")
    
    print("Masks:")
    print(f"Shape: {first_batch[1].shape}, Dtype: {first_batch[1].dtype}", f"Unique values: {torch.unique(first_batch[1])}")

    display_batch(first_batch)
    
if __name__ == "__main__":
    main()