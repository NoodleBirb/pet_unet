from PIL import Image
from matplotlib import image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch

RESIZE_WIDTH = 128
RESIZE_HEIGHT = 128

def load_pet(file_name):
    """ Loads a pet image from ~/data/images and returns it as a tensor. 
    
    Args:
        file_name (str): Path to the pet image file.
        
    Returns:
        torch.Tensor: The pet image as a float32 tensor.
    """
    pet = Image.open("data/images/" + file_name + '.jpg')
    
    pet_resized = pet.resize((RESIZE_WIDTH, RESIZE_HEIGHT), resample=Image.BILINEAR)  # Resize to (128, 128)
    
    pet_as_np = np.array(pet_resized)
    pet_tensor =  torch.from_numpy(pet_as_np).permute(2, 0, 1)  # Convert to (C, H, W) format
    return pet_tensor.float() / 255.0  # Normalize to [0, 1] range

def load_mask(file_name):
    """
    Load a mask image and convert it to a tensor.
    
    Args:
        file_name (str): Path to the mask image file.
        
    Returns:
        torch.Tensor: The mask as a int64 tensor.
    """
    mask = Image.open("data/annotations/trimaps/" + file_name +'.png')
    
    mask_resized = mask.resize((RESIZE_WIDTH, RESIZE_HEIGHT), resample=Image.NEAREST)  # Resize to (128, 128)
    
    mask_as_np = np.array(mask_resized)
    mask_tensor = torch.from_numpy(mask_as_np)
    return mask_tensor.long()

def print_tensor_info(pet_image, pet_mask):
    print("Image: ")
    print(f"Shape: {pet_image.shape}, Dtype: {pet_image.dtype}, Min: {pet_image.min()}, Max: {pet_image.max()}")

    # Print shape. dtype, and unique values of the loaded mask image
    print("Mask: ")
    print(f"Shape: {pet_mask.shape}, Dtype: {pet_mask.dtype}")
    print(f"Unique values: {torch.unique(pet_mask)}")

def display_mask_and_pet(pet_image, pet_mask):
    """
    Display the pet image and its corresponding mask side by side.
    
    Args:
        pet_image (torch.Tensor): The pet image as a tensor.
        pet_mask (torch.Tensor): The mask as a tensor.
    """
    
    animal_color = "green"  # RGB for green
    unknown_color =  "yellow"  # RGB for yellow
    empty_color = "black"  # RGB for black

    # Convert tensors to numpy arrays for display
    image_np = pet_image.permute(1, 2, 0).numpy()  # Convert to (H, W, C) format
    mask_np = pet_mask.numpy()

    # Create a custom colormap for the mask
    cmap = ListedColormap([animal_color, empty_color, unknown_color])  # Assuming 1=foreground, 2=background, 3=boundary

    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.title("Pet Image")
    plt.imshow(image_np)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Mask")
    plt.imshow(mask_np, cmap=cmap)
    plt.imshow(image_np, alpha=0.5)  # Overlay the pet image with some transparency
    plt.axis('off')

    plt.show()

def main():
    abyssinian_image = load_pet("Abyssinian_1")
    abyssinian_mask = load_mask("Abyssinian_1")
    chihuahua_image = load_pet("chihuahua_1")
    chihuahua_mask = load_mask("chihuahua_1")
    
    print_tensor_info(abyssinian_image, abyssinian_mask)  # Example usage with a specific pet image name
    print_tensor_info(chihuahua_image, chihuahua_mask)  # Example usage with another pet image name
    display_mask_and_pet(abyssinian_image, abyssinian_mask)  # Example usage with a specific pet image name
    display_mask_and_pet(chihuahua_image, chihuahua_mask)  # Example usage with another pet image name

if __name__ == "__main__":
    main()