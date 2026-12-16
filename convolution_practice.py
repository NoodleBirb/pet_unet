import torch

from pet_dataset import PetDataset as PD

def retrieve_photo(index):
    """
    Retrieve a pet photo and its corresponding mask from the dataset.
    
    Args:
        file_name (str): The name of the pet image file (without extension).

    Returns:
        tuple: A tuple containing the pet photo and its corresponding mask.
    """
    dataset = PD()
    return dataset[index]

def display_new_photo(rgb_image, grayscale_image, batched_image):
    """
    Display the original RGB image, the grayscale image, and the batched image side by side.
    
    Args:
        rgb_image (torch.Tensor): The original RGB image tensor.
        grayscale_image (torch.Tensor): The grayscale image tensor.
        batched_image (torch.Tensor): The batched image tensor after convolution.
    """
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    axs[0].imshow(rgb_image.permute(1, 2, 0).numpy())
    axs[0].set_title("Original RGB Image")
    axs[0].axis('off')
    
    axs[1].imshow(grayscale_image.squeeze().numpy(), cmap='gray')
    axs[1].set_title("Grayscale Image")
    axs[1].axis('off')
    
    axs[2].imshow(batched_image.squeeze().detach().numpy(), cmap='gray')
    axs[2].set_title("Batched Image After Convolution")
    axs[2].axis('off')
    
    plt.show()
    
    
def main():
    abyssinian_photo, abyssinian_mask = retrieve_photo(0)  # Retrieve the first photo and mask from the dataset

    abyssinian_to_grayscale = abyssinian_photo.mean(dim=0, keepdim=True)  # Convert to grayscale by averaging across channels

    print("Abyssinian Photo:")
    print(f"Shape: {abyssinian_to_grayscale.shape}, Dtype: {abyssinian_to_grayscale.dtype}, Min: {abyssinian_to_grayscale.min()}, Max: {abyssinian_to_grayscale.max()}")
    print("Abyssinian Mask:")
    print(f"Shape: {abyssinian_mask.shape}, Dtype: {abyssinian_mask.dtype}")

    basic_kernel = torch.tensor([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 3, 3)

    convoluted_photo = torch.nn.functional.conv2d(abyssinian_to_grayscale.unsqueeze(0), basic_kernel, padding=0)  # Add batch dimension and apply convolution

    print("Convoluted Photo:")
    print(f"Shape: {convoluted_photo.shape}, Dtype: {convoluted_photo.dtype}, Min: {convoluted_photo.min()}, Max: {convoluted_photo.max()}")

    display_new_photo(abyssinian_photo, abyssinian_to_grayscale, convoluted_photo)  # Display the original, grayscale, and convoluted images

if __name__ == "__main__":
    main()