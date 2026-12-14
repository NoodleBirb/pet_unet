from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def load_pet(file_name):
    """ Loads a pet image from ~/data/images and returns it as a numpy array. """
    pet = Image.open("data/images/" + file_name + '.jpg')
    return np.array(pet)

def load_mask(file_name):
    """
    Load a mask image and convert it to a numpy array.
    
    Args:
        file_name (str): Path to the mask image file.
        
    Returns:
        numpy.ndarray: The mask as a numpy array.
    """
    mask = Image.open("data/annotations/trimaps/" + file_name +'.png')
    return np.array(mask)

def print_pixels(mask_array):
    """
    Print the pixel values of the mask array.
    
    Args:
        mask_array (numpy.ndarray): The mask as a numpy array.
    """
    print("Mask pixel values:")
    print(mask_array)

def print_dims(image_array):
    """
    Print the dimensions of an image array.
    
    Args:
        image_array (numpy.ndarray): The image as a numpy array.
    """
    print("Image dimensions:", image_array.shape)

def get_unique_pixel_values(mask_array):
    """
    Get the unique pixel values in the mask array.
    
    Args:
        mask_array (numpy.ndarray): The mask as a numpy array.
        
    Returns:
        numpy.ndarray: Unique pixel values in the mask.
    """
    unique_values = np.unique(mask_array)
    return unique_values

def print_unique_pixel_values(unique_values):
    """
    Print the unique pixel values in the mask array.
    
    Args:
        unique_values (numpy.ndarray): Unique pixel values in the mask.
    """
    print("Unique pixel values in the mask:")
    print(unique_values)

def display_image(image_array):
    """
    Display the image using matplotlib.
    
    Args:
        image_array (numpy.ndarray): The image as a numpy array.
    """
    plt.imshow(image_array)
    plt.axis('off')  # Hide axes
    plt.show()
    
def display_mask(mask_array, cmap):
    """
    Display the mask using matplotlib, and assign each unique pixel value a specific color.
    
    Args:
        mask_array (numpy.ndarray): The mask as a numpy array.
        cmap (matplotlib.colors.ListedColormap, optional): The colormap to use for the mask.
    """

    plt.imshow(mask_array, cmap=cmap)
    plt.axis('off')  # Hide axes
    plt.show()

def graph_pet_and_mask(image_array, mask_array, cmap):
    """
    Display the pet image and its corresponding mask side by side.
    
    Args:
        image_array (numpy.ndarray): The pet image as a numpy array.
        mask_array (numpy.ndarray): The mask as a numpy array.
        cmap (matplotlib.colors.ListedColormap, optional): The colormap to use for the mask.
    """
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    
    axs[0].imshow(image_array)
    axs[0].set_title('Pet Image')
    axs[0].axis('off')  # Hide axes
    
    axs[1].imshow(mask_array, cmap=cmap)
    axs[1].imshow(image_array, alpha=0.5)  # Overlay the pet image with some transparency
    axs[1].set_title('Mask')
    axs[1].axis('off')  # Hide axes
    
    plt.show()

def display_mask_and_pet(pet_name):

    animal_color = [0, 255, 0]  # RGB for green
    unknown_color =  [255, 255, 0]  # RGB for yellow
    empty_color = [0, 0, 0]  # RGB for black

    cmap = ListedColormap([animal_color, empty_color, unknown_color])

    pet_image = load_pet(pet_name)
    pet_mask = load_mask(pet_name)

    print(pet_name +" image:")
    #print_pixels(pet_image)
    print_dims(pet_image)
    print(pet_name +" mask:")
    #print_pixels(pet_mask)
    print_dims(pet_mask)

    unique_values = get_unique_pixel_values(pet_mask)
    print_unique_pixel_values(unique_values)

    # Display the pet image and mask concurrently
    graph_pet_and_mask(pet_image, pet_mask, cmap)



def main():
    # Example usage with specific pet names
    display_mask_and_pet("Abyssinian_1")
    display_mask_and_pet("chihuahua_1")

if __name__ == "__main__":
    main()