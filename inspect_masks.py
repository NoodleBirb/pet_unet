from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def load_cat():
    """ Loads a cat image and returns it as a numpy array. """
    cat = Image.open("cat.jpg")
    return np.array(cat)

def load_dog():
    """ Loads a dog image and returns it as a numpy array. """
    dog = Image.open("dog.jpg")
    return np.array(dog)

def load_mask(mask_path):
    """
    Load a mask image and convert it to a numpy array.
    
    Args:
        mask_path (str): Path to the mask image file.
        
    Returns:
        numpy.ndarray: The mask as a numpy array.
    """
    mask = Image.open(mask_path)
    return np.array(mask)

def print_pixels(mask_array):
    """
    Print the pixel values of the mask array.
    
    Args:
        mask_array (numpy.ndarray): The mask as a numpy array.
    """
    print("Mask pixel values:")
    print(mask_array)
    
def display_mask(mask_array):
    """
    Display the mask using matplotlib.
    
    Args:
        mask_array (numpy.ndarray): The mask as a numpy array.
    """
    plt.imshow(mask_array)
    plt.axis('off')  # Hide axes
    plt.show()

animal_color = [0, 255, 0]  # RGB for green
unknown_color =  [255, 255, 0]  # RGB for yellow
empty_color = [0, 0, 0]  # RGB for black