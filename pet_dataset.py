import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset

class PetDataset(Dataset):
    def __init__(self, image_dir="data/images", mask_dir="data/annotations/trimaps", training_path="data/annotations", resize_width=128, resize_height=128, *, split="trainval"):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.training_path = training_path
        self.resize_width = resize_width
        self.resize_height = resize_height
        self.image_names = []
        if split not in ("trainval", "test"):
            raise ValueError("split must be 'trainval' or 'test'")
        split_path = os.path.join(training_path, f"{split}.txt")
        with open(split_path, 'r') as f:
            # first column of each line is the image name without extension
            for line in f:
                self.image_names.append(line.split()[0])

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = os.path.join(self.image_dir, img_name + '.jpg')
        mask_path = os.path.join(self.mask_dir, img_name + '.png')

        pet = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        pet_resized = pet.resize((self.resize_width, self.resize_height), resample=Image.BILINEAR)  # Resize to (resize_width, resize_height)
        
        pet_as_np = np.array(pet_resized)
        pet_tensor =  torch.from_numpy(pet_as_np).permute(2, 0, 1)  # Convert to (C, H, W) format
        pet_tensor = pet_tensor.float() / 255.0  # Normalize to [0, 1] range
        
        mask_resized = mask.resize((self.resize_width, self.resize_height), resample=Image.NEAREST)  # Resize to (resize_width, resize_height)
        mask_as_np = np.array(mask_resized)
        mask_tensor = torch.from_numpy(mask_as_np).long()  # Convert to long tensor
        
        # subtract 1 from mask_tensor to convert values from {1, 2, 3} to {0, 1, 2}
        mask_tensor = mask_tensor - 1

        return pet_tensor, mask_tensor

def main():
    image_dir = "data/images"
    mask_dir = "data/annotations/trimaps"
    training_path = "data/annotations"
    resize_width = 128
    resize_height = 128

    dataset = PetDataset(image_dir, mask_dir, training_path, resize_width, resize_height)
    # Example usage: Get the first item from the dataset
    print(len(dataset))
    pet_tensor, mask_tensor = dataset[0]
    print("Pet tensor shape:", pet_tensor.shape)
    print("Pet tensor dtype:", pet_tensor.dtype)
    print("Mask tensor shape:", mask_tensor.shape)
    print("Mask tensor dtype:", mask_tensor.dtype)
    print("Unique values in mask tensor:", torch.unique(mask_tensor))

if __name__ == "__main__":
    main()
