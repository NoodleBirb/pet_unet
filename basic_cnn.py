import torch
from torch import nn
from torch.utils.data import DataLoader
from pet_dataset import PetDataset as PD

class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv1(x)
        encode_features = self.relu(x)
        pooled_features = self.pool(encode_features)
        return encode_features, pooled_features

def main():
    dataset = PD()
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    network = BasicCNN()

    dataiterator = iter(dataloader)
    first_batch = next(dataiterator)

    encode_features, pooled_features = network.eval()(first_batch[0])

    print(first_batch[0].shape) # 4, 3, 128, 128
    print(encode_features.shape) # 4, 8, 128, 128
    print(pooled_features.shape) # 4, 8, 64, 64

if __name__ == "__main__":
    main()