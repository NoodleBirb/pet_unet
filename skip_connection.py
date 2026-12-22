from basic_cnn import BasicCNN
from pet_dataset import PetDataset as PD
import torch
from torch import nn
from torch.utils.data import DataLoader

class MiniUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = BasicCNN()
        self.deep_conv = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.activation = nn.ReLU()
        self.upsampler = nn.Upsample(scale_factor=2, mode='nearest')
        self.fusion_conv = nn.Conv2d(in_channels=24, out_channels=8, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        encode_features, pooled_features = self.encoder(x)
        deep_features = self.activation(self.deep_conv(pooled_features))
        upsampled_features = self.upsampler(deep_features)
        fused_features = torch.cat([encode_features, upsampled_features], dim=1)
        fused_conv_features = self.activation(self.fusion_conv(fused_features))
        
        return fused_conv_features


def main():
    dataset = PD()
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    model = MiniUNet()

    dataiterator = iter(dataloader)
    first_batch = next(dataiterator)
    
    print("Input: ", first_batch[0].shape) # 4, 3, 128, 128
    encode_features, pooled_features = model.encoder(first_batch[0])
    print("Encoder Features: ", encode_features.shape) # 4, 8, 128, 128
    print("Pooled Features: ", pooled_features.shape) # 4, 8, 64, 64
    deep_features = model.activation(model.deep_conv(pooled_features))
    print("Deep Features: ", deep_features.shape) # 4, 16, 64, 64
    upsampled_features = model.upsampler(deep_features)
    print("Upsampled Features: ", upsampled_features.shape) # 4, 16, 128, 128
    fused_features = torch.cat([encode_features, upsampled_features], dim=1)
    print("Fused Features: ", fused_features.shape) # 4, 24, 128, 128
    fused_conv_features = model.activation(model.fusion_conv(fused_features))
    print("Final Output: ", fused_conv_features.shape) # 4, 8, 128, 128
    print("Learnable Parameters: ", sum(p.numel() for p in model.parameters() if p.requires_grad))

    MiniUNet_final_output = model(first_batch[0])
    print("MiniUNet Final Output: ", MiniUNet_final_output.shape) # 4, 8, 128, 128

    print("Equivalent Output Check: ", torch.allclose(fused_conv_features, MiniUNet_final_output))

if __name__ == "__main__":
    main()