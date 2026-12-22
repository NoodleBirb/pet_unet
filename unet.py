import torch
from torch import nn
from pet_dataset import PetDataset as PD
from unet_blocks import EncoderBlock, DecoderBlock, DoubleConv, doubleconv_calc_parameters

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.encode1 = EncoderBlock(in_channels, 16)
        self.encode2 = EncoderBlock(16, 32)
        self.encode3 = EncoderBlock(32, 64)
        
        self.bottleneck = DoubleConv(64, 128)
        
        self.decode3 = DecoderBlock(128, 64, 64)
        self.decode2 = DecoderBlock(64, 32, 32)
        self.decode1 = DecoderBlock(32, 16, 16)
        
        self.classification_layer = nn.Conv2d(16, out_channels, kernel_size=1)
    
    def forward(self, x):
        skip1_features, pooled1_features = self.encode1(x)
        skip2_features, pooled2_features = self.encode2(pooled1_features)
        skip3_features, pooled3_features = self.encode3(pooled2_features)
        
        bottleneck_features = self.bottleneck(pooled3_features)
        
        upsampled3_features = self.decode3(bottleneck_features, skip3_features)
        upsampled2_features = self.decode2(upsampled3_features, skip2_features)
        upsampled1_features = self.decode1(upsampled2_features, skip1_features)
        
        raw_logits = self.classification_layer(upsampled1_features)
        return raw_logits

def calculate_unet_parameters(in_channels, out_channels):
    # Calculate the total number of learnable parameters in the UNet model
    total_params = 0
    total_params += doubleconv_calc_parameters(in_channels, 16)  # encode1
    total_params += doubleconv_calc_parameters(16, 32)           # encode2
    total_params += doubleconv_calc_parameters(32, 64)           # encode3
    total_params += doubleconv_calc_parameters(64, 128)          # bottleneck
    total_params += doubleconv_calc_parameters(128 + 64, 64)     # decode3
    total_params += doubleconv_calc_parameters(64 + 32, 32)      # decode2
    total_params += doubleconv_calc_parameters(32 + 16, 16)      # decode1
    total_params += out_channels * (16 * 1 * 1 + 1)              # classification layer (+1 for bias)
    
    return total_params

def test_unet(batch_size, in_channels, out_channels, height, width):
    print(f"Testing UNet with input shape: ({batch_size}, {in_channels}, {height}, {width}) and output channels: {out_channels}")
    input_tensor = torch.randn(batch_size, in_channels, height, width)
    unet_model = UNet(in_channels=in_channels, out_channels=out_channels)
    assert unet_model.requires_grad_, "Expected UNet model to require gradients, but it does not."
    
    output_tensor = unet_model(input_tensor)
    assert output_tensor.shape == (batch_size, out_channels, height, width), f"Expected shape ({batch_size}, {out_channels}, {height}, {width}), but got {output_tensor.shape}" 
    print("Output shape: ", output_tensor.shape)
    assert torch.isfinite(output_tensor).all(), f"Expected finite values, but got {output_tensor}"
    assert output_tensor.dtype == torch.float32, f"Expected all elements to be of dtype torch.float32, but got {output_tensor.dtype}"

    expected_params = (
        calculate_unet_parameters(in_channels, out_channels)
    )
    actual_params = sum(p.numel() for p in unet_model.parameters())
    assert actual_params == expected_params, f"Expected {expected_params} parameters, but got {actual_params}"
    print("Parameter count check passed: ", actual_params)
    
def main():
    test_unet(batch_size=4, in_channels=3, out_channels=3, height=128, width=128)
    test_unet(batch_size=1, in_channels=3, out_channels=3, height=128, width=128)
    test_unet(batch_size=2, in_channels=3, out_channels=3, height=128, width=192)
    test_unet(batch_size=2, in_channels=3, out_channels=5, height=128, width=128)

if __name__ == "__main__":
    main()