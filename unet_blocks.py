from torch import nn
import torch

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.double_conv(x)

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        skip_features = self.double_conv(x)
        pooled_x = self.pool(skip_features)
        return skip_features, pooled_x

class DecoderBlock(nn.Module):
    def __init__(self, deep_channels, skip_channels, desired_out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.double_conv = DoubleConv(deep_channels + skip_channels, desired_out_channels)

    def forward(self, deep_features, skip_features):
        upsampled = self.upsample(deep_features)
        fused_channels = torch.cat([upsampled, skip_features], dim=1)
        fusion_features = self.double_conv(fused_channels)
        return fusion_features

def doubleconv_calc_parameters(in_channels, out_channels):
    # Calculate the number of learnable parameters in a DoubleConv block
    conv1_params = out_channels * (in_channels * 3 * 3 + 1)  # +1 for bias
    conv2_params = out_channels * (out_channels * 3 * 3 + 1)  # +1 for bias
    total_params = conv1_params + conv2_params
    return total_params


def test_double_conv(batch_size, in_channels, out_channels, height, width):
    print(f"Testing DoubleConv with input shape: ({batch_size}, {in_channels}, {height}, {width}) and output channels: {out_channels}")
    input_tensor = torch.randn(batch_size, in_channels, height, width)
    double_conv_layer = DoubleConv(in_channels=in_channels, out_channels=out_channels)
    
    assert double_conv_layer.double_conv[0].in_channels == in_channels, f"Expected in_channels {in_channels}, but got {double_conv_layer.double_conv[0].in_channels}"
    assert double_conv_layer.double_conv[0].out_channels == out_channels, f"Expected out_channels {out_channels}, but got {double_conv_layer.double_conv[0].out_channels}"
    assert double_conv_layer.double_conv[2].in_channels == out_channels, f"Expected in_channels {out_channels}, but got {double_conv_layer.double_conv[2].in_channels}"
    assert double_conv_layer.double_conv[2].out_channels == out_channels, f"Expected out_channels {out_channels}, but got {double_conv_layer.double_conv[2].out_channels}"
    
    output_tensor = double_conv_layer(input_tensor)
    assert output_tensor.shape == (batch_size, out_channels, height, width), f"Expected shape ({batch_size}, {out_channels}, {height}, {width}), but got {output_tensor.shape}" 
    print("Output shape: ", output_tensor.shape)     
    
    # other tests
    assert output_tensor.min() >= 0, "Output contains negative values, which is unexpected after ReLU activation."
    
    expected_param_count = doubleconv_calc_parameters(in_channels, out_channels)
    actual_param_count = sum(p.numel() for p in double_conv_layer.parameters())
    assert actual_param_count == expected_param_count, f"Expected {expected_param_count} parameters, but got {actual_param_count}"
    print("Parameter count check passed: ", actual_param_count)
    
    print("Model Architecture: ", double_conv_layer)
    return output_tensor

def test_encode_block(batch_size, in_channels, out_channels, height, width):
    print(f"Testing EncoderBlock with input shape: ({batch_size}, {in_channels}, {height}, {width}) and output channels: {out_channels}")
    input_tensor = torch.randn(batch_size, in_channels, height, width)
    assert input_tensor.shape == (batch_size, in_channels, height, width), f"Expected input shape ({batch_size}, {in_channels}, {height}, {width}), but got {input_tensor.shape}"
    encode_block_layer = EncoderBlock(in_channels=in_channels, out_channels=out_channels)
    
    skip_features, pooled_x = encode_block_layer(input_tensor)
    
    assert skip_features.shape == (batch_size, out_channels, height, width), f"Expected skip features shape ({batch_size}, {out_channels}, {height}, {width}), but got {skip_features.shape}"
    assert pooled_x.shape == (batch_size, out_channels, height // 2, width // 2), f"Expected pooled shape ({batch_size}, {out_channels}, {height // 2}, {width // 2}), but got {pooled_x.shape}"
    
    print("Skip features shape: ", skip_features.shape)
    print("Pooled shape: ", pooled_x.shape)
    
    # other tests
    assert skip_features.min() >= 0, "Skip features contain negative values, which is unexpected after ReLU activation."
    assert pooled_x.min() >= 0, "Pooled output contains negative values, which is unexpected after ReLU activation."
    
    assert torch.allclose(skip_features, encode_block_layer.double_conv(input_tensor)), "Skip features do not match the output of the double convolution."
    assert torch.allclose(pooled_x, encode_block_layer.pool(skip_features)), "Pooled output does not match the output of the pooling layer."
    
    expected_param_count = doubleconv_calc_parameters(in_channels, out_channels)
    actual_param_count = sum(p.numel() for p in encode_block_layer.parameters())
    assert actual_param_count == expected_param_count, f"Expected {expected_param_count} parameters, but got {actual_param_count}"
    print("Parameter count check passed: ", actual_param_count)
    
    print("Model Architecture: ", encode_block_layer)
    return skip_features, pooled_x

def test_decode_block(batch_size, deep_channels, skip_channels, desired_out_channels, height, width):
    print(f"Testing DecoderBlock with deep features shape: ({batch_size}, {deep_channels}, {height}, {width}) and skip features shape: ({batch_size}, {skip_channels}, {height*2}, {width*2})")
    deep_features = torch.randn(batch_size, deep_channels, height, width)
    skip_features = torch.randn(batch_size, skip_channels, height * 2, width * 2)
    
    decode_block_layer = DecoderBlock(deep_channels=deep_channels, skip_channels=skip_channels, desired_out_channels=desired_out_channels)
    
    fused_features = decode_block_layer(deep_features, skip_features)
    
    assert fused_features.shape == (batch_size, desired_out_channels, height * 2, width * 2), f"Expected fused features shape ({batch_size}, {desired_out_channels}, {height * 2}, {width * 2}), but got {fused_features.shape}"
    
    print("Fused features shape: ", fused_features.shape)
    
    # other tests
    assert fused_features.min() >= 0, "Fused features contain negative values, which is unexpected after ReLU activation."
    
    expected_param_count = doubleconv_calc_parameters(deep_channels + skip_channels, desired_out_channels)
    actual_param_count = sum(p.numel() for p in decode_block_layer.parameters())
    assert actual_param_count == expected_param_count, f"Expected {expected_param_count} parameters, but got {actual_param_count}"
    print("Parameter count check passed: ", actual_param_count)
    
    assert torch.allclose(fused_features, decode_block_layer.double_conv(torch.cat([decode_block_layer.upsample(deep_features), skip_features], dim=1))), "Fused features do not match the expected output after upsampling and concatenation."
    
    
    print("Model Architecture: ", decode_block_layer)
    return fused_features

def main():
    # Test Cases
    print("Testing DoubleConv with different input configurations...")
    test_double_conv(batch_size=4, in_channels=3, out_channels=16, height=128, width=128)
    test_double_conv(batch_size=4, in_channels=16, out_channels=32, height=64, width=64)
    test_double_conv(batch_size=4, in_channels=64, out_channels=128, height=16, width=16)
    print("Testing EncoderBlock with different input configurations...")
    test_encode_block(batch_size=4, in_channels=3, out_channels=16, height=128, width=128)
    test_encode_block(batch_size=4, in_channels=16, out_channels=32, height=64, width=64)
    test_encode_block(batch_size=4, in_channels=32, out_channels=64, height=32, width=32)
    print("Testing DecoderBlock with different input configurations...")
    test_decode_block(batch_size=4, deep_channels=128, skip_channels=64, desired_out_channels=64, height=16, width=16)
    test_decode_block(batch_size=4, deep_channels=64, skip_channels=32, desired_out_channels=32, height=32, width=32)
    test_decode_block(batch_size=4, deep_channels=32, skip_channels=16, desired_out_channels=16, height=64, width=64)
    test_decode_block(batch_size=4, deep_channels=128, skip_channels=64, desired_out_channels=32, height=16, width=16)
if __name__ == "__main__":
    main()