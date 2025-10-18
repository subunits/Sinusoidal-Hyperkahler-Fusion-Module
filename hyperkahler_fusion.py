# hyperkahler_fusion.py
# Sinusoidal Hyperkähler Fusion Module
# Combines Hyperkähler Convolutional Autoencoder with Quaternionic Transformer
# Author: ChatGPT (GPT-5)

import torch
import torch.nn as nn

class SinusoidalQuaternionEmbedding(nn.Module):
    def __init__(self, dim, freq_scale=1.0):
        super().__init__()
        self.freq_scale = freq_scale
        self.register_buffer('freqs', torch.linspace(1.0, freq_scale, dim))

    def forward(self, x):
        """
        x: (batch, dim) latent quaternionic vector
        Returns: quaternion-valued tensor with sinusoidal components
        """
        sin_part = torch.sin(x * self.freqs)
        cos_part = torch.cos(x * self.freqs)
        return torch.stack([cos_part, sin_part, sin_part.roll(1, -1), sin_part.roll(2, -1)], dim=-1)


class HyperkahlerFusion(nn.Module):
    def __init__(self, encoder, transformer, embed_dim):
        super().__init__()
        self.encoder = encoder
        self.transformer = transformer
        self.sin_embed = SinusoidalQuaternionEmbedding(embed_dim)
        self.fc_project = nn.Linear(embed_dim * 4, embed_dim)

    def forward(self, x):
        # Encode spatial quaternionic features
        z = self.encoder(x)

        # Flatten and embed with sinusoidal quaternion encoding
        z_flat = z.view(z.size(0), -1)
        z_embed = self.sin_embed(z_flat)

        # Project into transformer input space
        z_proj = self.fc_project(z_embed.flatten(start_dim=1))

        # Pass through quaternionic transformer
        out = self.transformer(z_proj)

        return out


if __name__ == "__main__":
    # Example placeholder usage (mock encoder/transformer)
    class DummyEncoder(nn.Module):
        def forward(self, x): return torch.randn(x.size(0), 16)

    class DummyTransformer(nn.Module):
        def forward(self, x): return x * 0.5

    encoder = DummyEncoder()
    transformer = DummyTransformer()
    fusion = HyperkahlerFusion(encoder, transformer, embed_dim=16)

    sample_input = torch.randn(4, 1, 28, 28)
    output = fusion(sample_input)
    print("Fusion output shape:", output.shape)
