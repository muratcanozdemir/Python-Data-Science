"""The spatial encoder of HyperSIGMA, a foundation model pretrained on hyperspectral images, used as it is.

Wang et al., "HyperSIGMA: hyperspectral intelligence comprehension foundation model", IEEE TPAMI, 2025. The layout and
the input scaling follow the pretraining code (https://github.com/WHU-Sigma/HyperSIGMA, Apache-2.0): a vision
Transformer over 8 x 8 patches of a 64 x 64 image with 100 bands, each value divided by 4000. The weights are the
authors' (Apache-2.0), downloaded from Hugging Face.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pyds.core.data import fetch

URL = (
    "https://huggingface.co/WHU-Sigma/HyperSIGMA/resolve/e0567395fbdfddbae994695baf5fc73358a1ec3c/"
    "spat-vit-base-ultra-checkpoint-1599.pth"
)
MD5 = "e1844be1a6d7b54d8fd3e675e47aa7c8"
BANDS, SIDE, PATCH, SCALE = 100, 64, 8, 4000.0


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        n, length, width = x.shape
        q, k, v = self.qkv(x).reshape(n, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, length, width))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.attn = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class Encoder(nn.Module):
    """Returns the average of the patch tokens: (n, 100, side, side) in, (n, width) out."""

    def __init__(self, width=768, depth=12, heads=12):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(BANDS, width, PATCH, stride=PATCH)
        self.pos_embed = nn.Parameter(torch.zeros(1, (SIDE // PATCH) ** 2, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x):
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x).mean(dim=1)


def read_encoder(path, **size):
    """The encoder with the weights in a pretraining checkpoint; its decoder is left out.

    The file is read with `weights_only=True`, which builds tensors and plain containers and runs no code from the
    file. The checkpoint also holds the settings of the pretraining run, so that one plain class is allowed.
    """
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]
    encoder = Encoder(**size)
    encoder.load_state_dict({k: state[k] for k in encoder.state_dict()})  # every weight of the encoder, or an error
    return encoder.eval()


def load_hypersigma(folder):
    """Download the authors' checkpoint once (1.4 GB), check it, and return the encoder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return read_encoder(fetch(URL, folder / "hypersigma-spatial-base.pth", MD5))
