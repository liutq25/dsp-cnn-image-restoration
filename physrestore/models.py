"""Compact matched NAFNet and Restormer variants with two task-specific output heads."""
import torch
from torch import nn
from torch.nn import functional as F

from .priors import prior_channels


def norm(channels):
    return nn.LayerNorm(channels)


def normalize(layer, x):
    return layer(x.movedim(1, -1)).movedim(-1, 1)


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = norm(c), norm(c)
        self.spatial = nn.Sequential(nn.Conv2d(c, 2*c, 1), nn.Conv2d(2*c, 2*c, 3, padding=1, groups=2*c),
                                     SimpleGate())
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.proj = nn.Conv2d(c, c, 1)
        self.ffn = nn.Sequential(nn.Conv2d(c, 2*c, 1), SimpleGate(), nn.Conv2d(c, c, 1))
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros_like(self.beta))

    def forward(self, x):
        h = self.spatial(normalize(self.norm1, x))
        x = x + self.beta * self.proj(h * self.attention(h))
        return x + self.gamma * self.ffn(normalize(self.norm2, x))


class TransformerBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = norm(c), norm(c)
        self.heads = c // 24
        self.scale = nn.Parameter(torch.ones(self.heads, 1, 1))
        self.qkv = nn.Sequential(nn.Conv2d(c, 3*c, 1, bias=False),
                                 nn.Conv2d(3*c, 3*c, 3, padding=1, groups=3*c, bias=False))
        self.proj = nn.Conv2d(c, c, 1, bias=False)
        hidden = int(2.66*c)
        self.gated = nn.Sequential(nn.Conv2d(c, 2*hidden, 1, bias=False),
                                   nn.Conv2d(2*hidden, 2*hidden, 3, padding=1, groups=2*hidden, bias=False))
        self.out = nn.Conv2d(hidden, c, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(normalize(self.norm1, x)).reshape(b, 3, self.heads, c//self.heads, h*w)
        q, k, v = qkv.unbind(1)
        similarity = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2)
        weights = (similarity * self.scale).softmax(dim=-1)
        x = x + self.proj((weights @ v).reshape(b, c, h, w))
        a, gate = self.gated(normalize(self.norm2, x)).chunk(2, dim=1)
        return x + self.out(F.gelu(a) * gate)


def spectral_features(x):
    # Two frequency bands of the colour opponent image, used only by the prior arm.
    h, w = x.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=x.device)[None, :]
    radius = fx.square() + fy.square()
    chroma = x[:, :1] - x[:, 1:2]
    spectrum = torch.fft.rfft2(chroma.float())
    bands = torch.stack([torch.exp(-radius / cutoff**2) for cutoff in (.025, .09, .32)])
    return torch.fft.irfft2(spectrum * bands.diff(dim=0), s=(h, w))


class Restorer(nn.Module):
    """RGB arms use zero auxiliary features, preserving parameter count and initialization."""
    def __init__(self, backbone, physical):
        super().__init__()
        self.physical = physical
        self.backbone = backbone
        c, block, depth = {"nafnet": (32, NAFBlock, 3),
                           "restormer": (24, TransformerBlock, 3)}[backbone]
        self.stem = nn.Conv2d(7, c, 3, padding=1)
        self.encoders = nn.ModuleList()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for width in (c, 2*c, 4*c):
            self.encoders.append(block(width))
            self.down.append(nn.Conv2d(width, 2*width, 2, stride=2))
            self.up.append(nn.Sequential(nn.Conv2d(2*width, 4*width, 1), nn.PixelShuffle(2)))
            self.decoders.append(block(width))
        self.bottom = nn.Sequential(*(block(8*c) for _ in range(depth)))
        self.output = nn.Conv2d(c, 6, 3, padding=1)
        nn.init.zeros_(self.output.bias)
        nn.init.normal_(self.output.weight, std=.001)

    def forward(self, image, flicker, protect=True):
        h, w = image.shape[-2:]
        rgb = F.pad(image, (0, (-w) % 8, 0, (-h) % 8), mode="replicate")
        if self.physical:
            features = prior_channels(rgb)
            if self.backbone == "nafnet":
                bands = spectral_features(rgb)
                energy = features[:, 5:6] + .25 * bands.abs().sum(1, keepdim=True)
                features = torch.cat((features[:, :5], energy, features[:, 6:]), 1)
        else:
            features = F.pad(rgb, (0, 0, 0, 0, 0, 4))
        x = self.stem(features)
        skips = []
        for enc, down in zip(self.encoders, self.down, strict=True):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.bottom(x)
        for i in reversed(range(3)):
            x = self.decoders[i](self.up[i](x) + skips[i])
        bright, texture = self.output(x).float()[..., :h, :w].chunk(2, dim=1)
        texture = texture - texture.mean((-2, -1), keepdim=True)
        if protect:
            # Suppress weak proposed edits, with a smooth transition from 1 to 4 RGB levels.
            strength = texture.abs().mean((1, 2, 3), keepdim=True)
            texture = texture * ((255 * strength - 1) / 3).clamp(0, 1)
        return image + torch.where(flicker, bright, texture)
