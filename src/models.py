"""Conditional architectures trained from scratch."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm

from .data import SIZE


def conv_down(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1),
                         nn.GroupNorm(8, cout), nn.SiLU())


def conv_up(cin, cout):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                         nn.Conv2d(cin, cout, 3, padding=1),
                         nn.GroupNorm(8, cout), nn.SiLU())


class VAE(nn.Module):
    latent_channels = 4
    latent_size = SIZE // 8

    def __init__(self, classes, width, image_size=SIZE):
        super().__init__()
        self.latent_size = image_size // 8
        self.encoder = nn.Sequential(conv_down(3, width), conv_down(width, 2 * width),
                                     conv_down(2 * width, 3 * width))
        self.stats = nn.Conv2d(3 * width, 2 * self.latent_channels, 3, padding=1)
        self.condition = nn.Embedding(classes, width)
        self.decoder = nn.Sequential(conv_up(self.latent_channels + width, 3 * width),
                                     conv_up(3 * width, 2 * width), conv_up(2 * width, width),
                                     nn.Conv2d(width, 3, 3, padding=1), nn.Tanh())

    def encode(self, image):
        mean, logvar = self.stats(self.encoder(image)).chunk(2, 1)
        return mean, logvar.clamp(-12, 8)

    def decode(self, latent, label):
        cond = self.condition(label)[:, :, None, None].expand(-1, -1, *latent.shape[-2:])
        return self.decoder(torch.cat((latent, cond), 1))

    def forward(self, image, label):
        mean, logvar = self.encode(image)
        latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return self.decode(latent, label), mean, logvar


class Generator(nn.Module):
    noise_dim = 128

    def __init__(self, classes, width, image_size=SIZE):
        super().__init__()
        self.width = width
        self.condition = nn.Embedding(classes, 32)
        self.stem = nn.Linear(self.noise_dim + 32, 8 * 8 * 4 * width)
        blocks = [conv_up(4 * width, 3 * width), conv_up(3 * width, 2 * width),
                  conv_up(2 * width, width)]
        if image_size == SIZE:
            blocks = [conv_up(4 * width, 4 * width), *blocks, conv_up(width, width)]
        self.decoder = nn.Sequential(*blocks, nn.Conv2d(width, 3, 3, padding=1), nn.Tanh())

    def forward(self, noise, label):
        features = self.stem(torch.cat((noise, self.condition(label)), 1))
        return self.decoder(features.reshape(-1, 4 * self.width, 8, 8))


class Discriminator(nn.Module):
    def __init__(self, classes, width):
        super().__init__()
        channels = [3, width, 2 * width, 3 * width, 4 * width, 4 * width]
        layers = []
        for cin, cout in zip(channels, channels[1:]):
            layers.extend((spectral_norm(nn.Conv2d(cin, cout, 4, 2, 1)), nn.LeakyReLU(0.2)))
        self.encoder = nn.Sequential(*layers)
        self.score = spectral_norm(nn.Linear(channels[-1], 1))
        self.condition = nn.Embedding(classes, channels[-1])

    def forward(self, image, label):
        features = self.encoder(image).mean(dim=(2, 3))
        return self.score(features).flatten() + (self.condition(label) * features).sum(1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond_size):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, cin), nn.SiLU(),
                                   nn.Conv2d(cin, cout, 3, padding=1))
        self.modulate = nn.Linear(cond_size, 2 * cout)
        self.norm = nn.GroupNorm(8, cout)
        self.last = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, value, condition):
        scale, bias = self.modulate(F.silu(condition)).chunk(2, dim=1)
        x = self.norm(self.first(value))
        x = x * (1 + scale[:, :, None, None]) + bias[:, :, None, None]
        return self.skip(value) + self.last(F.silu(x))


class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        def heads(v):
            return v.reshape(batch, 4, channels // 4, height * width).transpose(-1, -2)
        q, k, v = map(heads, self.qkv(self.norm(x)).chunk(3, dim=1))
        # A single spatial token has attention weight 1. Avoid dispatching a
        # fused CUDA kernel on its degenerate sequence stride.
        result = v if height * width == 1 else F.scaled_dot_product_attention(q, k, v)
        return x + self.out(result.transpose(-1, -2).reshape_as(x))


class Denoiser(nn.Module):
    def __init__(self, classes, width, latent=False, image_size=SIZE):
        super().__init__()
        self.null_label = classes
        self.latent = latent
        # Rearranging pixels preserves their values and reduces the U-Net spatial grid.
        self.pack = nn.Identity() if latent else nn.PixelUnshuffle(2)
        self.unpack = nn.Identity() if latent else nn.PixelShuffle(2)
        channels = VAE.latent_channels if latent else 12
        latent_size = image_size // 8
        self.shape = (VAE.latent_channels, latent_size, latent_size) if latent else (3, image_size, image_size)
        condition_width = width * 4
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2)))
        self.time = nn.Sequential(nn.Linear(width, condition_width), nn.SiLU(),
                                  nn.Linear(condition_width, condition_width))
        self.condition = nn.Embedding(classes + 1, condition_width)
        self.stem = nn.Conv2d(channels, width, 3, padding=1)
        self.levels = nn.ModuleList()
        self.down = nn.ModuleList()
        widths = [width, 2 * width, 3 * width, 4 * width]
        for cin, cout in zip(widths, widths[1:]):
            self.levels.append(ResBlock(cin, cin, condition_width))
            self.down.append(nn.Conv2d(cin, cout, 4, 2, 1))
        self.middle = ResBlock(widths[-1], widths[-1], condition_width)
        self.attention = SpatialAttention(widths[-1])
        self.up = nn.ModuleList()
        self.merge = nn.ModuleList()
        for cin, cout in zip(reversed(widths[1:]), reversed(widths[:-1])):
            self.up.append(conv_up(cin, cout))
            self.merge.append(ResBlock(2 * cout, cout, condition_width))
        self.end = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(),
                                 nn.Conv2d(width, channels, 3, padding=1))
        nn.init.zeros_(self.end[-1].weight)
        nn.init.zeros_(self.end[-1].bias)

    def forward(self, x, step, label):
        phase = step.float()[:, None] * self.frequencies[None]
        cond = self.time(torch.cat((phase.sin(), phase.cos()), 1)) + self.condition(label)
        y = self.stem(self.pack(x))
        skips = []
        for level, down in zip(self.levels, self.down):
            y = level(y, cond)
            skips.append(y)
            y = down(y)
        y = self.attention(self.middle(y, cond))
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            y = merge(torch.cat((up(y), skip), 1), cond)
        return self.unpack(self.end(y))


class Classifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        from torchvision.models import resnet18
        self.net = resnet18(weights=None)
        features = self.net.fc.in_features
        self.net.fc = nn.Identity()
        self.head = nn.Linear(features, classes)

    def forward(self, x, embedding=False):
        x = F.interpolate(x, size=(128, 128), mode="bilinear", antialias=True, align_corners=False)
        features = self.net(x)
        scores = self.head(features)
        return (scores, F.normalize(features, dim=1)) if embedding else scores
