"""Shared generation code for evaluation and the interface."""
import hashlib
import time
from pathlib import Path

import torch

from .diffusion import Schedule, autocast, denoise, seeded_noise, synchronize
from .train import as_images, load_best


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Studio:
    def __init__(self, run, device):
        self.run = Path(run)
        self.device = device
        self.models = {}
        self.checkpoints = {}

    def model(self, stage):
        if stage not in self.models:
            self.models[stage], self.checkpoints[stage] = load_best(self.run, stage, self.device)
        return self.models[stage], self.checkpoints[stage]

    @torch.inference_mode()
    def generate(self, stage, labels, seeds, method="ddim", steps=50, guidance=3, trace=False):
        if len(labels) != len(seeds) or not labels:
            raise ValueError("Each image requires one seed.")
        model, ckpt = self.model(stage)
        vae = None
        if stage == "latent":
            vae, vae_ckpt = self.model("vae")
            if vae_ckpt["data_id"] != ckpt["data_id"] or file_hash(self.run / "vae/best.pt") != ckpt["vae_id"]:
                raise ValueError("Latent diffusion requires the exact VAE checkpoint used for training.")
        labels = torch.tensor(labels, device=self.device, dtype=torch.long)
        synchronize(self.device)
        start = time.perf_counter()
        if stage == "vae":
            latent = seeded_noise((model.latent_channels, model.latent_size, model.latent_size), seeds, self.device)
            with autocast(self.device):
                images = model.decode(latent, labels)
            frames = []
        elif stage == "gan":
            latent = seeded_noise((model.noise_dim,), seeds, self.device)
            with autocast(self.device):
                images = model(latent, labels)
            frames = []
        else:
            schedule = Schedule(ckpt["timesteps"], self.device)
            images, frames = denoise(model, schedule, labels, seeds, method=method, steps=steps,
                                     guidance=guidance, trace=trace)
            if vae is not None:
                with autocast(self.device):
                    images = vae.decode(images * ckpt["scale"], labels)
                frames = [(name, vae.decode(f.to(self.device) * ckpt["scale"], labels[:1]).cpu())
                          for name, f in frames]
        synchronize(self.device)
        elapsed = time.perf_counter() - start
        return as_images(images), elapsed, [(as_images(frame)[0], name) for name, frame in frames]
