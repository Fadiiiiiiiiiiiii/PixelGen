"""Training, checkpoints, and validation metrics."""
import argparse
import copy
import hashlib
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import SIZE, fingerprint, gallery, json_save, load_json, manifest
from .diffusion import Schedule, autocast, denoise, seeded_noise, synchronize
from .models import Classifier, Denoiser, Discriminator, Generator, VAE

STAGES = ("classifier", "vae", "gan", "pixel", "latent")
CONFIG = Path(__file__).resolve().parents[1] / "configs/experiments.json"


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


class Landscapes(Dataset):
    def __init__(self, path, split, limit=None):
        self.path = Path(path)
        info = manifest(path)
        self.classes = info["classes"]
        self.rows = []
        counts = defaultdict(int)
        for row in info["rows"]:
            if row["split"] == split and (limit is None or counts[row["category"]] < limit):
                self.rows.append(row)
                counts[row["category"]] += 1
        self.labels = {name: index for index, name in enumerate(self.classes)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.path / row["file"]) as image:
            image = np.array(image.convert("RGB"), copy=True)
        return torch.from_numpy(image).permute(2, 0, 1), self.labels[row["category"]]


def load_batch(batch, device):
    image, label = batch
    return (image.to(device, non_blocking=True).float().div_(127.5).sub_(1),
            label.to(device, non_blocking=True))


def as_images(batch):
    batch = batch.detach().float().clamp(-1, 1).add(1).mul(127.5).round().byte()
    return [Image.fromarray(row.permute(1, 2, 0).cpu().numpy(), "RGB") for row in batch]


def make_models(stage, classes, width, image_size=SIZE):
    if stage == "classifier":
        return Classifier(classes), None
    if stage == "vae":
        return VAE(classes, width, image_size=image_size), None
    if stage == "gan":
        return Generator(classes, width, image_size=image_size), Discriminator(classes, width)
    if stage in {"pixel", "latent"}:
        return Denoiser(classes, width, latent=stage == "latent", image_size=image_size), None
    raise ValueError(f"Unknown level: {stage}")


def atomic_checkpoint(path, contents):
    temp = path.with_suffix(".pt.part")
    torch.save(contents, temp)
    temp.replace(path)


def load_best(run, stage, device):
    path = Path(run) / stage / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"Train the {stage} stage before this step: {path}")
    return load_checkpoint(path, stage, device)


def load_checkpoint(path, stage, device):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if ckpt.get("stage") != stage:
        raise ValueError(f"{path} is not a {stage} checkpoint.")
    model, _ = make_models(stage, len(ckpt["classes"]), ckpt["width"], ckpt.get("image_size", SIZE))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval().requires_grad_(False), ckpt


def select_state(model, ema):
    return ema.state_dict() if ema is not None else model.state_dict()


def loader(dataset, batch, device, workers, order_seed=None, skip=0):
    indices = list(range(len(dataset)))
    if order_seed is not None:
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(order_seed)).tolist()
    return DataLoader(dataset, batch_size=batch, sampler=indices[skip * batch:],
                      num_workers=workers, pin_memory=device.type == "cuda",
                      generator=torch.Generator().manual_seed(0))


def vae_loss(model, x, y, beta, *, training):
    if training:
        pred, mu, logvar = model(x, y)
    else:
        mu, logvar = model.encode(x)
        pred = model.decode(mu, y)
    recon = F.l1_loss(pred.float(), x)
    logvar, mu = logvar.float(), mu.float()
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).mean()
    return recon + beta * kl, recon, kl


def gan_step(model, discriminator, optim, optim_d, x, y):
    fake = model(torch.randn(len(x), model.noise_dim, device=x.device), y)
    real_score = discriminator(x, y)
    fake_score = discriminator(fake.detach(), y)
    loss_d = F.relu(1 - real_score.float()).mean() + F.relu(1 + fake_score.float()).mean()
    optim_d.zero_grad(set_to_none=True)
    loss_d.backward()
    optim_d.step()
    discriminator.eval().requires_grad_(False)
    loss_g = -discriminator(fake, y).float().mean()
    optim.zero_grad(set_to_none=True)
    loss_g.backward()
    optim.step()
    discriminator.train().requires_grad_(True)
    return {"g": loss_g.detach(), "d": loss_d.detach()}


@torch.inference_mode()
def latent_scale(vae, train_data, device):
    total, elements = 0.0, 0
    for i, batch in enumerate(loader(train_data, 8, device, 0, order_seed=119)):
        if i >= 16:
            break
        x, _ = load_batch(batch, device)
        mean, _ = vae.encode(x)
        total += mean.float().square().sum().item()
        elements += mean.numel()
    return max((total / elements) ** 0.5, 0.01)


@torch.inference_mode()
def validation(stage, model, auxiliary, batches, device, schedule, cfg, vae, scale):
    losses = []
    rng = torch.Generator(device=device).manual_seed(31415)
    for batch in batches:
        x, y = load_batch(batch, device)
        if stage == "classifier":
            values = (model(x).argmax(1) != y).float()
        elif stage == "vae":
            values = vae_loss(model, x, y, beta=0.01, training=False)[0].expand(len(x))
        elif stage == "gan":
            z = torch.randn((len(x), model.noise_dim), generator=rng, device=device)
            fake = model(z, y)
            scores, fake_features = auxiliary(fake, embedding=True)
            _, real_features = auxiliary(x, embedding=True)
            values = (scores.argmax(1) != y).float() + 0.25 * (1 - (fake_features * real_features).sum(1))
        else:
            if stage == "latent":
                x = vae.encode(x)[0] / scale
            t = torch.randint(schedule.steps, (len(x),), generator=rng, device=device)
            noise = torch.randn(x.shape, generator=rng, device=device)
            prediction = model(schedule.add_noise(x, t, noise), t, y)
            values = (prediction - noise).square().flatten(1).mean(1)
        losses.append(values.float().cpu())
    return float(torch.cat(losses).mean())


@torch.inference_mode()
def progress_gallery(stage, model, path, classes, schedule, device, vae, scale):
    if stage == "classifier":
        return
    labels = torch.arange(len(classes), device=device)
    seeds = [1000 + i for i in range(len(classes))]
    if stage == "vae":
        x = model.decode(seeded_noise((model.latent_channels, model.latent_size, model.latent_size), seeds, device), labels)
    elif stage == "gan":
        x = model(seeded_noise((model.noise_dim,), seeds, device), labels)
    else:
        groups = []
        for label, seed in zip(labels.split(2), range(0, len(seeds), 2)):
            out, _ = denoise(model, schedule, label, seeds[seed:seed+len(label)], method="ddim", steps=min(10, schedule.steps), guidance=1)
            groups.append(out if vae is None else vae.decode(out * scale, label))
        x = torch.cat(groups)
    gallery(path, list(zip(as_images(x), classes)), tile=128)


def plot_history(path, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    names = [name for name in history[0] if name not in {"epoch", "validation"}]
    for name in names:
        axes[0].plot([h["epoch"] for h in history], [h[name] for h in history], marker=".", label=name)
    axes[0].set_title("Training")
    axes[0].legend()
    axes[1].plot([h["epoch"] for h in history], [h["validation"] for h in history], marker=".")
    axes[1].set_title("Validation criterion")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train(stage, data, run, mode, *, device="auto", workers=2, epochs=None, config=CONFIG,
          init_pixel=None):
    cfg = load_json(config)
    settings = cfg["modes"][mode]
    polish = cfg.get("landscape_polish") if stage == "pixel" else None
    epochs = settings["epochs"] if epochs is None else epochs
    if epochs < 1:
        raise ValueError("The number of epochs must be positive.")
    seed, width = cfg["seed"], settings["width"]
    device = device_for(device) if isinstance(device, str) else device
    torch.manual_seed(seed)
    info = manifest(data)
    if info["smoke"] != (mode == "smoke"):
        raise ValueError("The mode and dataset preparation do not match.")
    image_size = info.get("size", SIZE)
    if image_size != SIZE:
        if image_size != 64:
            raise ValueError(f"Unsupported image size: {image_size}")
        cfg["resolution"] = image_size
    classes = info["classes"]
    train_set = Landscapes(data, "train")
    val_set = Landscapes(data, "val", settings["valid_per_class"])
    batch = settings["batch"][STAGES.index(stage)]
    check_id = fingerprint(data)
    directory = Path(run) / stage
    directory.mkdir(parents=True, exist_ok=True)
    last = directory / "last.pt"
    model, discriminator = make_models(stage, len(classes), width, image_size)
    parent_hash = None
    if init_pixel is not None:
        if stage != "pixel":
            raise ValueError("Warm start is supported only for pixel diffusion.")
        with Path(init_pixel).open("rb") as file:
            parent_hash = hashlib.file_digest(file, "sha256").hexdigest()
        if not last.exists():
            parent = torch.load(init_pixel, weights_only=True, map_location="cpu")
            if (parent.get("stage"), parent.get("classes"), parent.get("width"),
                parent.get("image_size", SIZE), parent.get("timesteps")) != (
                stage, classes, width, image_size, settings.get("timesteps", cfg["timesteps"]
            )):
                raise ValueError("The initial checkpoint does not match the pixel architecture.")
            model.load_state_dict(parent["model"])
            print("Initialized pixel model from the existing checkpoint.", flush=True)
    model = model.to(device)
    model_d = discriminator.to(device) if discriminator is not None else None
    auxiliary, auxiliary_info = load_best(run, "classifier", device) if stage == "gan" else (None, None)
    if auxiliary_info and auxiliary_info["data_id"] != check_id:
        raise ValueError("The classifier must use the same split.")
    vae, vae_info = load_best(run, "vae", device) if stage == "latent" else (None, None)
    vae_id = None
    if vae_info:
        if vae_info["data_id"] != check_id:
            raise ValueError("The VAE must use the same split.")
        vae_id = hashlib.sha256((Path(run) / "vae/best.pt").read_bytes()).hexdigest()
    ema = copy.deepcopy(model).eval().requires_grad_(False) if stage in {"pixel", "latent"} else None
    betas = (0.0, 0.9) if stage == "gan" else (0.9, 0.999)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"][stage], betas=betas)
    optim_d = torch.optim.AdamW(model_d.parameters(), lr=cfg["lr"][stage], betas=betas) if model_d else None
    schedule = Schedule(settings.get("timesteps", cfg["timesteps"]), device)
    identity = {"classes": classes, "width": width, "data_id": check_id, "mode": mode,
                "stage": stage, "config": cfg, "vae_id": vae_id, "epochs": epochs,
                "timesteps": schedule.steps}
    if image_size != SIZE:
        identity["image_size"] = image_size
    if parent_hash is not None:
        identity["init_checkpoint_sha256"] = parent_hash
    nparams = sum(p.numel() for p in model.parameters())
    if model_d is not None:
        nparams += sum(p.numel() for p in model_d.parameters())
    start_epoch, consumed = 0, 0
    train_seconds, peak, best = 0.0, 0, float("inf")
    history, totals = [], defaultdict(float)
    if last.exists():
        old = torch.load(last, weights_only=True, map_location="cpu")
        if old["identity"] != identity:
            raise ValueError("The checkpoint uses a different configuration. Choose a new run directory.")
        model.load_state_dict(old["model"])
        optim.load_state_dict(old["optim"])
        if model_d is not None:
            model_d.load_state_dict(old["discriminator"])
            optim_d.load_state_dict(old["optim_d"])
        if ema is not None:
            ema.load_state_dict(old["ema"])
        start_epoch, consumed = old["epoch"], old["consumed"]
        train_seconds, peak, best = old["train_seconds"], old["peak_bytes"], old["best"]
        history, totals = old["history"], defaultdict(float, old["totals"])
        torch.set_rng_state(old["rng"])
        if device.type == "cuda" and old["rng_cuda"] is not None:
            torch.cuda.set_rng_state(old["rng_cuda"], device)
        scale = old["scale"]
        print(f"Resuming {stage} | epoch {start_epoch + 1} | {consumed} saved batches", flush=True)
    else:
        scale = latent_scale(vae, train_set, device) if vae is not None else 1.0

    def snapshot(epoch, completed, totals):
        atomic_checkpoint(last, {
            "identity": identity, "epoch": epoch, "consumed": completed, "totals": dict(totals),
            "model": model.state_dict(), "ema": ema.state_dict() if ema is not None else None,
            "discriminator": model_d.state_dict() if model_d is not None else None,
            "optim": optim.state_dict(), "optim_d": optim_d.state_dict() if optim_d else None,
            "rng": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "history": history, "train_seconds": train_seconds, "peak_bytes": peak,
            "best": best, "scale": scale,
        })

    for epoch in range(start_epoch, epochs):
        model.train()
        data_iter = loader(train_set, batch, device, workers, seed + epoch, consumed)
        steps = (len(train_set) + batch - 1) // batch
        if settings["steps"] is not None:
            steps = min(steps, settings["steps"])
        from itertools import islice
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        for step, raw in enumerate(islice(data_iter, steps - consumed), start=consumed + 1):
            x, y = load_batch(raw, device)
            with autocast(device):
                if stage == "gan":
                    values = gan_step(model, model_d, optim, optim_d, x, y)
                else:
                    if stage == "classifier":
                        loss = F.cross_entropy(model(x).float(), y)
                        values = {"ce": loss}
                    elif stage == "vae":
                        beta = 0.01 * min((epoch + 1) / max(epochs // 4, 1), 1)
                        loss, recon, kl = vae_loss(model, x, y, beta, training=True)
                        values = {"total": loss, "reconstruction": recon, "kl": kl}
                    else:
                        if vae is not None:
                            with torch.no_grad():
                                x = vae.encode(x)[0].float() / scale
                        if polish:
                            values = schedule.landscape_losses(model, x, y, cfg["condition_dropout"], polish)
                            loss = values["total"]
                        else:
                            loss = schedule.loss(model, x, y, cfg["condition_dropout"])
                            values = {"epsilon_mse": loss}
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    if ema is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                    optim.step()
            if ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - cfg["ema"])
            for name, value in values.items():
                number = value.detach().item()
                if not np.isfinite(number):
                    raise FloatingPointError(f"Non-finite {name} loss at step {step}.")
                totals[name] += number
            if step % settings["interval"] == 0:
                synchronize(device)
                train_seconds += time.perf_counter() - tick
                if device.type == "cuda":
                    peak = max(peak, torch.cuda.max_memory_allocated(device))
                snapshot(epoch, step, totals)
                print(f"{stage} | epoch {epoch + 1}/{epochs} | {step}/{steps} batches", flush=True)
                tick = time.perf_counter()
        synchronize(device)
        train_seconds += time.perf_counter() - tick
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        scoring_model = ema if ema is not None else model.eval()
        score = validation(stage, scoring_model, auxiliary, loader(val_set, batch, device, workers),
                           device, schedule, cfg, vae, scale)
        history.append({"epoch": epoch + 1, **{k: v / steps for k, v in totals.items()}, "validation": score})
        milestone = polish and epoch + 1 in polish["review_epochs"]
        if score < best or milestone:
            checkpoint = {
                **identity, "model": select_state(model, ema), "scale": scale,
                "epoch": epoch + 1, "validation": score, "parameters": nparams,
                "inference_parameters": sum(p.numel() for p in model.parameters()),
            }
            if score < best:
                best = score
                atomic_checkpoint(directory / "best.pt", checkpoint)
            if milestone:
                atomic_checkpoint(directory / f"epoch_{epoch + 1:03d}.pt", checkpoint)
        json_save(directory / "metrics.json", {"training_seconds": train_seconds, "peak_bytes": peak,
                                             "history": history, "parameters": nparams,
                                             "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"})
        plot_history(directory / "curves.png", history)
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            progress_gallery(stage, scoring_model, directory / f"samples_{epoch + 1:03d}.png",
                             classes, schedule, device, vae, scale)
        consumed, totals = 0, defaultdict(float)
        snapshot(epoch + 1, 0, totals)
        print(f"{stage} | epoch {epoch + 1}/{epochs} | validation {score:.4f} | {train_seconds:.1f} s", flush=True)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], default="full")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    train(args.stage, args.data, args.run, args.mode, device=args.device,
          epochs=args.epochs, workers=args.workers)


if __name__ == "__main__":
    main()
