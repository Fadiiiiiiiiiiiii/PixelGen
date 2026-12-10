"""DDPM and DDIM noise schedules and sampling in PyTorch."""
import torch
from torch.nn import functional as F


class Schedule:
    def __init__(self, steps, device):
        self.steps = steps
        self.beta = torch.linspace(1e-4, 0.02, steps, device=device)
        self.alpha = 1 - self.beta
        self.bar = self.alpha.cumprod(dim=0)
        self.previous = F.pad(self.bar[:-1], (1, 0), value=1)
        self.variance = self.beta * (1 - self.previous) / (1 - self.bar)

    def add_noise(self, clean, times, noise):
        weight = self.bar[times, None, None, None]
        return weight.sqrt() * clean + (1 - weight).sqrt() * noise

    def loss(self, model, images, labels, condition_dropout):
        return F.mse_loss(*self.prediction(model, images, labels, condition_dropout)[:2])

    def prediction(self, model, images, labels, condition_dropout):
        time = torch.randint(self.steps, (len(images),), device=images.device)
        noise = torch.randn_like(images)
        hide = torch.rand(len(images), device=images.device) < condition_dropout
        labels = labels.masked_fill(hide, model.null_label)
        noisy = self.add_noise(images, time, noise)
        predicted = model(noisy, time, labels)
        return predicted.float(), noise.float(), noisy.float(), self.bar[time, None, None, None]

    def landscape_losses(self, model, images, labels, condition_dropout, options):
        predicted, noise, noisy, alpha = self.prediction(model, images, labels, condition_dropout)
        epsilon_mse = F.mse_loss(predicted, noise)
        # Limit the clean-image objective to a stable, informative noise range.
        eligible = ((alpha >= 0.20) & (alpha <= 0.92)).float()
        clean = (noisy - (1 - alpha).sqrt() * predicted) / alpha.clamp_min(0.20).sqrt()
        error = clean - images.float()

        pooled = F.avg_pool2d(error, 8).abs().mean(dim=(1, 2, 3))
        layout = (pooled * eligible.flatten()).sum() / eligible.sum().clamp_min(1)

        # Penalize jitter only inside neighborhoods that are smooth in the reference.
        target = images.float()
        local_range = F.max_pool2d(target, 3, 1, 1) + F.max_pool2d(-target, 3, 1, 1)
        flat = (local_range.amax(dim=1, keepdim=True) < options["flat_threshold"]) * eligible
        horizontal = flat[..., 1:] * flat[..., :-1]
        vertical = flat[..., 1:, :] * flat[..., :-1, :]
        dx = ((error[..., 1:] - error[..., :-1]).abs() * horizontal).sum()
        dy = ((error[..., 1:, :] - error[..., :-1, :]).abs() * vertical).sum()
        smooth = (dx + dy) / ((horizontal.sum() + vertical.sum()) * target.shape[1]).clamp_min(1)
        total = epsilon_mse + options["layout_weight"] * layout + options["smooth_weight"] * smooth
        return {"total": total, "epsilon_mse": epsilon_mse, "layout": layout, "smooth": smooth}


def seeded_noise(shape, seeds, device):
    return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(seed)))
                        for seed in seeds]).to(device)


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def denoise(model, schedule, labels, seeds, *, method, steps, guidance, trace=False):
    if method not in {"ddpm", "ddim"} or not 1 <= steps <= schedule.steps:
        raise ValueError(f"Invalid sampling configuration: {method}, {steps} steps.")
    if method == "ddpm" and steps != schedule.steps:
        raise ValueError("DDPM uses all timesteps in the schedule.")
    device = labels.device
    x = seeded_noise(model.shape, seeds, device)
    if method == "ddpm":
        generators = [torch.Generator(device=device).manual_seed((int(s) + 1_000_003) % (2**63))
                      for s in seeds]
    times = (torch.linspace(schedule.steps - 1, 0, steps).round().long().tolist()
             if steps > 1 else [schedule.steps - 1])
    capture = {round(i * steps / 5) for i in range(1, 6)}
    frames = [(f"initial noise", x[:1].detach().cpu())] if trace else []
    unconditional = torch.full_like(labels, model.null_label)
    for i, t in enumerate(times):
        index = torch.full_like(labels, t)
        with autocast(device):
            if guidance == 1:
                epsilon = model(x, index, labels).float()
            elif guidance == 0:
                epsilon = model(x, index, unconditional).float()
            else:
                eps_u = model(x, index, unconditional).float()
                eps_c = model(x, index, labels).float()
                epsilon = eps_u + guidance * (eps_c - eps_u)
        bar = schedule.bar[t]
        clean = (x - (1 - bar).sqrt() * epsilon) / bar.sqrt()
        if not model.latent:
            clean = clean.clamp(-1, 1)
        if method == "ddpm":
            mu = (schedule.beta[t] * schedule.previous[t].sqrt() * clean +
                  (1 - schedule.previous[t]) * schedule.alpha[t].sqrt() * x) / (1 - bar)
            if t:
                z = torch.stack([torch.randn(model.shape, device=device, generator=g)
                                 for g in generators])
                x = mu + schedule.variance[t].sqrt() * z
            else:
                x = clean
        else:
            previous = times[i + 1] if i + 1 < len(times) else -1
            epsilon = (x - bar.sqrt() * clean) / (1 - bar).sqrt()
            if previous >= 0:
                new_bar = schedule.bar[previous]
                x = new_bar.sqrt() * clean + (1 - new_bar).sqrt() * epsilon
            else:
                x = clean
        if trace and i + 1 in capture:
            frames.append((f"{i + 1}/{steps} steps", x[:1].detach().cpu()))
    return x, frames
