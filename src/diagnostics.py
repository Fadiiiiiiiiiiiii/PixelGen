"""VAE, guidance et visualisation du bruitage en validation."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from eval import classifier_features, test_protocol
from .data import gallery, json_save, manifest
from .diffusion import Schedule, seeded_noise
from .inference import Studio
from .train import Landscapes, as_images, device_for, load_batch


@torch.inference_mode()
def vae_examples(data, run, output, device="auto"):
    device = device_for(device)
    model, ckpt = Studio(run, device).model("vae")
    dataset = Landscapes(data, "val")
    first = next(i for i, row in enumerate(dataset.rows) if row["category"] == ckpt["classes"][0])
    second = next(i for i, row in enumerate(dataset.rows)
                  if i != first and row["category"] == ckpt["classes"][0])
    x, y = zip(dataset[first], dataset[second])
    x, y = load_batch((torch.stack(x), torch.tensor(y)), device)
    mu, _ = model.encode(x)
    recon = model.decode(mu, y)
    weights = torch.linspace(0, 1, 7, device=device)
    latents = torch.stack([torch.lerp(mu[0], mu[1], w) for w in weights])
    interp = model.decode(latents, y[:1].repeat(len(weights)))
    output = Path(output)
    a = gallery(output / "vae_reconstruction.png",
                list(zip(as_images(torch.stack([x[0], recon[0], x[1], recon[1]])),
                         ["reference A", "reconstruction A", "reference B", "reconstruction B"])), 4)
    b = gallery(output / "vae_interpolation.png",
                list(zip(as_images(interp), [f"alpha = {w:.2f}" for w in weights.tolist()])), 7)
    return a, b


@torch.inference_mode()
def diffusion_examples(data, run, output, device="auto", per_class=2):
    device = device_for(device)
    studio = Studio(run, device)
    classifier, _ = studio.model("classifier")
    _, ckpt = studio.model("pixel")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    requests, _ = test_protocol(manifest(data), per_class, ckpt["config"]["seed"] + 1, split="val")
    example = requests[0]
    steps = min(50, ckpt["timesteps"])
    scales = ckpt["config"]["guidance_grid"]
    variants = [("ddim", steps, scale) for scale in scales]
    variants.append(("ddim", min(10 if steps >= 50 else 3, steps), ckpt["config"]["guidance"]))
    results, examples = [], []
    expected = torch.tensor([row["label"] for row in requests])
    for method, n, scale in variants:
        paths, seconds = [], 0
        folder = output / f"{method}{n}_g{scale:g}"
        folder.mkdir(exist_ok=True)
        for start in range(0, len(requests), 2):
            rows = requests[start:start+2]
            pictures, elapsed, _ = studio.generate("pixel", [r["label"] for r in rows],
                                                   [r["seed"] for r in rows], method, n, scale)
            for row, image in zip(rows, pictures):
                path = folder / f'{row["index"]:05d}.png'
                image.save(path)
                paths.append(path)
            seconds += elapsed
        predicted, _ = classifier_features(classifier, paths, device)
        results.append({"steps": n, "guidance": scale, "validation_class_accuracy": float(
            (predicted == expected).float().mean()), "seconds_per_image": seconds / len(requests)})
        examples.append((Image.open(paths[0]), f"DDIM {n} | guidance {scale:g}"))
    compare = gallery(output / "guidance.png", examples, columns=len(variants))
    _, _, frames = studio.generate("pixel", [example["label"]], [example["seed"]],
                                  "ddim", steps, ckpt["config"]["guidance"], trace=True)
    reverse = gallery(output / "reverse.png", frames, columns=len(frames))
    example_img, example_label = Landscapes(data, "val")[0]
    x, _ = load_batch((example_img[None], torch.tensor([example_label])), device)
    noise = seeded_noise(x.shape[1:], [example["seed"]], device)
    schedule = Schedule(ckpt["timesteps"], device)
    times = torch.linspace(0, schedule.steps - 1, 5).round().long().tolist()
    items = [(as_images(x)[0], "reference")]
    for t in times:
        noised = schedule.add_noise(x, torch.tensor([t], device=device), noise)
        items.append((as_images(noised)[0], f"t = {t}"))
    direct = gallery(output / "forward.png", items, columns=len(items))
    json_save(output / "guidance_validation.json",
              {"results": results, "example": example, "count": len(requests)})
    return compare, direct, reverse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("vae", "pixel"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    function = vae_examples if args.stage == "vae" else diffusion_examples
    for result in function(args.data, args.run, args.output):
        print(result)


if __name__ == "__main__":
    main()
