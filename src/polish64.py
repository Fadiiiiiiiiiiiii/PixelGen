"""One final paired validation experiment for 64-pixel landscape diffusion."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch

from .data import fingerprint, gallery, json_save, load_json, manifest
from .focus_scenes import rgb
from .inference import Studio, file_hash
from .pilot_resolution import resize_split
from .train import device_for, make_models, train

EPOCHS = (5, 10, 20)
SAMPLES = 4
SEED = 29304


def load_studio(checkpoint, device):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model, _ = make_models("pixel", len(saved["classes"]), saved["width"], 64)
    model.load_state_dict(saved["model"])
    studio = Studio(checkpoint.parent.parent, device)
    studio.models["pixel"] = model.to(device).eval().requires_grad_(False)
    studio.checkpoints["pixel"] = saved
    return studio


def texture(images):
    # A descriptive texture indicator, reported alongside an edge-strength indicator.
    values = np.asarray([np.asarray(image) for image in images], dtype=np.float32) / 255
    windows = np.lib.stride_tricks.sliding_window_view(values, (3, 3), axis=(1, 2))
    ranges = (windows.max(axis=(-2, -1)) - windows.min(axis=(-2, -1))).max(axis=-1)
    return {"quiet_patch_fraction": float((ranges < 0.07).mean()),
            "strong_edge_quantile": float(np.quantile(ranges, 0.90))}


def review(data, out, baseline, run, device):
    info = manifest(data)
    rng = random.Random(SEED)
    requests = []
    for label, biome in enumerate(info["classes"]):
        pool = [row for row in info["rows"] if row["split"] == "val" and row["category"] == biome]
        for reference in rng.sample(pool, SAMPLES):
            requests.append({"biome": biome, "label": label, "seed": rng.randrange(2**32),
                             "reference": reference["file"], "reference_id": reference["id"]})

    final_checkpoint = run / "pixel" / f"epoch_{EPOCHS[-1]:03d}.pt"
    variants = [("baseline", baseline, 50, 3.0)]
    variants.extend((f"epoch_{epoch}", run / "pixel" / f"epoch_{epoch:03d}.pt", 50, 3.0)
                    for epoch in EPOCHS)
    variants += [("final_guidance_1.5", final_checkpoint, 50, 1.5),
                 ("final_ddim_100", final_checkpoint, 100, 3.0)]
    hashes = {path: file_hash(path) for path in {item[1] for item in variants}}
    protocol = {"data_id": fingerprint(data), "split": "val", "requests": requests,
                "variants": [{"name": name, "sha256": hashes[path], "method": "ddim",
                              "steps": steps, "guidance": guidance}
                             for name, path, steps, guidance in variants],
                "device": torch.cuda.get_device_name(device)}
    metadata = out / "protocol.json"
    if metadata.exists():
        saved = load_json(metadata)
        names = {item["name"] for item in saved["variants"]}
        if names != {item["name"] for item in protocol["variants"]} or saved != protocol:
            raise ValueError(f"Existing review has a different protocol: {metadata}")
    json_save(metadata, protocol)

    outputs = {"reference": [data / req["reference"] for req in requests]}
    scores = {"reference": texture([rgb(path) for path in outputs["reference"]])}
    for name, path, steps, guidance in variants:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        paths = [folder / f"{index:03d}.png" for index in range(len(requests))]
        print(f"Reviewing {name} | DDIM {steps} | guidance {guidance}", flush=True)
        studio = load_studio(path, device)
        for start in range(0, len(paths), 4):
            pending = [(target, req) for target, req
                       in zip(paths[start:start + 4], requests[start:start + 4], strict=True)
                       if not target.is_file()]
            if pending:
                images, _, _ = studio.generate(
                    "pixel", [req["label"] for _, req in pending], [req["seed"] for _, req in pending],
                    method="ddim", steps=steps, guidance=guidance,
                )
                for (target, _), image in zip(pending, images, strict=True):
                    temp = target.with_suffix(".png.part")
                    image.save(temp, format="PNG")
                    temp.replace(target)
        del studio
        outputs[name] = paths
        scores[name] = texture([rgb(target) for target in paths])

    def grid(path, indices, names):
        items = []
        for index in indices:
            for name in names:
                label = name.replace("_", " ")
                if name == "reference":
                    label = f"{requests[index]['biome']} | reference"
                items.append((rgb(outputs[name][index]), label))
        gallery(path, items, columns=len(names), tile=160)

    training = ["reference", "baseline", *(f"epoch_{epoch}" for epoch in EPOCHS)]
    sampling = ["reference", f"epoch_{EPOCHS[-1]}", "final_guidance_1.5", "final_ddim_100"]
    first = range(0, len(requests), SAMPLES)
    grid(out / "overview.png", first, training)
    grid(out / "sampling_overview.png", first, sampling)
    for label, biome in enumerate(info["classes"]):
        indices = range(label * SAMPLES, (label + 1) * SAMPLES)
        grid(out / "biomes" / f"{biome}.png", indices, training)
        grid(out / "sampling" / f"{biome}.png", indices, sampling)
    json_save(out / "texture_metrics.json", scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data64", "baseline", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The final fine-tuning experiment requires the connected GPU.")
    device = device_for("cuda")
    baseline = args.baseline / "pixel/best.pt"
    checkpoint = torch.load(baseline, weights_only=True, map_location="cpu")
    info = resize_split(args.source, args.data64)
    if (checkpoint["mode"] != "full" or checkpoint.get("image_size") != 64
            or checkpoint["data_id"] != fingerprint(args.data64)
            or checkpoint["classes"] != info["classes"] or len(info["classes"]) != 9):
        raise ValueError("The checkpoint must match the full 64-pixel split on all nine biomes.")

    config = checkpoint["config"]
    config["lr"]["pixel"] = 0.00005
    config["landscape_polish"] = {"layout_weight": 0.35, "smooth_weight": 0.20,
                                  "flat_threshold": 0.14, "review_epochs": list(EPOCHS)}
    config_path = args.output / "config.json"
    if config_path.is_file() and load_json(config_path) != config:
        raise ValueError(f"A different fine-tuning configuration exists at {config_path}")
    json_save(config_path, config)
    del checkpoint
    print(f"Fine-tuning from {baseline} on {torch.cuda.get_device_name(device)}", flush=True)
    train("pixel", args.data64, args.run, "full", device=device, workers=args.workers,
          epochs=EPOCHS[-1], config=config_path, init_pixel=baseline)
    review(args.data64, args.output, baseline, args.run, device)
    print(f"Final diagnostic saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
