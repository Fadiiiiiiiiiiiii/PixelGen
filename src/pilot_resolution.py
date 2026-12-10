"""Compare pixel-space diffusion at 64 and 256 pixels with a matched training budget."""
import argparse
import hashlib
import math
from pathlib import Path

import torch
from PIL import Image

from eval import test_protocol
from .data import fingerprint, gallery, json_save, load_json, manifest
from .inference import Studio, file_hash
from .train import CONFIG, device_for, train

SOURCE_SIZE = 256
PILOT_SIZE = 64
GALLERY_SEED = 7241
PER_CLASS = 3
DDIM_STEPS = 50
BATCH_SIZE = 4


def resize_split(source, target):
    """Reuse the original row order, IDs, classes, groups and split assignments."""
    source = Path(source)
    target = Path(target)
    info = manifest(source)
    if info.get("size") != SOURCE_SIZE or info["smoke"]:
        raise ValueError("The 64-pixel run requires the prepared full 256-pixel split.")
    resize_protocol = {"source_data_id": fingerprint(source), "resampling": "nearest",
                       "source_size": SOURCE_SIZE, "target_size": PILOT_SIZE}
    if (target / "manifest.json").is_file():
        saved = manifest(target)
        if saved.get("resize_protocol") != resize_protocol:
            raise ValueError(f"{target} contains a different resized dataset.")
        if all((target / row["file"]).is_file() for row in saved["rows"]):
            return saved
    rows = []
    for row in info["rows"]:
        path = target / row["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source / row["file"]) as original:
            if original.size != (SOURCE_SIZE, SOURCE_SIZE):
                raise ValueError(f"Unexpected image size: {source / row['file']}")
            resized = original.convert("RGB").resize((PILOT_SIZE, PILOT_SIZE), Image.Resampling.NEAREST)
            temporary = path.with_suffix(".png.part")
            resized.save(temporary, format="PNG", compress_level=1)
            temporary.replace(path)
        rows.append({**row, "sha256_rgb": hashlib.sha256(resized.tobytes()).hexdigest()})
    prepared = {**info, "size": PILOT_SIZE, "rows": rows, "resize_protocol": resize_protocol}
    json_save(target / "manifest.json", prepared)
    print(f"Prepared {len(rows)} images at {PILOT_SIZE} pixels with the original split.", flush=True)
    return prepared


def training_signature(checkpoint):
    config = checkpoint["config"]
    return (checkpoint["mode"], checkpoint["epochs"], checkpoint["timesteps"], checkpoint["width"],
            config["seed"], config["modes"][checkpoint["mode"]], config["lr"]["pixel"], config["ema"],
            config["condition_dropout"])


def validate_baseline(engine, source, config, mode, epochs):
    last_path = engine.run / "pixel/last.pt"
    _, checkpoint = engine.model("pixel")
    state = torch.load(last_path, weights_only=True, map_location="cpu")
    settings = config["modes"][mode]
    expected = {"mode": mode, "epochs": epochs,
                "timesteps": settings.get("timesteps", config["timesteps"]),
                "width": settings["width"], "config": config}
    if (checkpoint.get("image_size", SOURCE_SIZE) != SOURCE_SIZE
            or checkpoint["data_id"] != fingerprint(source)
            or checkpoint["classes"] != manifest(source)["classes"]
            or training_signature(checkpoint) != training_signature(expected)
            or state["epoch"] != epochs):
        raise ValueError("The selected 256-pixel baseline does not match the dataset and training budget.")


def render_comparison(source, low, high, output, guidance):
    info = manifest(source)
    requests, refs = test_protocol(info, PER_CLASS, GALLERY_SEED, split="val")
    engines = {PILOT_SIZE: low}
    if high is not None:
        engines[SOURCE_SIZE] = high
    steps = min(DDIM_STEPS, low.model("pixel")[1]["timesteps"])
    protocols = {str(size): {
        "size": size, "checkpoint_sha256": file_hash(engine.run / "pixel/best.pt"),
        "checkpoint_epoch": engine.model("pixel")[1]["epoch"]
    } for size, engine in engines.items()}
    plan = {"dataset": fingerprint(source), "sampler": "ddim", "steps": steps, "guidance": guidance,
            "seed": GALLERY_SEED, "split": "val", "requests": requests,
            "reference_ids": [row["id"] for row in refs], "checkpoints": protocols,
            "display_resampling": "nearest"}
    path = output / "comparison_protocol.json"
    if path.is_file() and load_json(path) != plan:
        raise ValueError("The comparison settings changed. Choose a new output directory.")
    json_save(path, plan)
    outputs = {}
    for size, engine in engines.items():
        folder = output / f"generated_{size}"
        folder.mkdir(parents=True, exist_ok=True)
        outputs[size] = [folder / f'{r["index"]:03d}.png' for r in requests]
        for start in range(0, len(requests), BATCH_SIZE):
            block = requests[start:start+BATCH_SIZE]
            paths = outputs[size][start:start+BATCH_SIZE]
            missing = [(request, target) for request, target in zip(block, paths) if not target.is_file()]
            if not missing:
                continue
            images, _, _ = engine.generate("pixel", [r["label"] for r, _ in missing],
                                           [r["seed"] for r, _ in missing], "ddim", steps, guidance)
            for image, (_, target) in zip(images, missing, strict=True):
                if image.size != (size, size):
                    raise RuntimeError(f"Expected {size}-pixel samples, received {image.size}.")
                temporary = target.with_suffix(".png.part")
                image.save(temporary, format="PNG")
                temporary.replace(target)
        print(f"Saved {len(requests)} samples at {size} pixels.", flush=True)

    def comparison_row(i):
        with Image.open(source / refs[i]["file"]) as reference:
            image = reference.convert("RGB")
        row = [(image, "Reference 256"),
               (image.resize((PILOT_SIZE, PILOT_SIZE), Image.Resampling.NEAREST), "Reference 64")]
        for size in engines:
            with Image.open(outputs[size][i]) as picture:
                row.append((picture.convert("RGB"), f'{requests[i]["class"]} | {size}'))
        return row

    overview = [i for i in range(0, len(requests), PER_CLASS)]
    gallery(output / "comparison.png", [entry for i in overview for entry in comparison_row(i)],
            columns=2 + len(engines), tile=256)
    for start in overview:
        category = requests[start]["class"]
        items = [entry for i in range(start, start + PER_CLASS) for entry in comparison_row(i)]
        gallery(output / "by_biome" / f"{category}.png", items, columns=2 + len(engines), tile=256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resize-only", action="store_true")
    args = parser.parse_args()
    if args.resize_only:
        resize_split(args.source, args.data)
        return
    if any(path is None for path in (args.run, args.baseline, args.output)):
        parser.error("--run, --baseline, and --output are required for a resolution comparison.")
    if not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("Guidance must be finite and nonnegative.")
    device = device_for(args.device)
    config = load_json(CONFIG)
    epochs = config["modes"][args.mode]["epochs"] if args.epochs is None else args.epochs
    if epochs < 1:
        parser.error("Epochs must be positive.")
    high = None
    if (args.baseline / "pixel/best.pt").is_file():
        high = Studio(args.baseline, device)
        validate_baseline(high, args.source, config, args.mode, epochs)
    elif args.mode == "full":
        raise FileNotFoundError(f"The matched 256-pixel checkpoint is missing: {args.baseline / 'pixel/best.pt'}")
    else:
        print(f"No matching 256-pixel checkpoint found in {args.baseline}; training only the 64-pixel pilot.",
              flush=True)
    resize_split(args.source, args.data)
    settings = config["modes"][args.mode]
    cap = "no batch cap" if settings["steps"] is None else f"up to {settings['steps']} batches per epoch"
    print(f"Training pixel diffusion at 64 pixels | {args.mode} | {epochs} epochs | {cap}", flush=True)
    train("pixel", args.data, args.run, args.mode, device=device, workers=args.workers, epochs=epochs)
    low = Studio(args.run, device)
    if high is not None and training_signature(low.model("pixel")[1]) != training_signature(high.model("pixel")[1]):
        raise ValueError("The two checkpoints use different training budgets.")
    suffix = f"ddim_g{args.guidance:g}" + ("_matched" if high is not None else "_64_only")
    render_comparison(args.source, low, high, args.output / suffix, args.guidance)
    print(f"Comparison saved to {args.output / suffix / 'comparison.png'}", flush=True)


if __name__ == "__main__":
    main()
