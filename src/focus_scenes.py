"""Fine-tune the 64-pixel diffusion checkpoint on sparse, single-biome scenes."""
import argparse
import random
from collections import Counter
from pathlib import Path

from PIL import Image

from .data import fingerprint, gallery, json_save, load_json, manifest
from .inference import Studio, file_hash
from .pilot_resolution import resize_split
from .train import device_for, train

BIOMES = ("desert", "rainforest", "tundra")
SEED = 7241
EPOCHS = 5
STEPS = 50
GUIDANCE = 3.0
EXAMPLES = 6


def sparse_subset(rows):
    eligible = {biome: [] for biome in BIOMES}
    for row in rows:
        meta = row["metadata"]
        biome = row["category"]
        if (biome in eligible and meta.get("climate_1") == biome
                and meta.get("climate_2") is None
                and isinstance(meta.get("density"), (int, float))
                and 7 <= (meta.get("hour") if meta.get("hour") is not None else -1) <= 17):
            eligible[biome].append(row)
    for group in eligible.values():
        group.sort(key=lambda row: (row["metadata"]["density"], row["id"]))
    count = min(len(group) for group in eligible.values()) // 2
    return [row for biome in BIOMES for row in eligible[biome][:count]]


def prepare_focus(data64, focused):
    info = manifest(data64)
    train_rows = sparse_subset(row for row in info["rows"] if row["split"] == "train")
    val_rows = sparse_subset(row for row in info["rows"] if row["split"] == "val")
    counts = {
        split: dict(Counter(row["category"] for row in rows))
        for split, rows in (("train", train_rows), ("val", val_rows))
    }
    if counts["train"].get(BIOMES[0], 0) < 32 or counts["val"].get(BIOMES[0], 0) < EXAMPLES:
        raise ValueError(f"Too few matching rows for the planned comparison: {counts}")
    kept = {row["id"] for row in train_rows + val_rows}
    subset = {**info, "rows": [row for row in info["rows"] if row["id"] in kept],
              "focus_source_data_id": fingerprint(data64), "focus_biomes": list(BIOMES)}
    focused.mkdir(parents=True, exist_ok=True)
    target_images = focused / "images"
    if not target_images.exists():
        target_images.symlink_to(data64.resolve() / "images", target_is_directory=True)
    json_save(focused / "manifest.json", subset)
    return counts


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def review(data, before, after, out):
    info = manifest(data)
    rng = random.Random(SEED)
    requests = []
    for biome in BIOMES:
        pool = [row for row in info["rows"] if row["category"] == biome and row["split"] == "val"]
        for row in rng.sample(pool, EXAMPLES):
            requests.append({"biome": biome, "label": info["classes"].index(biome),
                             "seed": rng.randrange(2**32), "reference": row["file"], "id": row["id"]})
    identity = {"subset": fingerprint(data), "guidance": GUIDANCE, "steps": STEPS,
                "requests": requests,
                "checkpoints": {name: file_hash(engine.run / "pixel/best.pt")
                                for name, engine in (("before", before), ("after", after))}}
    path = out / "comparison_protocol.json"
    if path.is_file() and identity != load_json(path):
        raise ValueError("This output folder contains a comparison for a different checkpoint or split.")
    json_save(path, identity)
    images = {}
    for name, engine in (("before", before), ("after", after)):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        images[name] = [folder / f"{i:03d}.png" for i in range(len(requests))]
        for start in range(0, len(requests), 4):
            block = [(path, req) for path, req in zip(images[name][start:start+4],
                    requests[start:start+4]) if not path.is_file()]
            if block:
                generated, _, _ = engine.generate("pixel", [req["label"] for _, req in block],
                                                  [req["seed"] for _, req in block],
                                                  "ddim", STEPS, GUIDANCE)
                for image, (path, _) in zip(generated, block, strict=True):
                    temp = path.with_suffix(".png.part")
                    image.save(temp, format="PNG")
                    temp.replace(path)
    items = []
    for index, request in enumerate(requests):
        items.extend(((rgb(data / request["reference"]), f'{request["biome"]} | reference'),
                      (rgb(images["before"][index]), "Full 64-pixel baseline"),
                      (rgb(images["after"][index]), "Focused fine-tuning")))
    gallery(out / "comparison.png", items, columns=3, tile=192)
    for i, biome in enumerate(BIOMES):
        start = i * EXAMPLES * 3
        gallery(out / f"{biome}.png", items[start:start + EXAMPLES * 3], columns=3, tile=192)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data64", "focus", "baseline", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    base_file = args.baseline / "pixel/best.pt"
    if not base_file.is_file():
        raise FileNotFoundError(base_file)
    device = device_for("auto")
    baseline = Studio(args.baseline, device)
    _, ckpt = baseline.model("pixel")
    resize_split(args.source, args.data64)
    if (ckpt["mode"] != "full" or ckpt.get("image_size") != 64
            or ckpt["data_id"] != fingerprint(args.data64)):
        raise ValueError("The baseline must be the full 64-pixel run on this source split.")
    counts = prepare_focus(args.data64, args.focus)
    print(f"Focused dataset: {counts}", flush=True)
    out = args.output
    config = {**ckpt["config"], "lr": {**ckpt["config"]["lr"], "pixel": 0.00005}}
    config_path = out / "config.json"
    json_save(config_path, config)
    json_save(out / "subset_counts.json", counts)
    train("pixel", args.focus, args.run, "full", device=device, workers=args.workers, epochs=EPOCHS,
          config=config_path, init_pixel=base_file)
    review(args.focus, baseline, Studio(args.run, device), out)
    print(f"Comparison saved to {out / 'comparison.png'}", flush=True)


if __name__ == "__main__":
    main()
