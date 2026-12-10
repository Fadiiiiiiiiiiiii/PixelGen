"""Review conservative cleanup of the existing 64-pixel diffusion samples."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TILE = 160
STRIDE = 184


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def cleanup(image, strength=0.6):
    pixels = np.asarray(image, dtype=np.float32)
    guide = np.asarray(image.filter(ImageFilter.BoxBlur(1)), dtype=np.float32)
    padded = np.pad(guide, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neighborhood = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
    contrast = np.ptp(neighborhood, axis=(-2, -1)).max(axis=2)
    weight = strength * np.clip((38 - contrast) / 26, 0, 1)
    median = np.asarray(image.filter(ImageFilter.MedianFilter(3)), dtype=np.float32)
    return Image.fromarray(np.rint(pixels + weight[..., None] * (median - pixels)).astype(np.uint8))


def metrics(images):
    rgb = np.asarray(images, dtype=np.float32) / 255
    windows = np.lib.stride_tricks.sliding_window_view(rgb, (3, 3), axis=(1, 2))
    ranges = np.ptp(windows, axis=(-2, -1)).max(axis=-1)
    return {"quiet_patch_fraction": float((ranges < 0.07).mean()),
            "strong_edge_quantile": float(np.quantile(ranges, 0.90))}


def gallery(path, rows):
    canvas = Image.new("RGB", (TILE * 3, STRIDE * len(rows)), "#181e27")
    draw = ImageDraw.Draw(canvas)
    for row, (biome, reference, original, cleaned) in enumerate(rows):
        for col, (pic, label) in enumerate(zip(
            (reference, original, cleaned), (f"{biome} | reference", "Epoch 20 | original", "Epoch 20 | local cleanup")
        )):
            x, y = col * TILE, row * STRIDE
            canvas.paste(pic.resize((TILE, TILE), Image.Resampling.NEAREST), (x, y))
            draw.text((x + 5, y + TILE + 4), label, fill="white")
    canvas.save(path)


def review(source, output):
    protocol = json.loads((source / "protocol.json").read_text())
    variant = next(item for item in protocol["variants"] if item["name"] == "epoch_20")
    if (protocol["split"], variant["method"], variant["steps"], variant["guidance"]) != ("val", "ddim", 50, 3.0):
        raise ValueError("This review needs the epoch-20 DDIM-50 validation samples with guidance 3.")

    output.mkdir(parents=True, exist_ok=True)
    (output / "cleaned").mkdir(exist_ok=True)
    (output / "biomes").mkdir(exist_ok=True)
    biomes = defaultdict(list)
    grids = {}
    all_rows = []
    for index, request in enumerate(protocol["requests"]):
        biome = request["biome"]
        if biome not in grids:
            grids[biome] = read_rgb(source / "biomes" / f"{biome}.png")
        top = len(biomes[biome]) * STRIDE
        # The saved tiles use nearest-neighbor scaling from their native 64 × 64 size.
        reference = grids[biome].crop((0, top, TILE, top + TILE)).resize((64, 64), Image.Resampling.NEAREST)
        original = read_rgb(source / "epoch_20" / f"{index:03d}.png")
        if original.size != (64, 64):
            raise ValueError(f"Unexpected sample size at index {index}.")
        cleaned = cleanup(original)
        cleaned.save(output / "cleaned" / f"{index:03d}.png")
        row = (biome, reference, original, cleaned)
        biomes[biome].append(row)
        all_rows.append(row)

    for biome, rows in biomes.items():
        gallery(output / "biomes" / f"{biome}.png", rows)
    gallery(output / "overview.png", [rows[0] for rows in biomes.values()])
    values = {label: metrics([row[column] for row in all_rows])
              for column, label in enumerate(("reference", "original", "cleaned"), 1)}
    report = {"source_variant": variant, "data_id": protocol["data_id"], "split": "val",
              "requests": protocol["requests"], "metrics": values}
    (output / "review.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.source, args.output)
