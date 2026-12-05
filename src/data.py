"""Shared preparation and splitting for the landscape dataset."""
import argparse
import csv
import hashlib
import io
import json
import random
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = "cosmicproc/pixel-art-landscapes-20k"
REVISION = "b5056c8bd1ce21a48897d6a4986c79b792e9a6a9"
SIZE = 256
COL = "image_processed_256"
META = ["id", "prompt_scene_cell", "prompt", "seed", "temperature", "moisture",
        "era", "hour", "weather", "density", "climate_1", "climate_1_weight",
        "climate_2", "climate_2_weight", "processed_fit_error_256",
        "processed_colors_used_256"]


def json_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def manifest(path):
    return load_json(Path(path) / "manifest.json")


def fingerprint(path):
    return hashlib.sha256((Path(path) / "manifest.json").read_bytes()).hexdigest()


def gallery(path, items, columns=3, tile=160):
    if not items:
        raise ValueError("Galerie vide.")
    columns = min(columns, len(items))
    rows = (len(items) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile, rows * (tile + 24)), "#181e27")
    draw = ImageDraw.Draw(canvas)
    for i, (picture, label) in enumerate(items):
        x, y = (i % columns) * tile, (i // columns) * (tile + 24)
        canvas.paste(picture.resize((tile, tile), Image.Resampling.NEAREST), (x, y))
        draw.text((x + 5, y + tile + 4), str(label)[:32], fill="white")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def download(url, path):
    import requests

    for attempt in range(3):
        try:
            temp = path.with_suffix(path.suffix + ".download")
            with requests.get(url, stream=True, timeout=(20, 120)) as reply:
                reply.raise_for_status()
                with temp.open("wb") as file:
                    for part in reply.iter_content(2**20):
                        file.write(part)
            temp.replace(path)
            return
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def shard_rows(cache, smoke, local_shards=None):
    import pyarrow.parquet as pq

    for number in range(1 if smoke else 40):
        name = f"train-{number:05d}-of-00040.parquet"
        path = (Path(local_shards) if local_shards else cache) / name
        if not path.exists():
            if local_shards:
                raise FileNotFoundError(path)
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/{name}"
            download(url, path)
        print(f"Lecture du parquet {number + 1}/{1 if smoke else 40}", flush=True)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=META + [COL]):
            yield from batch.to_pylist()
        if not local_shards:
            path.unlink()


def perceptual_hash(picture):
    from scipy.fft import dctn

    gray = np.asarray(picture.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    blocks = dctn(gray.astype(np.float32), norm="ortho")[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(blocks > np.median(blocks)).tobytes(), "big")


def group_near_hashes(rows, hashes):
    # Five bands guarantee at least one matching band at Hamming distance <= 4.
    buckets = defaultdict(list)
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, value in enumerate(hashes):
        for band in range(5):
            token = band, (value >> (band * 13)) & 8191
            for j in buckets[token]:
                if (value ^ hashes[j]).bit_count() <= 4:
                    parent[find(i)] = find(j)
            buckets[token].append(i)
    for i, row in enumerate(rows):
        row["group"] = rows[find(i)]["id"]
    return Counter(row["group"] for row in rows)


def balanced_splits(rows, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    labels = [r["category"] for r in rows]
    groups = [r["group"] for r in rows]
    folds = [
        test for _, test in StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        .split(np.zeros(len(rows)), labels, groups)
    ]
    classes = set(labels)
    usable = [fold for fold in folds if {labels[i] for i in fold} == classes]
    if len(usable) < 2:
        raise ValueError("Two folds covering all classes are required.")
    for row in rows:
        row["split"] = "train"
    for split, fold in zip(("val", "test"), usable[:2]):
        for i in fold:
            rows[i]["split"] = split


def archive_prepared(root, archive):
    import shutil
    archive = Path(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    local = root.with_suffix(".tar")
    staged = archive.with_suffix(".part")
    try:
        with tarfile.open(local, "w") as tar:
            for name in ("images", "manifest.json", "audit.json", "splits.csv", "audit.png"):
                tar.add(root / name, arcname=name)
        shutil.copyfile(local, staged)
        staged.replace(archive)
    finally:
        local.unlink(missing_ok=True)


def prepare(root, *, smoke=False, archive=None, local_shards=None, seed=42):
    root = Path(root)
    if (root / "manifest.json").exists():
        info = manifest(root)
        if (info["revision"], info["smoke"], info["seed"]) != (REVISION, smoke, seed):
            raise ValueError(f"A different dataset preparation is already present in {root}.")
        if archive and not Path(archive).exists():
            archive_prepared(root, archive)
        return info
    if archive and Path(archive).exists():
        # Copy the archive from Drive to the local disk before extraction.
        import shutil
        local = root.with_suffix(".tar")
        root.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(archive, local)
            with tarfile.open(local) as tar:
                tar.extractall(root, filter="data")
        finally:
            local.unlink(missing_ok=True)
        return prepare(root, smoke=smoke, seed=seed)
    images = root / "images"
    cache = root / "shards"
    images.mkdir(parents=True, exist_ok=True)
    cache.mkdir(exist_ok=True)
    rows, hashes, rejected, seen = [], [], [], set()
    for raw in shard_rows(cache, smoke, local_shards):
        key = str(raw["id"])
        try:
            image = Image.open(io.BytesIO(raw[COL]["bytes"])).convert("RGB")
            if image.size != (SIZE, SIZE):
                raise ValueError(f"taille {image.size}")
        except (OSError, ValueError, TypeError, KeyError) as error:
            rejected.append({"id": key, "reason": str(error)})
            continue
        token = hashlib.sha256(image.tobytes()).hexdigest()
        if token in seen:
            rejected.append({"id": key, "reason": "doublon exact", "sha256_rgb": token})
            continue
        seen.add(token)
        name = f"images/{len(rows):05d}.png"
        image.save(root / name, compress_level=1)
        hashes.append(perceptual_hash(image))
        rows.append({"id": key, "category": raw["prompt_scene_cell"], "file": name,
                     "sha256_rgb": token, "metadata": {k: raw[k] for k in META[2:]}})
    classes = sorted({row["category"] for row in rows})
    if len(classes) != 9:
        raise ValueError(f"Expected nine categories, found {classes}.")
    group_sizes = group_near_hashes(rows, hashes)
    balanced_splits(rows, seed)
    counts = {split: dict(Counter(r["category"] for r in rows if r["split"] == split))
              for split in ("train", "val", "test")}
    info = {"dataset": REPO, "revision": REVISION, "license": "Apache-2.0", "seed": seed,
            "smoke": smoke, "size": SIZE, "classes": classes, "rows": rows}
    audit = {"counts": counts, "accepted": len(rows), "rejected": rejected,
             "near_groups": sum(n > 1 for n in group_sizes.values()),
             "largest_group": max(group_sizes.values())}
    json_save(root / "audit.json", audit)
    with (root / "splits.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["id", "category", "file", "group", "split", "sha256_rgb"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    rng = random.Random(seed)
    choices = [rng.choice([r for r in rows if r["category"] == c and r["split"] == "train"])
               for c in classes]
    gallery(root / "audit.png", [(Image.open(root / r["file"]), r["category"]) for r in choices])
    json_save(root / "manifest.json", info)
    if archive:
        archive_prepared(root, archive)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--local-shards", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prepare(args.data, smoke=args.smoke, archive=args.archive, local_shards=args.local_shards)
    print(load_json(args.data / "audit.json")["counts"])


if __name__ == "__main__":
    main()
