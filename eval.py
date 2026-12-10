"""Reproducible evaluation of the four PixelGen levels."""
import argparse
import csv
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import SIZE, fingerprint, gallery, json_save, load_json, manifest
from src.inference import Studio, file_hash
from src.train import device_for, load_checkpoint

STAGES = ("vae", "gan", "pixel", "latent")


def load_defaults():
    from dotenv import load_dotenv
    load_dotenv()


def test_protocol(info, count, seed, split="test"):
    rng = random.Random(seed)
    requests, refs = [], []
    for label, category in enumerate(info["classes"]):
        pool = [row for row in info["rows"] if row["split"] == split and row["category"] == category]
        if len(pool) < count:
            raise ValueError(f"{category}: {len(pool)} references in {split}. Reduce the number per class.")
        for row in rng.sample(pool, count):
            index = len(requests)
            requests.append({"index": index, "label": label, "class": category, "seed": rng.randrange(2**32)})
            refs.append(row)
    return requests, refs


def variants(steps, guidance):
    ddim_long = min(50, steps)
    ddim_short = 10 if steps >= 50 else 3
    return [
        ("vae", "vae", "ddim", 0, 0),
        ("gan", "gan", "ddim", 0, 0),
        (f"pixel_ddpm{steps}", "pixel", "ddpm", steps, guidance),
        (f"pixel_ddim{ddim_long}", "pixel", "ddim", ddim_long, guidance),
        (f"pixel_ddim{ddim_short}", "pixel", "ddim", ddim_short, guidance),
        (f"latent_ddim{ddim_long}", "latent", "ddim", ddim_long, guidance),
    ]


def uint8_batches(paths, size):
    for start in range(0, len(paths), size):
        tensors = []
        for path in paths[start:start + size]:
            with Image.open(path) as image:
                tensors.append(torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2, 0, 1))
        yield torch.stack(tensors)


@torch.inference_mode()
def classifier_features(model, paths, device, batch_size=32):
    labels, features = [], []
    for images in uint8_batches(paths, batch_size):
        logits, embeddings = model(images.to(device).float().div_(127.5).sub_(1), embedding=True)
        labels.append(logits.argmax(dim=1).cpu())
        features.append(embeddings.cpu())
    return torch.cat(labels), torch.cat(features)


def summary_features(predicted, feat, expected, real_feat, classes):
    by_class, acc, distances, references, collapse = {}, [], [], [], []
    for i, name in enumerate(classes):
        mask = expected == i
        accuracy = float((predicted[mask] == i).float().mean())
        dist = float(torch.pdist(feat[mask]).mean())
        ref = float(torch.pdist(real_feat[mask]).mean())
        ratio = dist / ref if ref > 1e-8 else None
        acc.append(accuracy)
        distances.append(dist)
        references.append(ref)
        if ratio is not None and ratio < 0.35:
            collapse.append(name)
        by_class[name] = {"accuracy": accuracy, "diversity": dist, "reference_diversity": ref,
                          "diversity_ratio": ratio}
    return {"class_accuracy": float(np.mean(acc)), "coverage": predicted.unique().numel() / len(classes),
            "diversity": float(np.mean(distances)), "reference_diversity": float(np.mean(references)),
            "low_diversity_classes": collapse, "per_class": by_class}


def init_kid(real_paths, size, device, batch_size=16):
    from torchmetrics.image.kid import KernelInceptionDistance
    metric = KernelInceptionDistance(subsets=30, subset_size=min(50, size),
                                     normalize=False, reset_real_features=False).to(device)
    for batch in uint8_batches(real_paths, batch_size):
        metric.update(batch.to(device), real=True)
    return metric


def load_protocol(path, current, generation_device):
    if not path.exists():
        json_save(path, {**current, "device": generation_device})
        return generation_device
    stored = load_json(path)
    original_device = stored.pop("device", None)
    if stored != current:
        changed = sorted(key for key in stored.keys() | current.keys()
                         if key not in stored or key not in current or stored[key] != current[key])
        raise ValueError(f"The saved evaluation protocol differs in: {', '.join(changed)}.")
    return original_device


def generate_batch(studio, stage, block, method, steps, scale, chunk_size):
    images, seconds = [], 0.0
    start = 0
    while start < len(block):
        chunk = block[start:start + chunk_size]
        try:
            generated, elapsed, _ = studio.generate(
                stage, [row["label"] for row in chunk], [row["seed"] for row in chunk],
                method, steps, scale,
            )
        except torch.cuda.OutOfMemoryError:
            if studio.device.type != "cuda" or chunk_size == 1:
                raise
            chunk_size = max(1, chunk_size // 2)
        else:
            images.extend(generated)
            seconds += elapsed
            start += len(chunk)
            continue
        torch.cuda.empty_cache()
        print(f"CUDA memory limit reached. Retrying with up to {chunk_size} images at a time.", flush=True)
    return images, seconds, chunk_size


def latency_by_device(timing, original_device, request_count, batch_size):
    totals = defaultdict(lambda: {"images": 0, "seconds": 0.0})
    for start in range(0, request_count, batch_size):
        item = timing[str(start)]
        if isinstance(item, dict):
            device, seconds = item["device"], item["seconds"]
        else:
            device, seconds = original_device or "Unknown", item
        totals[device]["images"] += min(batch_size, request_count - start)
        totals[device]["seconds"] += seconds
    for total in totals.values():
        total["seconds_per_image"] = total["seconds"] / total["images"]
    return dict(totals)


def run_eval(data, run, output, *, per_class=None, device="auto", batch_size=4,
             guidance=None, skip_kid=False, polished_pixel=None):
    if batch_size < 1:
        raise ValueError("The batch must contain at least one image.")
    data, run, output = map(Path, (data, run, output))
    info = manifest(data)
    device = device_for(device)
    generation_device = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    limited_memory = (device.type == "cuda"
                      and torch.cuda.get_device_properties(device).total_memory < 16 * 1024**3)
    classifier_batch = 8 if limited_memory else 32
    kid_batch = 4 if limited_memory else 16
    studio = Studio(run, device)
    classifier, _ = studio.model("classifier")
    _, pixel = studio.model("pixel")
    cfg = pixel["config"]
    per_class = per_class if per_class is not None else (2 if info["smoke"] else cfg["per_class"])
    if per_class < 2:
        raise ValueError("Diversity requires at least two images per class.")
    if not np.isfinite(guidance if guidance is not None else cfg["guidance"]):
        raise ValueError("Guidance must be finite.")
    if skip_kid and not info["smoke"]:
        raise ValueError("KID is required outside smoke mode.")
    guidance = cfg["guidance"] if guidance is None else guidance
    selected = variants(pixel["timesteps"], guidance)
    data_id = fingerprint(data)
    for stage in ("classifier", *STAGES):
        _, ckpt = studio.model(stage)
        if (ckpt["data_id"] != data_id or ckpt["mode"] != pixel["mode"]
                or ckpt.get("image_size", SIZE) != info.get("size", SIZE)):
            raise ValueError(f"The {stage} checkpoint uses a different evaluation protocol.")
    polished_studio = None
    if polished_pixel is not None:
        polished_pixel = Path(polished_pixel)
        polished_model, polished = load_checkpoint(polished_pixel, "pixel", device)
        expected = (data_id, pixel["mode"], pixel.get("image_size", SIZE), pixel["timesteps"], pixel["classes"])
        actual = (polished["data_id"], polished["mode"], polished.get("image_size", SIZE),
                  polished["timesteps"], polished["classes"])
        if actual != expected or polished.get("init_checkpoint_sha256") != file_hash(run / "pixel/best.pt"):
            raise ValueError("The polished checkpoint must start from this run's baseline and use its full split.")
        polished_studio = Studio(polished_pixel.parent.parent, device)
        polished_studio.models["pixel"] = polished_model
        polished_studio.checkpoints["pixel"] = polished
        selected.append(("pixel_polished_ddim50", "pixel", "ddim", min(50, pixel["timesteps"]), guidance))
    requests, refs = test_protocol(info, per_class, cfg["seed"])
    protocol = {
        "dataset_revision": info["revision"], "data_id": data_id, "run_mode": pixel["mode"],
        "classes": info["classes"], "per_class": per_class, "requests": requests,
        "reference_ids": [row["id"] for row in refs], "variants": [list(x) for x in selected],
        "batch_size": batch_size, "skip_kid": skip_kid,
        "checkpoint_hashes": {stage: file_hash(run / stage / "best.pt") for stage in ("classifier", *STAGES)},
    }
    if polished_studio is not None:
        protocol["checkpoint_hashes"]["pixel_polished_ddim50"] = file_hash(polished_pixel)
    output.mkdir(parents=True, exist_ok=True)
    original_device = load_protocol(output / "protocol.json", protocol, generation_device)
    print(f"Evaluation device: {generation_device}", flush=True)
    if original_device and original_device != generation_device:
        print(f"Reusing saved batches from {original_device} and recording new timings separately.", flush=True)
    expected = torch.tensor([row["label"] for row in requests])
    real_paths = [data / row["file"] for row in refs]
    real_pred, real_feat = classifier_features(classifier, real_paths, device, classifier_batch)
    clf = {"balanced_test_accuracy": float((expected == real_pred).float().mean()),
           "balanced_test_size": len(expected),
           "confusion_matrix": torch.bincount(expected * len(info["classes"]) + real_pred,
                                               minlength=len(info["classes"])**2).reshape(len(info["classes"]), -1).tolist()}
    json_save(output / "classifier.json", clf)
    metric = None if skip_kid else init_kid(real_paths, len(requests), device, kid_batch)
    results = []
    summary = output / "comparison.csv"
    for name, stage, method, steps, scale in selected:
        engine = polished_studio if name == "pixel_polished_ddim50" else studio
        _, ckpt = engine.model(stage)
        folder = output / "generated" / name
        folder.mkdir(parents=True, exist_ok=True)
        timing_path = folder / "timing.json"
        timing = load_json(timing_path) if timing_path.exists() else {}
        chunk_size = batch_size
        reused = 0
        for start in range(0, len(requests), batch_size):
            block = requests[start:start + batch_size]
            key = str(start)
            paths = [folder / f'{row["index"]:05d}.png' for row in block]
            if key in timing and all(path.is_file() for path in paths):
                reused += len(block)
                continue
            if reused:
                print(f"{name} | resuming after {reused} saved images", flush=True)
                reused = 0
            if start == 0:
                warmup = min(3, ckpt["timesteps"]) if method == "ddim" else ckpt["timesteps"]
                engine.generate(stage, [block[0]["label"]], [block[0]["seed"]],
                                method, warmup if stage in {"pixel", "latent"} else 0, scale)
            images, seconds, chunk_size = generate_batch(
                engine, stage, block, method, steps, scale, chunk_size,
            )
            for path, image in zip(paths, images):
                temporary = path.with_suffix(".part")
                image.save(temporary, format="PNG")
                temporary.replace(path)
            timing[key] = {"seconds": seconds, "device": generation_device}
            json_save(timing_path, timing)
            if start == 0 or (start // batch_size + 1) % 10 == 0 or start + len(block) == len(requests):
                print(f"{name} | {start + len(block)}/{len(requests)} images", flush=True)
        if reused:
            print(f"{name} | reused {reused} saved images", flush=True)
        paths = [folder / f'{row["index"]:05d}.png' for row in requests]
        predicted, features = classifier_features(classifier, paths, device, classifier_batch)
        row = summary_features(predicted, features, expected, real_feat, info["classes"])
        if metric is not None:
            for images in uint8_batches(paths, kid_batch):
                metric.update(images.to(device), real=False)
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(cfg["seed"])
                kid, kid_std = map(float, metric.compute())
            metric.reset()
            row.update(kid=kid, kid_std=kid_std)
        else:
            row.update(kid=None, kid_std=None)
        stats = load_json(run / stage / "metrics.json")
        if engine is polished_studio:
            extra_stats = load_json(polished_pixel.parent / "metrics.json")
            stats["training_seconds"] += extra_stats["training_seconds"]
            stats["peak_bytes"] = max(stats["peak_bytes"], extra_stats["peak_bytes"])
        hardware_timings = latency_by_device(timing, original_device, len(requests), batch_size)
        single_hardware = next(iter(hardware_timings.values())) if len(hardware_timings) == 1 else None
        row.update(variant=name, stage=stage, steps=steps, guidance=scale,
                   latency_seconds=single_hardware["seconds_per_image"] if single_hardware else None,
                   generation_devices=", ".join(hardware_timings),
                   latency_by_device=hardware_timings, evaluation_device=generation_device,
                   training_seconds=stats["training_seconds"], peak_bytes=stats["peak_bytes"],
                   best_epoch=ckpt["epoch"], parameters=ckpt["parameters"],
                   inference_parameters=ckpt["inference_parameters"] +
                   (studio.checkpoints["vae"]["inference_parameters"] if stage == "latent" else 0))
        results.append(row)
        json_save(output / "metrics.json", results)
        fields = ["variant", "stage", "kid", "kid_std", "class_accuracy", "coverage", "diversity",
                  "reference_diversity", "training_seconds", "latency_seconds", "generation_devices",
                  "evaluation_device", "peak_bytes",
                  "parameters", "inference_parameters", "best_epoch", "steps", "guidance"]
        temporary_summary = summary.with_suffix(".csv.part")
        with temporary_summary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        temporary_summary.replace(summary)
    first = [next(r["index"] for r in requests if r["label"] == label) for label in range(len(info["classes"]))]
    gallery(output / "comparison.png", [(Image.open(output / "generated" / name / f"{index:05d}.png"),
                                         f"{name} | {requests[index]['class']}")
                                        for index in first[:3] for name, *_ in selected],
            columns=len(selected), tile=144)
    return results


def main():
    load_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.environ.get("PIXELGEN_DATA", "data/processed_256"))
    parser.add_argument("--run", default=os.environ.get("PIXELGEN_RUN", "runs/full"))
    parser.add_argument("--output", default=os.environ.get("PIXELGEN_OUTPUT", "results/final"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--per-class", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--skip-kid", action="store_true")
    parser.add_argument("--polished-pixel", type=Path)
    args = parser.parse_args()
    run_eval(args.data, args.run, args.output, per_class=args.per_class, device=args.device,
             batch_size=args.batch_size, guidance=args.guidance, skip_kid=args.skip_kid,
             polished_pixel=args.polished_pixel)


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] == "--submission":
        from src.submission_eval import main as reproduce
        reproduce(sys.argv[2:])
    else:
        main()
