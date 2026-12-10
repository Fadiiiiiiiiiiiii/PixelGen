"""Evaluate the native 64-pixel biome-only suite from saved checkpoints."""
import argparse
import csv
import hashlib
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

import eval as evaluation
from .data import fingerprint, gallery, json_save, load_json, manifest
from .inference import Studio, file_hash
from .train import device_for

STAGES = ("classifier", "vae", "gan", "pixel", "latent")

PALETTE = np.frombuffer(bytes.fromhex("0a0e20 13184d 14237b 1c2225 1d2fae 1e3829 223352 2248e2 224d28 244182 2855b2 2d4e57 2e6132 3372e6 365a85 3970ad 3a8930 3c7435 3f7075 458d71 4789cd 4bb741 51252a 529f3e 549ced 55ae96 5ab7eb 5cd23c 5e2f68 5f422c 6286a0 675759 6a37b0 72d2ed 77609a 78d29f 79a0be 845fdb 87302c 875c2d 887270 8bf0ef 8f8237 9b356e 9ce64b 9f9289 a6b5e4 a7b047 ac7fc1 b13dac b43d31 b6b3aa b96833 c3d4e7 c48c39 d1517d e2f0e2 e44835 e49199 e6c8a3 ea9f43 eb763a ebc042 f1e772"), dtype=np.uint8).reshape(64, 3)

def oklab(rgb):
    rgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = linear @ np.array([
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]).T
    return np.cbrt(lms) @ np.array([
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]).T


PALETTE_OKLAB = oklab(PALETTE)


def palette_snap(image):
    flat = np.asarray(image).reshape(-1, 3)
    distances = ((oklab(flat)[:, None, :] - PALETTE_OKLAB[None, :, :]) ** 2).sum(axis=2)
    return Image.fromarray(PALETTE[distances.argmin(axis=1)].reshape(image.height, image.width, 3))

def load_native_suite(run, data, cache, source_checkpoint, epochs):
    missing = [run / stage / name for stage in STAGES for name in ("best.pt", "metrics.json")
               if not (run / stage / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing Fidelity outputs:\n" + "\n".join(map(str, missing)))
    pixel = torch.load(run / "pixel/best.pt", weights_only=True, map_location="cpu")
    source = torch.load(source_checkpoint, weights_only=True, map_location="cpu")
    source_id = source["data_id"]
    native_id = pixel["data_id"]
    archive = cache / f"native64_{source_id[:16]}.tar"
    provenance = {"column": "image_processed_64", "source_data_id": source_id}

    def ready():
        if not (data / "manifest.json").is_file() or fingerprint(data) != native_id:
            return False
        return all((data / row["file"]).is_file() for row in manifest(data)["rows"])

    if not ready():
        if not archive.is_file():
            raise FileNotFoundError(f"Native Fidelity dataset archive missing: {archive}")
        print(f"Restoring the native dataset from {archive.name}.", flush=True)
        data.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r") as pack:
            content = pack.extractfile("manifest.json")
            if content is None or hashlib.sha256(content.read()).hexdigest() != native_id:
                raise ValueError("The archive contains a different data split from the pixel checkpoint.")
            pack.extractall(data, filter="data")
    info = manifest(data)
    if not ready() or info.get("native64") != provenance or info.get("size") != 64:
        raise ValueError("The native 64-pixel data cache is incomplete or does not match Fidelity.")
    for stage in STAGES:
        checkpoint = torch.load(run / stage / "best.pt", weights_only=True, map_location="cpu")
        metrics = load_json(run / stage / "metrics.json")
        if (checkpoint["stage"] != stage or checkpoint["mode"] != "full"
                or checkpoint["data_id"] != native_id or checkpoint["classes"] != info["classes"]
                or checkpoint.get("image_size") != 64 or checkpoint["config"].get("fidelity_context")
                or checkpoint["epochs"] != epochs or metrics["history"][-1]["epoch"] != epochs):
            raise ValueError(f"{stage} is not a completed native biome-only run for {epochs} epochs.")
        if stage == "latent" and checkpoint["vae_id"] != file_hash(run / "vae/best.pt"):
            raise ValueError("The latent diffusion checkpoint requires its matching VAE weights.")
        print(f"{stage}: {epochs} epochs | {metrics['device']} | {metrics['training_seconds']:.1f} s",
              flush=True)
    return info


class NativeStudio(Studio):
    def generate(self, stage, *args, **kwargs):
        if stage == "latent":
            with sdpa_kernel(SDPBackend.MATH):
                return super().generate(stage, *args, **kwargs)
        return super().generate(stage, *args, **kwargs)


def write_comparison(path, rows):
    pending = path.with_suffix(".csv.part")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with pending.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def run_native_eval(data, run, output, per_class, guidance, *, skip_kid=False, batch_size=4):
    raw_eval = output / "raw"
    palette_eval = output / "official_palette"
    original_studio, original_variants = evaluation.Studio, evaluation.variants

    def variants_last_ddpm(steps, scale):
        # Make the four human-panel configurations available before the long DDPM sweep.
        return sorted(original_variants(steps, scale), key=lambda variant: variant[2] == "ddpm")

    try:
        evaluation.Studio, evaluation.variants = NativeStudio, variants_last_ddpm
        raw_rows = evaluation.run_eval(data, run, raw_eval, per_class=per_class, guidance=guidance,
                                       skip_kid=skip_kid, batch_size=batch_size)
    finally:
        evaluation.Studio, evaluation.variants = original_studio, original_variants
    protocol = load_json(raw_eval / "protocol.json")
    device = device_for("auto")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    studio = NativeStudio(run, device)
    classifier, _ = studio.model("classifier")
    info = manifest(data)
    by_id = {row["id"]: row for row in info["rows"]}
    reference_paths = [data / by_id[uid]["file"] for uid in protocol["reference_ids"]]
    expected = torch.tensor([row["label"] for row in protocol["requests"]])
    _, real_features = evaluation.classifier_features(classifier, reference_paths, device)
    kid_metric = None if skip_kid else evaluation.init_kid(reference_paths, len(expected), device)

    palette_eval.mkdir(parents=True, exist_ok=True)
    palette_identity = {"raw_protocol_sha256": file_hash(raw_eval / "protocol.json"),
                        "palette_sha256": hashlib.sha256(PALETTE.tobytes()).hexdigest(),
                        "distance": "oklab_euclidean"}
    identity_file = palette_eval / "postprocessing.json"
    if identity_file.is_file() and load_json(identity_file) != palette_identity:
        raise ValueError("The existing palette outputs use a different input protocol.")
    json_save(identity_file, palette_identity)
    json_save(palette_eval / "protocol.json", protocol)
    palette_snap(Image.new("RGB", (64, 64)))  # Exclude first-call setup from timings.
    all_rows = []

    for raw_row in raw_rows:
        name, level = raw_row["variant"], raw_row["stage"]
        print(f"{name} | scoring palette output", flush=True)
        folder = palette_eval / "generated" / name
        folder.mkdir(parents=True, exist_ok=True)
        palette_clock = folder / "palette_time.json"
        timing = load_json(palette_clock) if palette_clock.is_file() else {}
        paths = []
        for record in protocol["requests"]:
            index = record["index"]
            path = folder / f"{index:05d}.png"
            paths.append(path)
            if path.is_file() and str(index) in timing:
                continue
            with Image.open(raw_eval / "generated" / name / path.name) as image:
                rgb = image.convert("RGB")
                start = time.perf_counter()
                transformed = palette_snap(rgb)
                elapsed = time.perf_counter() - start
            tmp = path.with_suffix(".png.part")
            transformed.save(tmp, format="PNG")
            tmp.replace(path)
            timing[str(index)] = {"seconds": elapsed, "runtime": device_name}
            if (index + 1) % 32 == 0:
                json_save(palette_clock, timing)
        json_save(palette_clock, timing)

        predicted, features = evaluation.classifier_features(classifier, paths, device)
        metrics = evaluation.summary_features(predicted, features, expected, real_features, info["classes"])
        if kid_metric is not None:
            for images in evaluation.uint8_batches(paths, 16):
                kid_metric.update(images.to(device), real=False)
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(studio.checkpoints["classifier"]["config"]["seed"])
                metrics["kid"], metrics["kid_std"] = map(float, kid_metric.compute())
            kid_metric.reset()

        training_gpu = load_json(run / level / "metrics.json")["device"]
        common = {**raw_row, "training_gpu": training_gpu}
        all_rows.append({**common, "image_output": "Raw", "palette_seconds_per_image": 0.0})
        native_latency = raw_row["latency_seconds"]
        palette_seconds = sum(item["seconds"] for item in timing.values()) / len(expected)
        same_runtime_type = {item["runtime"] for item in timing.values()} == {raw_row["generation_devices"]}
        total_latency = native_latency + palette_seconds if native_latency is not None and same_runtime_type else None
        all_rows.append({**common, **metrics, "image_output": "Official palette",
                         "palette_seconds_per_image": palette_seconds, "latency_seconds": total_latency})
        write_comparison(output / "comparison_raw_and_palette.csv", all_rows)

    examples = [next(req for req in protocol["requests"] if req["label"] == label)
                for label in range(len(info["classes"]))]
    for root, title in ((raw_eval, "Raw"), (palette_eval, "Palette")):
        items = []
        for req in examples:
            index = req["index"]
            items.append((read_rgb(reference_paths[index]), f"Reference | {req['class']}"))
            for name, *_ in protocol["variants"]:
                path = root / "generated" / name / f"{index:05d}.png"
                items.append((read_rgb(path), f"{name} | {title}"))
        gallery(output / f"comparison_{title.lower()}.png", items,
                columns=len(protocol["variants"]) + 1, tile=144)
    json_save(output / "native_complete.json", {"protocol_sha256": file_hash(raw_eval / "protocol.json"),
                                               "rows": len(all_rows)})
    return all_rows


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, required=True)
    parser.add_argument("--guidance", type=float, required=True)
    args = parser.parse_args()
    run_native_eval(**vars(args))


if __name__ == "__main__":
    main()
