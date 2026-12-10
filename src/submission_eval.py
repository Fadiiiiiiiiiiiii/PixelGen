"""Reproduce the native 64 × 64 benchmark with the submitted checkpoints."""
import argparse
import hashlib
import tarfile
from pathlib import Path

from .data import fingerprint, load_json

ROOT = Path(__file__).resolve().parents[1]


def materialize_test_dataset(archive, data, protocol):
    required_id = protocol["data_id"]
    with tarfile.open(archive, "r:gz") as packed:
        content = packed.extractfile("manifest.json")
        if content is None or hashlib.sha256(content.read()).hexdigest() != required_id:
            raise ValueError("The bundled archive does not match the recorded test split.")
        if (data / "manifest.json").is_file() and fingerprint(data) != required_id:
            raise ValueError(f"{data} contains data from a different evaluation.")
        data.mkdir(parents=True, exist_ok=True)
        for member in packed:
            if member.isfile() and not (data / member.name).is_file():
                packed.extract(member, data, filter="data")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "reproduced")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "native64_test")
    args = parser.parse_args(argv)
    protocol = load_json(ROOT / "results" / "test" / "protocol.json")
    materialize_test_dataset(ROOT / "assets" / "native64-test.tar.gz", args.data_dir, protocol)

    from .inference import file_hash
    from .native_final import run_native_eval

    run = ROOT / "checkpoints"
    for level, digest in protocol["checkpoint_hashes"].items():
        if file_hash(run / level / "best.pt") != digest:
            raise ValueError(f"The {level} weights differ from the recorded benchmark.")

    guidance = next(variant[4] for variant in protocol["variants"] if variant[2] == "ddpm")
    run_native_eval(args.data_dir, run, args.output, protocol["per_class"], guidance,
                    batch_size=protocol["batch_size"])
    current = load_json(args.output / "raw" / "protocol.json")
    for field in ("reference_ids", "requests", "classes", "variants", "checkpoint_hashes"):
        if current[field] != protocol[field]:
            raise RuntimeError(f"The reproduced protocol differs in {field}.")
    print(f"Raw and palette comparisons: {args.output / 'comparison_raw_and_palette.csv'}")
