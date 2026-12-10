"""Apply the 64-pixel diagnostic's local cleanup to a saved full evaluation."""
import argparse
import hashlib
from pathlib import Path

from .cleanup64 import cleanup, read_rgb
from .data import gallery, json_save, load_json

FILTER = {"name": "edge-aware local median", "version": 1, "window": 3, "strength": 0.6}


def source_protocol_hash(evaluation):
    return hashlib.sha256((evaluation / "protocol.json").read_bytes()).hexdigest()


def apply_cleanup(evaluation):
    protocol = load_json(evaluation / "protocol.json")
    if protocol["run_mode"] != "full":
        raise ValueError("Local cleanup requires the saved full evaluation.")
    variants = protocol["variants"]
    requests = protocol["requests"]
    raw = evaluation / "generated"
    filenames = [f'{item["index"]:05d}.png' for item in requests]
    for name, *_ in variants:
        missing = [filename for filename in filenames if not (raw / name / filename).is_file()]
        if missing:
            raise FileNotFoundError(f"{name} is missing {len(missing)} samples, starting with {missing[0]}.")

    output = evaluation / "local_cleanup"
    identity = {"source_protocol_sha256": source_protocol_hash(evaluation), "filter": FILTER}
    identity_path = output / "protocol.json"
    if identity_path.is_file() and identity != load_json(identity_path):
        raise ValueError(f"Existing local cleanup uses a different source protocol: {output}")
    json_save(identity_path, identity)
    first = [next(item for item in requests if item["class"] == biome) for biome in protocol["classes"]]
    primary_pixel = max((item for item in variants if item[1:3] == ["pixel", "ddim"] and not item[0].startswith("pixel_polished")),
                        key=lambda item: item[3])[0]
    representatives = {name for name, stage, *_ in variants if stage != "pixel"}
    representatives.add(primary_pixel)
    previews = {item["index"]: [] for item in first}
    counts = {}
    for name, *_ in variants:
        generated = output / "generated" / name
        generated.mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            target = generated / filename
            if target.is_file():
                continue
            image = read_rgb(raw / name / filename)
            result = cleanup(image, strength=FILTER["strength"])
            temp = target.with_suffix(".png.part")
            result.save(temp, format="PNG", compress_level=1)
            temp.replace(target)

        items = []
        for request in first:
            index = request["index"]
            filename = f"{index:05d}.png"
            pair = [(read_rgb(raw / name / filename), f'{request["class"]} | raw'),
                    (read_rgb(generated / filename), f'{request["class"]} | cleanup')]
            items.extend(pair)
            if name in representatives:
                previews[index].extend([(image, f"{name} | {label.rsplit(' | ', 1)[-1]}")
                                        for image, label in pair])
        gallery(output / "grids" / f"{name}.png", items, columns=2, tile=160)
        counts[name] = len(filenames)
        print(f"{name}: {counts[name]} finished samples", flush=True)

    gallery(output / "comparison.png", [pair for row in previews.values() for pair in row],
            columns=2 * len(representatives), tile=128)
    json_save(output / "summary.json", {**identity, "samples_per_variant": counts,
                                      "comparison_biomes": [item["class"] for item in first]})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    args = parser.parse_args()
    apply_cleanup(args.evaluation)
