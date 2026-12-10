"""Prepare and score a blind human evaluation."""
import argparse
import csv
import html
import random
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .data import json_save, load_json, manifest
from .local_cleanup import source_protocol_hash


def create_study(data, evaluation, output, *, local_cleanup=False, polished_pixel=False):
    data, evaluation, output = map(Path, (data, evaluation, output))
    protocol = load_json(evaluation / "protocol.json")
    steps = next(v for v in protocol["variants"] if v[1] == "pixel" and v[2] == "ddpm")[3]
    pixel_variant = "pixel_polished_ddim50" if polished_pixel else f"pixel_ddim{min(50, steps)}"
    variants = ["vae", "gan", pixel_variant, f"latent_ddim{min(50, steps)}"]
    available = {item[0] for item in protocol["variants"]}
    if not set(variants).issubset(available):
        raise ValueError(f"Missing human evaluation configurations: {sorted(set(variants) - available)}")
    if len(protocol["requests"]) < 10:
        raise ValueError("At least ten evaluated examples per level are required.")
    generated = evaluation / "generated"
    if local_cleanup:
        cleanup = evaluation / "local_cleanup"
        summary = load_json(cleanup / "summary.json")
        if summary["source_protocol_sha256"] != source_protocol_hash(evaluation):
            raise ValueError("The local cleanup outputs are from a different evaluation.")
        if any(summary["samples_per_variant"].get(variant) != len(protocol["requests"])
               for variant in variants):
            raise ValueError("Complete the local cleanup for all four levels first.")
        generated = cleanup / "generated"
    rows = {r["id"]: r for r in manifest(data)["rows"]}
    rng = random.Random(39172)
    output.mkdir(parents=True, exist_ok=True)
    key = {}
    for person in range(1, 6):
        name = f"personne_{person}"
        folder = output / name
        folder.mkdir(exist_ok=True)
        refs = list(protocol["reference_ids"])
        rng.shuffle(refs)
        entries = []
        for i, variant in enumerate(variants):
            true_refs = refs[i*10:(i+1)*10] if len(refs) >= 40 else rng.sample(refs, 10)
            for row_id in true_refs:
                entries.append((variant, "reference", data / rows[row_id]["file"]))
            for index in rng.sample(protocol["requests"], 10):
                entries.append((variant, "generee", generated / variant / f'{index["index"]:05d}.png'))
        rng.shuffle(entries)
        key[name] = {}
        cards = []
        responses = folder / "reponses.csv"
        with responses.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["image", "reponse"])
            for i, (variant, origin, source) in enumerate(entries, start=1):
                code = f"{i:03d}"
                file_name = f"image_{code}.png"
                # Re-encode the images to remove metadata and standardize display.
                with Image.open(source) as picture:
                    picture.convert("RGB").save(folder / file_name)
                writer.writerow([code, ""])
                cards.append(f'<figure><img src="{html.escape(file_name)}" loading="lazy"><figcaption>{code}</figcaption></figure>')
                key[name][code] = {"variant": variant, "origine": origin}
        (folder / "index.html").write_text(
            '<!doctype html><meta charset="utf-8"><title>PixelGen | Human evaluation</title>'
            '<style>body{font:16px system-ui;margin:32px;background:#151b25;color:#fafafa}'
            'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}'
            'figure{margin:0}img{width:100%;image-rendering:pixelated}figcaption{text-align:center}</style>'
            '<h1>Landscape evaluation</h1><p>For each image, enter '
            '<b>reference</b> if you think it comes from the dataset or <b>generated</b> if you think '
            'the system generated it. Record your answers in reponses.csv. There are 80 images in total.</p><main>'
            + "".join(cards) + "</main>", encoding="utf-8")
        with zipfile.ZipFile(output / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.iterdir()):
                archive.write(path, path.name)
    json_save(output / "cle_privee.json", key)


def score_study(key_path, responses, output):
    key = load_json(key_path)
    stats = defaultdict(lambda: {"generated_n": 0, "generated_as_reference": 0,
                                 "reference_n": 0, "reference_as_generated": 0})
    for name, entries in key.items():
        path = Path(responses) / f"{name}.csv"
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        answers = {r["image"].strip().zfill(3): r["reponse"].strip().lower() for r in rows}
        if len(rows) != len(entries) or set(answers) != set(entries) or set(answers.values()) - {"reference", "generated", "generee"}:
            raise ValueError(f"Incomplete, ambiguous, or invalid responses in {path}.")
        for code, result in entries.items():
            generated = result["origine"] == "generee"
            count = stats[result["variant"]]
            count["generated_n" if generated else "reference_n"] += 1
            if generated and answers[code] == "reference":
                count["generated_as_reference"] += 1
            if not generated and answers[code] in {"generated", "generee"}:
                count["reference_as_generated"] += 1
    for row in stats.values():
        row["fooling_rate"] = row["generated_as_reference"] / row["generated_n"]
        row["reference_error_rate"] = row["reference_as_generated"] / row["reference_n"]
    json_save(output, dict(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("prepare")
    create.add_argument("--data", required=True)
    create.add_argument("--evaluation", required=True)
    create.add_argument("--output", required=True)
    create.add_argument("--local-cleanup", action="store_true")
    create.add_argument("--polished-pixel", action="store_true")
    score = sub.add_parser("score")
    score.add_argument("--key", required=True)
    score.add_argument("--responses", required=True)
    score.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        create_study(args.data, args.evaluation, args.output, local_cleanup=args.local_cleanup,
                     polished_pixel=args.polished_pixel)
    else:
        score_study(args.key, args.responses, args.output)


if __name__ == "__main__":
    main()
