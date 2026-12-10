"""Check the frozen evaluation evidence without retraining or generating images."""
import ast
import csv
import hashlib
import json
import tarfile
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "results" / "test"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class SubmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((TEST / "protocol.json").read_bytes())

    def test_checkpoints_and_reference_split_match_protocol(self):
        for stage, expected in self.protocol["checkpoint_hashes"].items():
            with (ROOT / "checkpoints" / stage / "best.pt").open("rb") as file:
                self.assertEqual(hashlib.file_digest(file, "sha256").hexdigest(), expected, stage)
        with tarfile.open(ROOT / "assets" / "native64-test.tar.gz") as archive:
            with archive.extractfile("manifest.json") as file:
                content = file.read()
            self.assertEqual(hashlib.sha256(content).hexdigest(), self.protocol["data_id"])
            files = {member.name for member in archive}
        reference_files = {row["id"]: row["file"] for row in json.loads(content)["rows"]
                           if row["split"] == "test"}
        self.assertEqual(len(set(self.protocol["reference_ids"])), len(self.protocol["requests"]))
        self.assertTrue(all(reference_files[uid] in files for uid in self.protocol["reference_ids"]))

    def test_recorded_requests_scores_and_example_images_agree(self):
        requests = read_csv(TEST / "requests.csv")
        self.assertEqual(Counter(row["class"] for row in requests),
                         {name: self.protocol["per_class"] for name in self.protocol["classes"]})
        for row, request, reference in zip(requests, self.protocol["requests"],
                                           self.protocol["reference_ids"], strict=True):
            self.assertEqual((int(row["index"]), row["class"], int(row["seed"]), row["reference_id"]),
                             (request["index"], request["class"], request["seed"], reference))
        variants = {variant[0] for variant in self.protocol["variants"]}
        scores = read_csv(TEST / "comparison_raw_and_palette.csv")
        self.assertEqual(Counter((row["variant"], row["image_output"]) for row in scores),
                         {(variant, mode): 1 for variant in variants for mode in ("Raw", "Official palette")})
        samples = read_csv(TEST / "samples.csv")
        self.assertEqual(Counter((row["variant"], row["class"], row["image_output"]) for row in samples),
                         {(variant, biome, mode): 1 for variant in variants
                          for biome in self.protocol["classes"] for mode in ("raw", "palette")})
        for sample in samples:
            request = requests[int(sample["request_index"])]
            self.assertEqual((sample["class"], sample["seed"]), (request["class"], request["seed"]))
            self.assertTrue((TEST / sample["file"]).is_file())

    def test_blind_panel_and_diagnostics_are_present(self):
        summary = read_csv(ROOT / "results" / "human" / "summary.csv")
        levels = [row for row in summary if row["configuration"] != "overall"]
        self.assertEqual(len(levels), 4)
        self.assertTrue(all((int(row["generated_count"]), int(row["reference_count"])) == (50, 50)
                            for row in levels))
        diagnostics = json.loads((ROOT / "notebooks" / "PixelGen_Diagnostics.ipynb").read_bytes())
        cells = [cell for cell in diagnostics["cells"] if cell["cell_type"] == "code"]
        for cell in cells:
            ast.parse("".join(cell["source"]))
        self.assertTrue(cells[-1]["outputs"])
        historical_scores = ROOT / "results" / "diagnostics" / "resolution_comparison" / "comparison.csv"
        self.assertEqual({row["variant"] for row in read_csv(historical_scores)},
                         {variant[0] for variant in self.protocol["variants"]})
