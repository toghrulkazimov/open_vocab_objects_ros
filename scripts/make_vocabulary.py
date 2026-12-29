#!/usr/bin/env python3
"""Write config/vocabulary.yaml by a fixed rule from two published class lists.

The author had already seen the label list of the evaluation dataset, so the words are
not picked by hand:
  1. every COCO object class in the groups furniture, appliance, electronic, indoor, kitchen
  2. then ScanNet200 classes in their published order, until there are 60 words
  Skipped: exact repeats, and the structure that vS-Graphs maps (wall, floor, ceiling,
  window, door).
"""
import argparse
import ast
import json
import urllib.request
from pathlib import Path

COCO = "https://raw.githubusercontent.com/cocodataset/panopticapi/master/panoptic_coco_categories.json"
SCANNET = "https://raw.githubusercontent.com/ScanNet/ScanNet/master/BenchmarkScripts/ScanNet200/scannet200_constants.py"
GROUPS = ("furniture", "appliance", "electronic", "indoor", "kitchen")
STRUCTURE = ("wall", "floor", "ceiling", "window", "door")


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def scannet200(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "CLASS_LABELS_200":
            return list(ast.literal_eval(node.value))
    raise SystemExit("CLASS_LABELS_200 not found")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=60)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "config/vocabulary.yaml")
    args = p.parse_args()
    coco = [c["name"] for c in json.loads(fetch(COCO)) if c["isthing"] and c["supercategory"] in GROUPS]
    words = coco[:args.size]
    added = [w for w in scannet200(fetch(SCANNET)) if w not in words and w not in STRUCTURE]
    words += added[:args.size - len(words)]
    lines = ["# Written by scripts/make_vocabulary.py. Do not edit by hand.",
             f"# {len(coco)} COCO indoor classes, then ScanNet200 classes in published order.", "vocabulary:"]
    args.out.write_text("\n".join(lines + [f"  - {w}" for w in words]) + "\n")
    print(len(words), "words:", ", ".join(words))


if __name__ == "__main__":
    main()
