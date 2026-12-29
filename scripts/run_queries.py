#!/usr/bin/env python3
"""Run every query of config/queries.yaml on the running mapper and save all answers.

Start the mapper on a saved map first:
  ros2 launch open_vocab_objects_ros objects.launch.py load_map:=RUN use_sim_time:=false
"""
import argparse
import json
import sys
from pathlib import Path

import rclpy
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from find_object import ask, connect  # noqa: E402
from ov_objects.config import Config  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("map", type=Path, help="the saved run that the mapper has loaded")
    p.add_argument("--truth", type=Path, required=True, help="truth.json")
    p.add_argument("--out", type=Path, default=REPO / "results")
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args()
    names = {int(k): v for k, v in json.loads(args.truth.read_text())["names"].items()}
    cfg = Config(REPO / "config")
    truth_of = {o.id: o.truth_id for o in Recording.load(args.map).build(cfg.matcher("appearance"), cfg.map).confirmed()}
    mapped = {names[t] for t in truth_of.values() if t in names}
    rclpy.init()
    node = rclpy.create_node("run_queries")
    client, results = connect(node), []
    for q in yaml.safe_load((REPO / "config/queries.yaml").read_text()):
        r = ask(node, client, q["text"], args.top)
        hits = [{"id": i, "label": lab, "similarity": round(s, 4), "true_object": "several objects in one mask" if truth_of[i] < 0 else names.get(truth_of[i], "part of the building")}
                for i, lab, s in zip(r.ids, r.labels, r.scores)]
        right = [n for n, h in enumerate(hits, 1) if h["true_object"] in q["expected"]]
        q["mapped"] = bool(mapped & set(q["expected"]))
        q["first_correct_rank"], q["results"] = (right[0] if right else None), hits
        results.append(q)
    node.destroy_node()
    rclpy.shutdown()
    (args.out / "queries.json").write_text(json.dumps(results, indent=1) + "\n")
    lines = ["<!-- Written by scripts/run_queries.py. Do not edit. -->", "",
             "The first batch was written before any query was run. The second was added after it, to find the limits.", "",
             "| Batch | Query | Kind | First correct rank | Best result (true object, similarity) | Second | Third |", "|" + "---|" * 7]
    for q in results:
        rank = q["first_correct_rank"] or ("no such object" if not q["expected"] else
                                           f"none in top {args.top}" if q["mapped"] else "object is not in the map")
        cells = [f"{h['label']} ({h['true_object']}, {h['similarity']:.3f})" for h in q["results"][:3]]
        lines.append(f"| {q.get('batch', 1)} | {q['text']} | {q['kind']} | {rank} | " + " | ".join(cells) + " |")
    lines.append("")
    for batch in (1, 2):
        real = [q for q in results if q["expected"] and q.get("batch", 1) == batch]
        first = sum(q["first_correct_rank"] == 1 for q in real)
        top = sum(q["first_correct_rank"] is not None for q in real)
        missing = sum(not q["mapped"] for q in real)
        lines.append(f"Batch {batch}: correct object first in {first} of {len(real)}, in the top {args.top} in {top} of {len(real)}. "
                     f"The object was missing from the map in {missing}.  ")
    (args.out / "queries.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
