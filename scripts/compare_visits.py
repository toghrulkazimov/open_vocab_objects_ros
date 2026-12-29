#!/usr/bin/env python3
"""Compare two saved visits and print what changed."""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ov_objects.association import MODES  # noqa: E402
from ov_objects.changes import STATUSES, UNCHANGED, compare_visits  # noqa: E402
from ov_objects.config import Config, default_folder  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path, help="saved run of visit 1")
    p.add_argument("second", type=Path, help="saved run of visit 2")
    p.add_argument("--matcher", choices=MODES, default="appearance")
    p.add_argument("--config", type=Path, default=default_folder())
    p.add_argument("--out", type=Path, help="write the change list as JSON")
    p.add_argument("--all", action="store_true", help="also list unchanged objects")
    args = p.parse_args()
    cfg = Config(args.config)
    matcher = cfg.matcher(args.matcher)
    a, b = (Recording.load(f).visit(matcher, cfg.map) for f in (args.first, args.second))
    changes = compare_visits(a, b, matcher, cfg.changes)
    A, B = {o.id: o for o in a.objects}, {o.id: o for o in b.objects}
    rows = []
    for status in STATUSES:
        group = [c for c in changes if c.status == status]
        print(f"{status}: {len(group)}")
        for c in group:
            x, y = A.get(c.first), B.get(c.second)
            rows.append({**dataclasses.asdict(c), "label_1": x and x.label, "label_2": y and y.label})
            if status == UNCHANGED and not args.all:
                continue
            who = " -> ".join(f"{o.label} #{o.id}" for o in (x, y) if o)
            print(f"   {who:45s}" + (f" {c.distance:.2f} m, score {c.score:.2f}" if x and y else f" {c.reason}"))
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


if __name__ == "__main__":
    main()
