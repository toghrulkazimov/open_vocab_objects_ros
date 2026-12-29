#!/usr/bin/env python3
"""Score the three matchers on both mask sources and write every table of the results.

evaluate.py ~/ov_objects_data            writes results/evaluation.json, tables.md and the figures
evaluate.py ~/ov_objects_data --noise    also results/pose_noise.json (about 2 minutes)

Every matcher runs on the same saved keyframes, masks and descriptors.
"""
import argparse
import dataclasses
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ov_objects.association import MODES  # noqa: E402
from ov_objects.changes import STATUSES, compare_visits  # noqa: E402
from ov_objects.config import Config  # noqa: E402
from ov_objects.evaluation import map_quality, score_changes  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
import update_docs  # noqa: E402
from plot_results import draw  # noqa: E402

FROZEN = "960d419"  # thresholds and vocabulary, committed before visit 2 was used
SOURCES = {"truth": "true masks", "yoloe": "YOLOE masks"}
TITLES = {"geometry": "Geometry", "label": "Geometry + label", "appearance": "Geometry + appearance"}


def drift(poses, stamps, size, rng):
    """Smooth random drift with the given RMS size in metres, and 0.5 degrees of yaw per centimetre.

    The ratio follows the measured error of vS-Graphs on TUM: 0.65 degrees at 1.25 cm.
    """
    t = (np.array(stamps) - stamps[0]) / 1e9
    knots = np.arange(0, t[-1] + 20, 10.0)
    walk = np.cumsum(rng.normal(size=(len(knots), 4)), axis=0)
    path = np.stack([np.interp(t, knots, w) for w in walk.T], axis=1)
    path -= path[0]  # the first pose is given, as in the alignment of the visits
    offset = path[:, :3] * size / np.sqrt((path[:, :3] ** 2).sum(1).mean())
    yaw = path[:, 3] * np.radians(50 * size) / np.sqrt((path[:, 3] ** 2).mean())
    out = []
    for T, d, a in zip(poses, offset, yaw):
        D = np.eye(4)  # the world frame has y down, so yaw turns about y
        D[0, 0] = D[2, 2] = np.cos(a)
        D[0, 2], D[2, 0] = np.sin(a), -np.sin(a)
        E = T.copy()
        E[:3, :3] = D[:3, :3] @ T[:3, :3]
        E[:3, 3] += d
        out.append(E)
    return out


def run(job):
    data, source, mode, size, seed = job
    cfg = Config(REPO / "config")
    truth = json.loads((data / "flat/truth.json").read_text())
    listed = {o["id"]: o["kind"] for o in truth["objects"] if o["kind"] in ("moved", "new", "removed")}
    measured = {int(i): k for i, k in truth["measured"].items()}
    matcher = cfg.matcher(mode)
    recs = [Recording.load(data / f"runs/visit{v}_{source}") for v in (1, 2)]
    if size:
        rng = np.random.default_rng([seed, int(size * 1000)])  # the same drift for every matcher
        for r in recs:
            r.poses = drift(r.poses, r.stamps, size, rng)
    visits, quality = [], []
    for r in recs:
        m = r.build(matcher, cfg.map)
        quality.append(map_quality(m.confirmed()))
        visits.append(m.export(r.T_apartment_world))
    changes = compare_visits(*visits, matcher, cfg.changes)
    result = score_changes(*visits, changes, listed)
    result["measured"] = score_changes(*visits, changes, measured)
    result["statuses"] = {s: sum(c.status == s for c in changes) for s in STATUSES}
    result["map_quality"] = quality
    if mode == "appearance":
        result["lookalikes"] = lookalikes(visits, [i for i, k in measured.items() if k == "moved"])
    tables = [{o.id: o for o in v.objects} for v in visits]
    result["changes"] = [{**dataclasses.asdict(c), **{
        f"{k}_{n}": getattr(t[i], k) if i is not None else None
        for n, t, i in ((1, tables[0], c.first), (2, tables[1], c.second)) for k in ("label", "truth_id", "views")}}
        for c in changes]
    return job[1:], result


def lookalikes(visits, moved):
    """For every moved object: how similar is it to itself in visit 2, and to the best other object?"""
    main = [{}, {}]
    for best, v in zip(main, visits):
        for o in sorted(v.objects, key=lambda o: len(o.points)):
            best[o.truth_id] = o
    rows = []
    for t in moved:
        if t in main[0] and t in main[1]:
            d = main[0][t].descriptor
            others = {i: float(d @ o.descriptor) for i, o in main[1].items() if i != t and i >= 0}
            i = max(others, key=others.get)
            rows.append({"truth": t, "itself": round(float(d @ main[1][t].descriptor), 3), "other": i, "other_similarity": round(others[i], 3)})
    return rows


def table(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def make_tables(runs, truth):
    objects = truth["objects"]
    total = {k: sum(o["kind"] == k for o in objects) for k in ("moved", "new", "removed")}
    seen = {k: sum(o["kind"] == k and o["observable"] for o in objects) for k in total}
    unchanged = {}
    out = ["<!-- Written by scripts/evaluate.py. Do not edit. -->", "",
           f"Changed objects: {total['moved']} moved ({seen['moved']} observable), {total['new']} new "
           f"({seen['new']} observable), {total['removed']} removed ({seen['removed']} observable).", "",
           f"Observable means: {truth['rule'].removeprefix('observable: ')}.", "", "## Changes between the visits", ""]
    rows = []
    for (s, m), r in runs.items():
        c = r["counts"]
        rows.append([SOURCES[s], TITLES[m], f"{c['moved_correct']} of {total['moved']}", c["moved_called_unchanged"],
                     c["wrong_pairs"], f"{c['new_correct']} of {total['new']}", c["new_false"],
                     f"{c['gone_correct']} of {total['removed']}", c["gone_false"], c["unchanged_reported_changed"]])
    out += [table(rows, ["Masks", "Matcher", "Moved, found again", "Moved, but called unchanged", "Wrong pairs",
                         "New, correct", "New, false", "Gone, correct", "Gone, false", "Unchanged, reported as changed"]),
            "", "### The same with the measured change list", "",
            "The cross-check of the dataset's list against its own masks and depth found: "
            + "; ".join(n for n in truth["notes"] if "moved" in n) + ". This table uses the measured list.", ""]
    now = sum(k == "moved" for k in truth["measured"].values())
    rows = []
    for (s, m), r in runs.items():
        c = r["measured"]["counts"]
        rows.append([SOURCES[s], TITLES[m], f"{c['moved_correct']} of {now}", c["moved_called_unchanged"], c["wrong_pairs"],
                     c["unchanged_reported_changed"]])
    out += [table(rows, ["Masks", "Matcher", "Moved, found again", "Moved, but called unchanged", "Wrong pairs",
                         "Unchanged, reported as changed"]),
            "", "## Object maps of each visit", ""]
    rows = []
    for (s, m), r in runs.items():
        a, b = r["map_quality"]
        rows.append([SOURCES[s], TITLES[m]] + [f"{a[k]} / {b[k]}" for k in (
            "objects", "true_objects", "duplicates", "separate_parts", "wrongly_merged")])
    out += [table(rows, ["Masks", "Matcher", "Map objects (visit 1 / 2)", "True objects covered", "Duplicates",
                         "Separate parts", "Wrongly merged"])]
    names = {int(k): v for k, v in truth["names"].items()}
    rows = [[names[a["truth"]], names.get(a["other"], "the building")] + [f"{x[k]:.3f}" for x in (a, b) for k in ("itself", "other_similarity")]
            for a in runs["truth", "appearance"]["lookalikes"] for b in runs["yoloe", "appearance"]["lookalikes"] if a["truth"] == b["truth"]]
    out += ["", "## Moved objects and their lookalikes", "",
            table(rows, ["Moved object", "Most similar other object (true masks)", "Similarity to itself, true masks",
                         "to the best other object", "Similarity to itself, YOLOE masks", "to the best other object"])]
    for s in SOURCES:
        out += ["", f"## Every changed object, {SOURCES[s]}", ""]
        rows = []
        for i, o in enumerate(objects):
            cells = []
            for m in MODES:
                rows_of = runs[s, m]["objects"] + runs[s, m]["measured"]["objects"]
                r = next(x for x in rows_of if x["truth"] == o["id"])
                other = "a mask over several objects" if r.get("with") == -1 else names.get(r.get("with"), "the building")
                extra = f" with {other}" if "with" in r else ""
                cells.append(r["outcome"] + extra + (f" ({r['score']:.2f})" if r.get("score") else ""))
            shift = f"{o['center_shift_m']:.2f} m" if "center_shift_m" in o else ""
            rows.append([o["name"], o["kind"], shift, "yes" if o["observable"] else "no"] + cells)
        out += [table(rows, ["Object", "Truth", "Shift", "Observable"] + [TITLES[m] for m in MODES])]
    return "\n".join(out) + "\n"


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, help="folder with flat/truth.json and runs/")
    p.add_argument("--out", type=Path, default=REPO / "results")
    p.add_argument("--noise", action="store_true", help="also measure the effect of pose drift")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    start = time.time()
    truth = json.loads((args.data / "flat/truth.json").read_text())
    jobs = [(args.data, s, m, 0.0, 0) for s in SOURCES for m in MODES]
    if args.noise:
        jobs += [(args.data, s, m, d, k) for s in SOURCES for m in MODES for d in (0.01, 0.02, 0.05, 0.1)
                 for k in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        done = dict(pool.map(run, sorted(jobs, key=lambda j: -j[3])))
    runs = {(s, m): done[s, m, 0.0, 0] for s in SOURCES for m in MODES}
    out = {"frozen_commit": FROZEN,
           "settings_changed_since": git("diff", "--name-only", FROZEN, "--", "config/objects.yaml", "config/vocabulary.yaml").split(),
           "matching_code_changed_since": git("diff", "--name-only", FROZEN, "--", *(
               f"ov_objects/{m}.py" for m in ("association", "changes", "config", "geometry", "object_map",
                                              "observations", "perception", "recording"))).split(),
           "inputs": {f"visit{v}_{s}": json.loads((args.data / f"runs/visit{v}_{s}/recording.json").read_text())
                      for v in (1, 2) for s in SOURCES},
           "truth": truth, "runs": {f"{s}/{m}": r for (s, m), r in runs.items()}}
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else str(v)  # noqa: E731
    (args.out / "evaluation.json").write_text(json.dumps(out, indent=1, default=plain) + "\n")
    text = make_tables(runs, truth)
    (args.out / "tables.md").write_text(text)
    if args.noise:
        noise = [{"masks": s, "matcher": m, "drift_rms_m": d, "seed": k, **r["measured"]["counts"]} for (s, m, d, k), r in done.items()]
        (args.out / "pose_noise.json").write_text(json.dumps(noise, indent=0) + "\n")
    live = args.data / "runs/live_tum"
    if live.exists():
        found = {k: json.loads((live / f"{k}.json").read_text()) for k in ("recording", "trajectory_error", "reanchoring")}
        found["playback"] = (live / "playback.txt").read_text().strip()
        (args.out / "live_tum.json").write_text(json.dumps(found, indent=1) + "\n")
    draw(args.out)
    if args.out.resolve() == REPO / "results":
        update_docs.main()
    print(text)
    print(f"{len(jobs)} runs in {time.time() - start:.0f} s, written to {args.out}")


if __name__ == "__main__":
    main()
