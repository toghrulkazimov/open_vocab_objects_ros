#!/usr/bin/env python3
"""Numbers for choosing thresholds, from visit 1 and TUM only. Visit 2 is never read.

Visit 1 is split into two interleaved halves that act as two visits in which nothing
changed. Pairs of the same true object show what "the same" looks like, pairs of different
objects show what "different" looks like, and every reported change is false.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ov_objects.association import MODES, label_agreement  # noqa: E402
from ov_objects.changes import Place, compare_visits, same_place_score  # noqa: E402
from ov_objects.config import Config, default_folder  # noqa: E402
from ov_objects.evaluation import map_quality, score_changes  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402


def line(name, x):
    x = np.asarray(x, dtype=float)
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100]) if len(x) else [np.nan] * 7
    print(f"    {name:34s} n={len(x):5d}  min/5/25/50/75/95/max " + " ".join(f"{v:5.2f}" for v in q))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", type=Path, nargs="+")
    p.add_argument("--config", type=Path, default=default_folder())
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = p.parse_args()
    cfg = Config(args.config, args.set)
    for folder in args.recordings:
        rec = Recording.load(folder)
        has_truth = any(o.truth_id >= 0 for f in rec.observations for o in f)
        print(f"== {folder.name}: {len(rec.stamps)} keyframes, {sum(map(len, rec.observations))} observations")
        blocks = np.arange(len(rec.stamps)) // 4 % 2
        halves = [set(np.nonzero(blocks == h)[0]) for h in (0, 1)]
        for mode in MODES:
            m = cfg.matcher(mode)
            objects = rec.build(m, cfg.map).confirmed()
            text = f"  {mode:10s} {len(objects)} objects"
            if has_truth:
                q = map_quality(objects)
                text += (f" of {q['true_objects']} true: {q['duplicates']} duplicates, {q['separate_parts']} parts, "
                         f"{q['wrongly_merged']} wrongly merged {q['mixtures']}")
            a, b = (rec.visit(m, cfg.map, h) for h in halves)
            changes = compare_visits(a, b, m, cfg.changes)
            count = {s: sum(c.status == s for c in changes) for s in ("unchanged", "moved", "new", "gone", "not_reobserved")}
            print(text + f"\n    halves: {count}")
            if has_truth:
                r = score_changes(a, b, changes, {})
                print("    halves against truth:", {k: r["counts"][k] for k in (
                    "wrong_pairs", "unchanged_correct", "unchanged_reported_changed")}, r["wrong_pairs"][:12])
            if mode != "geometry" or not has_truth:
                continue
            same, other, slabel, olabel, place, overlap_other = [], [], [], [], [], []
            pa = [Place(o.points, b, cfg.changes) for o in a.objects]
            pb = [Place(o.points, a, cfg.changes) for o in b.objects]
            for i, x in enumerate(a.objects):
                for j, y in enumerate(b.objects):
                    s = same_place_score(pa[i], pb[j], cfg.changes.near)
                    if x.truth_id < 0 or y.truth_id < 0:
                        continue
                    equal = x.truth_id == y.truth_id and (rec.info["source"] == "truth" or s > 0.3)
                    if equal:
                        same.append(x.descriptor @ y.descriptor)
                        slabel.append(label_agreement(x.label_votes, y.label_votes))
                        place.append(s)
                    elif x.truth_id != y.truth_id:
                        other.append(x.descriptor @ y.descriptor)
                        olabel.append(label_agreement(x.label_votes, y.label_votes))
                        overlap_other.append(s)
            line("similarity, same object", same)
            line("similarity, different objects", other)
            print("    similarity of different objects, top 10:", np.round(np.sort(other)[-10:], 2))
            line("label agreement, same object", slabel)
            print(f"    label agreement >= 0.5: same {np.mean(np.array(slabel) >= .5):.2f}, different {np.mean(np.array(olabel) >= .5):.3f}")
            line("place overlap, same object", place)
            print("    place overlap of different objects, top 10:", np.round(np.sort(overlap_other)[-10:], 2))
            byid = {}
            for o, t in ((o, o.truth_id) for f in rec.observations for o in f if o.truth_id >= 0):
                byid.setdefault(t, []).append(o.descriptor)
            r = np.random.default_rng(0)
            ref = {t: np.mean(v, 0) / np.linalg.norm(np.mean(v, 0)) for t, v in byid.items()}
            line("one view to own object", [d @ ref[t] for t, v in byid.items() if len(v) > 5
                                            for d in np.array(v)[r.permutation(len(v))[:20]]])


if __name__ == "__main__":
    main()
