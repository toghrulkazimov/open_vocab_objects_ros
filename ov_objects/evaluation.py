"""Scoring against the dataset's object IDs. Nothing in here feeds back into matching."""
from collections import Counter, defaultdict

from .changes import GONE, MOVED, NEW, UNCHANGED
from .geometry import overlap


def map_quality(objects, near=0.02, min_overlap=0.5):
    """Duplicates and wrong merges in one visit.

    duplicates      extra map objects on the same surface as another one of the same true object
    separate_parts  extra map objects elsewhere on the same true object, such as the pillows of
                    a sofa or the books of a stack, which the dataset counts as one object
    wrongly_merged  map objects mixing two true objects, each with at least 2 views and 20 %
    """
    groups = defaultdict(list)
    for o in objects:
        groups[o.truth_id].append(o)
    duplicates = parts = 0
    for truth, group in groups.items():
        if truth < 0:
            continue
        group = sorted(group, key=lambda o: -len(o.points))
        for i, o in enumerate(group[1:], 1):
            if any(max(overlap(o.points, g.points, near)) >= min_overlap for g in group[:i]):
                duplicates += 1
            else:
                parts += 1
    mixed = []
    for o in objects:
        c = Counter(x.truth_id for x in o.observations if x.truth_id >= 0)
        n = sum(c.values())
        big = [t for t, k in c.items() if k >= 2 and k >= 0.2 * n]
        if len(big) > 1:
            mixed.append((o.id, sorted(big)))
    return {"objects": len(objects), "true_objects": len([t for t in groups if t >= 0]),
            "duplicates": duplicates, "separate_parts": parts, "wrongly_merged": len(mixed), "mixtures": mixed}


def score_changes(first, second, changes, truth):
    """Compare a change list with the truth.

    truth maps a dataset ID to 'moved', 'new' or 'removed'; every other ID is unchanged.
    """
    A, B = {o.id: o for o in first.objects}, {o.id: o for o in second.objects}
    of_first = {c.first: c for c in changes if c.first is not None}
    of_second = {c.second: c for c in changes if c.second is not None}
    n = Counter()
    wrong, falsely_changed = [], set()
    for c in changes:
        ta = A[c.first].truth_id if c.first is not None else None
        tb = B[c.second].truth_id if c.second is not None else None
        if ta is not None and tb is not None:
            if ta < 0 or tb < 0:
                n["pairs_without_truth"] += 1
            elif ta != tb:
                n["wrong_pairs"] += 1
                wrong.append((ta, tb, c.status))
            elif ta not in truth:
                n["unchanged_correct" if c.status == UNCHANGED else "unchanged_reported_moved"] += 1
                if c.status == MOVED:
                    falsely_changed.add(ta)
        elif c.status == GONE:
            n["gone_correct" if truth.get(ta) == "removed" else "gone_false"] += 1
            if ta not in truth:
                n["unchanged_reported_gone"] += 1
                falsely_changed.add(ta)
        elif c.status == NEW:
            n["new_correct_parts" if truth.get(tb) == "new" else "new_false"] += 1
            if tb not in truth:
                n["unchanged_reported_new"] += 1
                falsely_changed.add(tb)
    # The true-object view: the map object with the most points stands for the true object.
    main_a, main_b = {}, {}
    for table, objects in ((main_a, first.objects), (main_b, second.objects)):
        for o in sorted(objects, key=lambda o: len(o.points)):
            table[o.truth_id] = o
    rows = []
    for t, kind in truth.items():
        a, b = main_a.get(t), main_b.get(t)
        row = {"truth": t, "kind": kind, "outcome": None}
        if kind == "moved":
            if a is None or b is None:
                row["outcome"] = "not in map " + " or map ".join([k for k, o in (("1", a), ("2", b)) if o is None])
            else:
                ca = of_first[a.id]
                if ca.second is not None:
                    other = B[ca.second].truth_id
                    if other != t:
                        row["outcome"], row["with"] = "wrong pair", other
                    elif ca.status == MOVED:
                        row["outcome"] = "re-identified as moved"
                    else:
                        row["outcome"] = "paired, but called unchanged"
                    row["distance"] = round(ca.distance, 2)
                else:
                    cb = of_second[b.id]
                    row["outcome"] = f"not paired: {_say(ca)} in map 1, {_say(cb)} in map 2"
                row["score"] = round(ca.score, 3)
            n["moved_correct"] += row["outcome"] == "re-identified as moved"
            n["moved_called_unchanged"] += row["outcome"] == "paired, but called unchanged"
        else:
            o, table = (b, of_second) if kind == "new" else (a, of_first)
            if o is None:
                row["outcome"] = "not in map " + ("2" if kind == "new" else "1")
            else:
                c = table[o.id]
                if c.first is not None and c.second is not None:
                    row["outcome"] = "wrong pair"
                    row["with"] = A[c.first].truth_id if kind == "new" else B[c.second].truth_id
                    row["score"] = round(c.score, 3)
                else:
                    row["outcome"] = _say(c)
                if kind == "new":
                    n["new_correct"] += c.status == NEW
        rows.append(row)
    keys = ("moved_correct", "moved_called_unchanged", "wrong_pairs", "new_correct", "new_false", "gone_correct",
            "gone_false", "unchanged_correct", "unchanged_reported_moved", "unchanged_reported_gone",
            "unchanged_reported_new", "pairs_without_truth")
    counts = {k: int(n[k]) for k in keys}
    # Distinct true objects, so one object reported as both gone and new counts once.
    counts["unchanged_reported_changed"] = len(falsely_changed)
    # Correct "gone" is counted per true object, like "new".
    counts["gone_correct"] = sum(r["kind"] == "removed" and r["outcome"] == "gone" for r in rows)
    return {"counts": counts, "objects": rows, "wrong_pairs": wrong}


def _say(c):
    if c.status in (GONE, NEW):
        return c.status
    if c.first is not None and c.second is not None:
        return "paired with another object"
    return f"not re-observed ({c.reason})"
