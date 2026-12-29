#!/usr/bin/env python3
"""Copy the generated tables into README.md and docs/RESULTS.md, between marker comments.

No number is typed by hand: the text between <!-- NAME --> and <!-- /NAME --> is replaced.
"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sections(path):
    """Generated markdown split at its headings."""
    out, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            name = line.strip("# ")
            out[name] = []
        elif name:
            out[name].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def main():
    s = sections(REPO / "results/tables.md")
    e = json.loads((REPO / "results/evaluation.json").read_text())
    noise = REPO / "results/pose_noise.json"
    blocks = {
        "changes-table": s["Changes between the visits"], "measured-table": s["The same with the measured change list"],
        "maps-table": s["Object maps of each visit"], "objects-true": s["Every changed object, true masks"],
        "objects-yoloe": s["Every changed object, YOLOE masks"],
        "statuses-table": "\n".join(["| Masks and matcher | " + " | ".join(next(iter(e["runs"].values()))["statuses"]) + " |",
                                     "|" + "---|" * 6] + [f"| {k.replace('/', ', ')} | " + " | ".join(map(str, r["statuses"].values())) + " |"
                                                          for k, r in e["runs"].items()])}
    blocks["lookalikes-table"] = s["Moved objects and their lookalikes"]
    live = REPO / "results/live_tum.json"
    if live.exists():
        x = json.loads(live.read_text())
        r, t, a = x["recording"], x["trajectory_error"]["keyframes_final"], x["reanchoring"]
        cm = lambda k: f"{a[k]['median']} cm median, {a[k]['max']} cm largest"  # noqa: E731
        blocks["live-table"] = "\n".join(["| Measure | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in (
            ("Playback speed", x["playback"].removeprefix("rate ") + " x"),
            ("Keyframes mapped", r["keyframes"]), ("Keyframes dropped", r["keyframes_dropped"]),
            ("Longest queue of waiting keyframes", r["longest_queue"]),
            ("Time per keyframe", f"{sum(r['seconds_per_keyframe'].values()):.2f} s, of which perception {r['seconds_per_keyframe']['perception']:.2f} s"),
            ("Map objects", a["objects"]),
            ("Keyframe error of vS-Graphs (RMSE, full alignment)", f"{100 * t['aligned_full_trajectory']['translation_m']['rmse']:.1f} cm, "
             f"{t['aligned_full_trajectory']['rotation_deg']['rmse']:.2f} degrees"),
            ("Keyframes removed by vS-Graphs after mapping", a["keyframes_culled_by_vsgraphs"]),
            ("Object shift caused by pose corrections", cm("object_shift_by_corrections_cm")),
            ("Object position error with the first poses", cm("object_error_with_first_poses_cm")),
            ("Object position error after following the corrections", cm("object_error_after_reanchoring_cm")))])
    queries = REPO / "results/queries.md"
    if queries.exists():
        blocks["queries-table"] = queries.read_text().split("-->", 1)[1].strip()
    if noise.exists():
        rows = ["| Masks | Matcher | Drift (cm) | Moved, found again | Wrong pairs | Unchanged, reported as changed |", "|" + "---|" * 6]
        groups = {}
        for x in json.loads(noise.read_text()):
            groups.setdefault((x["masks"], x["matcher"], x["drift_rms_m"]), []).append(x)
        for (masks, matcher, d), xs in sorted(groups.items(), key=lambda g: (g[0][0] != "truth", ["geometry", "label", "appearance"].index(g[0][1]), g[0][2])):
            span = []
            for k in ("moved_correct", "wrong_pairs", "unchanged_reported_changed"):
                v = [x[k] for x in xs]
                span.append(str(v[0]) if min(v) == max(v) else f"{min(v)} to {max(v)}")
            rows.append(f"| {masks} | {matcher} | {100 * d:.0f} | " + " | ".join(span) + " |")
        blocks["noise-table"] = "\n".join(rows)
    for doc in (REPO / "README.md", REPO / "docs/RESULTS.md"):
        if not doc.exists():
            continue
        text = doc.read_text()
        for name, body in blocks.items():
            text = re.sub(rf"(<!-- {name} -->).*?(<!-- /{name} -->)", lambda m, b=body: f"{m[1]}\n{b}\n{m[2]}", text, flags=re.S)
        doc.write_text(text)


if __name__ == "__main__":
    main()
