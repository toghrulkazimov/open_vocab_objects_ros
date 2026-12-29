#!/usr/bin/env python3
"""Render the presentation video from recorded runs.

make_video.py DATA prepare            clouds, map replay and search answers (once)
make_video.py DATA render SEGMENT     one part as mp4
make_video.py DATA still SEGMENT T    one frame, T in seconds
scripts/make_video.sh DATA            everything

All boxes, labels, changes, search answers and numbers are program output.
"""
import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from ov_objects.changes import GONE, MOVED, NEW, compare_visits  # noqa: E402
from ov_objects.config import Config  # noqa: E402
from ov_objects.geometry import transform  # noqa: E402
from ov_objects.object_map import ObjectMap  # noqa: E402
from ov_objects.recording import Recording  # noqa: E402
from ov_objects.search import rank  # noqa: E402

W, H, FPS = 1920, 1080, 30
INK, SOFT, PANEL = (240, 242, 246), (170, 177, 190), (10, 12, 17)
BLUE, AMBER, GREEN, RED, PINK = (96, 178, 250), (255, 180, 50), (70, 210, 120), (245, 90, 85), (250, 100, 220)
QUERIES = ("something to read", "an orange cushion", "something that tells the time")
SECONDS = {"problem": 10, "visit1": 20, "search": 13.5, "visit2": 27.5, "results": 13, "tum": 7, "credits": 6}
ROOM = dict(target=(-1.35, -2.05, -0.55), yaw=236, pitch=52, distance=9.6)
EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


# Preparation ----------------------------------------------------------------
def read_images(bag, topic, stamps):
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
    wanted, out = np.array(sorted(stamps)), {}
    with AnyReader([bag], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as reader:
        for c, _, raw in reader.messages([c for c in reader.connections if c.topic == topic]):
            m = reader.deserialize(raw, c.msgtype)
            t = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
            k = int(wanted[np.abs(wanted - t).argmin()])
            if abs(k - t) <= 1_000_000:
                a = np.asarray(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
                out[k] = a[:, :, ::-1].copy() if m.encoding == "rgb8" else a.copy()
    return out


def boxes(object_map, T):
    out = []
    for o in object_map.confirmed():
        p = transform(T, o.points)
        out.append((o.id, o.label, p.min(0), p.max(0)))
    return out


def replay(rec, cfg):
    """The object map after every second keyframe, exactly as the live node builds it."""
    m, states = ObjectMap(cfg.matcher("appearance"), rec.K, cfg.map), {}
    m.update_keyframes(rec.stamps, rec.poses)
    for n, (s, d, obs) in enumerate(zip(rec.stamps, rec.depths, rec.observations)):
        m.add_keyframe(s, obs, d, thinned=True)
        if n % 2 == 0:
            states[n] = boxes(m, rec.T_apartment_world)
    m.merge()
    states[len(rec.stamps) - 1] = boxes(m, rec.T_apartment_world)
    return m, states


def prepare(data, out):
    import torch
    from ov_objects.perception import SiglipDescriber
    from video_scene import cloud
    torch.cuda.is_available() and torch.cuda.set_per_process_memory_fraction(0.25)
    cfg = Config(REPO / "config")
    kept, maps = {}, {}
    sources = {"visit1": ("visit1_yoloe", "flat/bags/run1", "/flat/rgb/image_raw"), "visit2": ("visit2_yoloe", "flat/bags/run2", "/flat/rgb/image_raw"),
               "tum": ("live_tum", "tum/fr3_office", "/camera/rgb/image_color")}
    for name, (run, bag, topic) in sources.items():
        rec = Recording.load(data / "runs" / run)
        if name == "tum":  # only to look at it from above: turn the vS-Graphs frame upright
            from ov_objects.geometry import pose_matrix
            t = np.loadtxt(next((data / "tum").glob("*groundtruth.txt")))
            q = t[np.abs(t[:, 0] - rec.stamps[0] * 1e-9).argmin()]
            rec.T_apartment_world = pose_matrix(q[1:4], q[4:8]) @ np.linalg.inv(rec.poses[0])
        table = cloud(rec, read_images(data / bag, topic, rec.stamps), ceiling=None if name == "tum" else 1.62, far=2.6 if name == "tum" else 5.0)
        np.save(out / f"{name}_cloud.npy", table)
        m, states = replay(rec, cfg)
        maps[name] = (m, rec)
        kept[name] = {"states": states, "seconds": (rec.stamps[-1] - rec.stamps[0]) / 1e9, "keyframes": len(rec.stamps),
                      "cameras": [(rec.T_apartment_world @ T) for T in rec.poses], "K": rec.K}
    describer = SiglipDescriber(cfg.raw["models"]["descriptor"])
    m, rec = maps["visit1"]
    kept["search"] = []
    for q in QUERIES:
        hits = rank(describer.text([cfg.raw["search"]["prompt"].format(q)])[0], m.confirmed(), 3)
        kept["search"].append((q, [(o.id, o.label, s, *(lambda p: (p.min(0), p.max(0)))(transform(rec.T_apartment_world, o.points))) for o, s in hits]))
    truth = {int(i): k for i, k in json.loads((data / "flat/truth.json").read_text())["measured"].items()}
    a, b = (maps[k][0].export(maps[k][1].T_apartment_world) for k in ("visit1", "visit2"))
    A, B = {o.id: o for o in a.objects}, {o.id: o for o in b.objects}
    kept["changes"] = []
    for c in compare_visits(a, b, cfg.matcher("appearance"), cfg.changes):
        if c.status in (MOVED, NEW, GONE):
            x, y = A.get(c.first), B.get(c.second)
            right = (x.truth_id == y.truth_id and truth.get(x.truth_id) == "moved" if c.status == MOVED
                     else truth.get(x.truth_id) == "removed" if c.status == GONE else truth.get(y.truth_id) == "new")
            kept["changes"].append({"status": c.status, "right": bool(right), "distance": c.distance, "old": x and (x.label, x.points), "new": y and (y.label, y.points)})
    (out / "video.pkl").write_bytes(pickle.dumps(kept))
    facts = {"search": [(q, [(lab, round(s, 3)) for _, lab, s, *_ in hits]) for q, hits in kept["search"]],
             "changes": {s: [sum(c["status"] == s for c in kept["changes"]), sum(c["status"] == s and not c["right"] for c in kept["changes"])] for s in (MOVED, NEW, GONE)}}
    (REPO / "results/video_facts.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(json.dumps(facts, indent=1))


# Drawing ---------------------------------------------------------------------
_fonts = {}


def font(size, weight="Medium"):
    if (size, weight) not in _fonts:
        _fonts[size, weight] = ImageFont.truetype(f"/usr/share/fonts/opentype/inter/Inter-{weight}.otf", size)
    return _fonts[size, weight]


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class Frame:
    def __init__(self, image=None):
        self.a = np.full((H, W, 3), (18, 21, 28), np.float32) if image is None else image
        self.a = np.ascontiguousarray(np.clip(self.a, 0, 255).astype(np.uint8))

    def blend(self, draw, alpha=1.0):
        if alpha >= 0.999:
            draw(self.a)
        elif alpha > 0.001:
            b = self.a.copy()
            draw(b)
            self.a = cv2.addWeighted(b, alpha, self.a, 1 - alpha, 0)

    def rect(self, x0, y0, x1, y1, color=PANEL, alpha=0.72):
        x0, y0, x1, y1 = (int(v) for v in (max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)))
        part = self.a[y0:y1, x0:x1]
        part[:] = (part * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)

    def text(self, x, y, s, size=40, weight="Medium", color=INK, anchor="la", alpha=1.0, panel=None):
        f = font(size, weight)
        box = f.getbbox(s, anchor=anchor)
        if panel is not None:
            m = size * 0.32
            self.rect(x + box[0] - m, y + box[1] - m * 0.8, x + box[2] + m, y + box[3] + m * 0.8, PANEL, panel * alpha)
        if alpha <= 0.01:
            return
        x0, y0 = int(x + box[0]) - 2, int(y + box[1]) - 2
        w, h = int(box[2] - box[0]) + 5, int(box[3] - box[1]) + 5
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).text((x - x0, y - y0), s, font=f, fill=255, anchor=anchor)
        m = np.asarray(mask, np.float32) / 255 * alpha
        u0, v0, u1, v1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if u1 > u0 and v1 > v0:
            m = m[v0 - y0: v1 - y0, u0 - x0: u1 - x0, None]
            self.a[v0:v1, u0:u1] = (self.a[v0:v1, u0:u1] * (1 - m) + np.array(color) * m).astype(np.uint8)

    def line(self, p, q, color, width=3, alpha=1.0):
        fix = lambda v: tuple(int(round(float(np.clip(c, -9000, 9000)) * 16)) for c in v)  # noqa: E731
        self.blend(lambda a: cv2.line(a, fix(p), fix(q), color, width, cv2.LINE_AA, 4), alpha)

    def box3d(self, cam, lo, hi, color, width=3, alpha=1.0, dashed=False):
        corners = np.array([[(lo, hi)[b >> k & 1][k] for k in range(3)] for b in range(8)])

        def draw(a):
            for i, j in EDGES:
                n = max(2, int(np.linalg.norm(corners[i] - corners[j]) / 0.09)) if dashed else 1
                for k in range(n):
                    if dashed and k % 2:
                        continue
                    ends = [corners[i] + (corners[j] - corners[i]) * t for t in (k / n, (k + 1) / n)]
                    p, z = cam.project(np.array(ends))
                    if (z > 0.05).all() and np.abs(p).max() < 9000:
                        cv2.line(a, *(tuple(int(round(c * 16)) for c in e) for e in p), color, width, cv2.LINE_AA, 4)
        self.blend(draw, alpha)

    def arrow(self, cam, start, end, color, width=5, alpha=1.0, part=1.0):
        s = np.linspace(0, part, 24)[:, None]
        lift = np.minimum(0.35, 0.25 * np.linalg.norm(end - start)) * 4 * s * (1 - s)
        path = start + (end - start) * s
        path[:, 2] += lift[:, 0]
        p, _ = cam.project(path)
        tip = p[-1]
        d = tip - p[-4]
        d = d / (np.linalg.norm(d) + 1e-6)
        n = np.array([-d[1], d[0]])
        size = 5.0 * width

        def draw(a):
            cv2.polylines(a, [np.round(p[:-1] * 16).astype(int)], False, color, width, cv2.LINE_AA, 4)
            cv2.fillPoly(a, [np.round(np.array([tip + d * size * 0.5, tip - d * size * 0.6 + n * size * 0.55, tip - d * size * 0.6 - n * size * 0.55]) * 16).astype(int)], color, cv2.LINE_AA, 4)
        self.blend(draw, alpha)

    def header(self, title, sub=None, alpha=1.0):
        self.rect(0, 0, W, 150 if sub else 104, PANEL, 0.62 * alpha)
        self.text(60, 28, title, 52, "SemiBold", alpha=alpha)
        if sub:
            self.text(60, 98, sub, 30, "Regular", SOFT, alpha=alpha)

    def inset(self, image, x, y, w, caption):
        h = int(w * image.shape[0] / image.shape[1])
        self.a[y:y + h, x:x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(self.a, (x - 2, y - 2), (x + w + 1, y + h + 1), (90, 98, 115), 2)
        self.text(x + 14, y + h - 14, caption, 25, "Medium", anchor="ls", panel=0.75)


class Labels:
    """Labels that never overlap and fade instead of flickering."""

    def __init__(self, size=28):
        self.shown, self.size = {}, size

    def draw(self, frame, items, blocked=(), limit=99):
        """items: key, text, anchor pixel, colour, priority (higher first)."""
        used, chosen, texts = list(blocked), {}, []
        for key, text, (x, y), color, pr in sorted(items, key=lambda i: -(i[4] + 0.6 * (self.shown.get(i[0], 0) > 0.3))):
            w, h = font(self.size, "SemiBold").getlength(text) / 2 + 14, self.size * 0.85
            r = (x - w, y - 2 * h, x + w, y)
            if len(chosen) >= limit or texts.count(text) >= 2 or r[0] < 5 or r[2] > W - 5 or r[1] < 155 or r[3] > H - 5:
                continue
            if any(r[0] < u[2] and r[2] > u[0] and r[1] < u[3] and r[3] > u[1] for u in used):
                continue
            used.append(r)
            texts.append(text)
            chosen[key] = (text, x, y - h, color)
        for key, text, (x, y), color, _ in items:
            a = self.shown.get(key, 0.0)
            a = min(1.0, a + 0.12) if key in chosen else max(0.0, a - 0.12)
            self.shown[key] = a
            if a > 0.02:
                frame.text(x, y - self.size * 0.85, text, self.size, "SemiBold", color, "mm", a, panel=0.72)


def top(cam, lo, hi):
    p, _ = cam.project([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])
    return p[0] - (0, 10)


# Segments: each returns a function of the time in seconds ----------------------
class Video:
    def __init__(self, data, out):
        import torch
        torch.cuda.is_available() and torch.cuda.set_per_process_memory_fraction(0.12)
        self.data, self.out = data, out
        self.kept = pickle.loads((out / "video.pkl").read_bytes())
        self.results = json.loads((REPO / "results/evaluation.json").read_text())

    def scene(self, name, extra=None):
        from video_scene import Scene
        t = np.load(self.out / f"{name}_cloud.npy")
        return Scene(t if extra is None else np.concatenate([t, extra]))

    def shot(self, name, n):
        return cv2.imread(str(self.out / name / "images" / f"{n:04d}.jpg"))[:, :, ::-1]

    def camera(self, **change):
        from video_scene import Camera
        return Camera(**{**ROOM, **change})

    def problem(self):
        one, two = self.scene("visit1"), self.scene("visit2")

        def draw(t):
            if t < 4.6:
                f = Frame(one.render(self.camera(yaw=226 + 2.2 * t, distance=11.8, shift=(110, 95)), gray=0.85, dim=0.8))
                f.rect(0, 0, W, 210, PANEL, 0.62)
                f.text(W / 2, 38, "vS-Graphs maps walls, floors and rooms", 64, "SemiBold", anchor="ma", alpha=ease(t / 0.6))
                f.text(W / 2, 130, "but not the objects inside them", 48, "Regular", SOFT, "ma", ease((t - 1.6) / 0.6))
            else:
                from video_scene import Camera
                size = (W // 2 - 2, H)
                f = Frame()
                for k, s in enumerate((one, two)):
                    cam = Camera(**{**ROOM, "yaw": 236, "distance": 14.2}, size=size, shift=(45, 70))
                    f.a[:, k * (W // 2 + 2): k * (W // 2 + 2) + size[0]] = np.clip(s.render(cam), 0, 255).astype(np.uint8)
                    f.text(W * (0.25 + 0.5 * k), H - 90, f"Visit {k + 1}", 52, "SemiBold", anchor="mm", panel=0.7)
                f.rect(0, 0, W, 210, PANEL, 0.62)
                f.text(W / 2, 38, "Homes change between two visits", 64, "SemiBold", anchor="ma")
                f.text(W / 2, 130, "Which objects moved, appeared or disappeared?", 48, "Regular", SOFT, "ma", ease((t - 5.6) / 0.6))
            return f
        return draw

    def grow(self, name, title, seconds, sub):
        scene, k = self.scene(name), self.kept[name]
        speed = k["seconds"] / seconds
        labels = Labels()

        def draw(t):
            n = min(k["keyframes"] - 1, int(t / seconds * k["keyframes"]))
            state = k["states"][max(s for s in k["states"] if s <= n)]
            cam = self.camera(yaw=230 + 10 * t / (seconds + 3), distance=11.4, shift=(290, 60))
            f = Frame(scene.render(cam, upto=n))
            T, items = k["cameras"][n], []
            c, _ = cam.project(np.array([T[:3, 3]] + [T[:3, 3] + T[:3, :3] @ np.array(v) * 0.35 for v in ((-1, -.75, 1), (1, -.75, 1), (1, .75, 1), (-1, .75, 1))]))
            for i in range(1, 5):
                f.line(c[0], c[i], (255, 255, 255), 2)
                f.line(c[i], c[i % 4 + 1], (255, 255, 255), 2)
            for i, label, lo, hi in state:
                f.box3d(cam, lo, hi, BLUE, 2)
                items.append((i, label, top(cam, lo, hi), INK, float(np.prod(np.maximum(hi - lo, 0.05)) ** (1 / 3))))
            labels.draw(f, items, blocked=[(0, 560, 670, H), (1500, 940, W, H)])
            f.header(title, sub.format(speed=speed))
            f.inset(self.shot(name, n), 48, 572, 610, "Robot camera with detected objects")
            f.text(W - 60, H - 100, f"{len(state)} objects", 52, "SemiBold", BLUE, "rs", panel=0.7)
            f.text(W - 60, H - 46, f"keyframe {n + 1} of {k['keyframes']}", 32, "Regular", SOFT, "rs", panel=0.7)
            return f
        return draw

    def visit1(self):
        return self.grow("visit1", "Visit 1: the object map grows", 16.5, "Simulated apartment with true camera poses.  Playback {speed:.0f}x")

    def search(self):
        scene, each = self.scene("visit1"), SECONDS["search"] / len(QUERIES)

        def draw(t):
            i = min(len(QUERIES) - 1, int(t / each))
            u = t - i * each
            q, hits = self.kept["search"][i]
            lo, hi = hits[0][3], hits[0][4]
            before = ROOM["target"] if i == 0 else (self.kept["search"][i - 1][1][0][3] + self.kept["search"][i - 1][1][0][4]) / 2
            go = ease((u - 0.9) / 1.3)
            views = ((236, 52), (236, 74), (240, 46), (232, 34))  # start, then one per query
            start = dict(target=np.array(before), distance=11.4 if i == 0 else 4.6)
            cam = self.camera(target=start["target"] * (1 - go) + (lo + hi) / 2 * go, distance=start["distance"] * (1 - go) + 4.6 * go,
                              yaw=views[i][0] * (1 - go) + views[i + 1][0] * go + 1.2 * u, pitch=views[i][1] * (1 - go) + views[i + 1][1] * go,
                              shift=(330, 40))
            f = Frame(scene.render(cam, dim=1 - 0.25 * go))
            found = ease((u - 1.6) / 0.4)
            f.box3d(cam, lo, hi, PINK, 6, found)
            if found > 0.05:
                p = top(cam, lo, hi)
                f.text(p[0], p[1] - 30, hits[0][1], 38, "SemiBold", PINK, "mm", found, panel=0.8)
            f.header("Search the map in plain words", "Ranked by similarity between the text and the picture of each object. Not a probability")
            f.rect(60, 190, 800, 290, (32, 37, 48), 0.95)
            typed = q[: int(u / 0.9 * len(q)) + 1] if u < 0.9 else q
            f.text(88, 240, typed + ("|" if u < 1.2 and int(u * 6) % 2 == 0 else ""), 46, "Medium", anchor="lm")
            for n, (_, label, s, *_) in enumerate(hits):
                a = ease((u - 1.6 - 0.2 * n) / 0.3)
                f.rect(60, 306 + 74 * n, 800, 372 + 74 * n, PANEL, 0.8 * a)
                f.text(88, 339 + 74 * n, f"{n + 1}.  {label}", 38, "SemiBold" if n == 0 else "Regular", PINK if n == 0 else INK, "lm", a)
                f.text(772, 339 + 74 * n, f"{s:.3f}", 34, "Regular", SOFT, "rm", a)
            return f
        return draw

    def visit2(self):
        C = self.kept["changes"]
        ghosts = []
        for c in C:
            if c["old"] and c["right"]:
                p = c["old"][1]
                color = np.array(AMBER if c["status"] == MOVED else RED, np.float32) * 0.8
                ghosts.append(np.column_stack([p, np.tile(color, (len(p), 1)), np.zeros((len(p), 3)), np.zeros(len(p))]).astype(np.float32))
        plain, marked = self.scene("visit2"), self.scene("visit2", np.concatenate(ghosts))
        grow, k = 5.0, self.kept["visit2"]
        phases = ((MOVED, 6.8, AMBER, "MOVED"), (NEW, 15.8, GREEN, "NEW"), (GONE, 20.0, RED, "GONE"))
        labels = Labels(32)
        centre = lambda p: (p.min(0) + p.max(0)) / 2  # noqa: E731

        # One close-up and one list per kind of change.
        views, lists = {}, {}
        for status, *_ in phases:
            good = [c for c in C if c["status"] == status and c["right"]]
            points = [centre(c[k_][1]) for c in good for k_ in ("old", "new") if c[k_]]
            views[status] = (np.min(points, 0) + np.max(points, 0)) / 2 if status != MOVED else np.mean(points, 0)
            groups = {}
            for c in good:
                groups.setdefault((c["new"] or c["old"])[0], []).append(c["distance"])
            lists[status] = [(f"{len(d)} {n}s" if len(d) > 1 else n, "" if status != MOVED else
                              f"{min(d):.1f} to {max(d):.1f} m" if len(d) > 1 else f"{d[0]:.1f} m")
                             for n, d in sorted(groups.items(), key=lambda g: -max(g[1]))]
        shots = ((0.0, np.array(ROOM["target"]), 12.2, 52, 70, 25), (5.4, views[MOVED] - [0, 0, 0.25], 6.6, 44, -230, 25),
                 (15.0, views[NEW], 8.3, 52, -200, 20), (19.6, views[GONE], 9.0, 54, -200, -70), (24.2, np.array(ROOM["target"]), 12.2, 52, 0, 25))

        def draw(t):
            n = min(k["keyframes"] - 1, int(t / grow * k["keyframes"]))
            on = ease((t - 5.4) / 0.6)
            place = shots[0]
            for shot in shots[1:]:
                u = ease((t - shot[0]) / 1.3)
                place = [None] + [x * (1 - u) + y * u for x, y in zip(place[1:], shot[1:])]
            cam = self.camera(target=place[1], yaw=228 + 0.6 * t, distance=place[2], pitch=place[3], shift=(place[4], place[5]))
            now = [p for p in phases if t >= p[1] - 0.9]
            now = now[-1][0] if now and t < 24.2 else None
            f = Frame((marked if t > 5.6 else plain).render(cam, upto=n, gray=0.75 * on, dim=1 - 0.3 * on))
            items = []
            for i, c in enumerate(C):
                begin, color, word = next((b, col, w) for s, b, col, w in phases if s == c["status"])
                a = ease((t - begin - 0.05 * i % 1.0) / 0.5)
                if a <= 0:
                    continue
                if now and now != c["status"]:
                    a *= 0.22
                if not c["right"]:
                    color = (150, 156, 168)
                big = max(np.ptp(c[k_][1], 0).max() for k_ in ("old", "new") if c[k_]) > 0.85
                width = (4 if big else 3) if c["right"] else 2
                if c["old"]:
                    p = c["old"][1]
                    f.box3d(cam, p.min(0), p.max(0), color, width if c["status"] == GONE else 2, a * (1 if c["status"] == GONE else 0.75), dashed=True)
                    if c["status"] == GONE:
                        items.append((i, f"GONE: {c['old'][0]}" if c["right"] else f"wrong: {c['old'][0]}", top(cam, p.min(0), p.max(0)), color, 3 + np.ptp(p, 0).max()))
                if c["new"]:
                    p = c["new"][1]
                    f.box3d(cam, p.min(0), p.max(0), color, width, a)
                    size = np.ptp(p, 0).max()
                    text = f"{word}: {c['new'][0]}" if c["right"] else ("wrong pair" if c["status"] == MOVED else f"wrong: {c['new'][0]}")
                    if now in (None, c["status"]):
                        items.append((i, text, top(cam, p.min(0), p.max(0)), color, (5 + size) if c["right"] else 0.1 * size))
                if c["old"] and c["new"]:
                    f.arrow(cam, centre(c["old"][1]), centre(c["new"][1]), color, (6 if big else 3) if c["right"] else 2, a, ease((t - begin) / 1.2))
            labels.draw(f, items, blocked=[(0, 940, W, H)] + ([(W - 560, 190, W, 360 + 62 * len(lists[now]))] if now else []))
            if t < 5.4:
                f.header("Visit 2: the same apartment, later", f"Simulated apartment with true camera poses.  Playback {k['seconds'] / grow:.0f}x")
            else:
                f.header("What changed since visit 1?", "Detected (YOLOE) masks, appearance matcher. Every reported change is drawn, wrong ones in grey")
            for status, begin, color, _ in phases:
                end = {MOVED: 15.0, NEW: 19.6, GONE: 24.2}[status]
                a, rows = ease((t - begin - 0.6) / 0.6) * (1 - ease((t - end) / 0.4)), lists[status]
                if a > 0.01:
                    f.rect(W - 560, 190, W - 40, 262 + 62 * len(rows), PANEL, 0.8 * a)
                    f.text(W - 530, 206, {MOVED: "Found again, and how far", NEW: "Correctly reported as new", GONE: "Correctly reported as gone"}[status],
                           34, "SemiBold", color, alpha=a)
                    for j, (name, far) in enumerate(rows):
                        f.text(W - 530, 285 + 62 * j, name, 38, "Medium", anchor="lm", alpha=a)
                        f.text(W - 70, 285 + 62 * j, far, 36, "Regular", SOFT, "rm", a)
                    y = 262 + 62 * len(rows)
                    f.rect(W - 560, y + 10, W - 40, y + 92, PANEL, 0.8 * a)
                    f.text(W - 530, y + 20, "Names are the detector's words:", 26, "Regular", SOFT, alpha=a)
                    f.text(W - 530, y + 54, "toaster = coffee machine, bowl = cup", 26, "Regular", SOFT, alpha=a)
            x = 60
            f.rect(0, H - 118, W, H, PANEL, 0.7 * on)
            for s, begin, color, word in phases:
                a = ease((t - begin) / 0.5)
                got = [c for c in C if c["status"] == s]
                bad = sum(not c["right"] for c in got)
                f.text(x, H - 60, f"{word}  {len(got)}", 50, "Bold", color, "lm", a)
                x += font(50, "Bold").getlength(f"{word}  {len(got)}") + 18
                note = f"reported, {bad} wrong"
                f.text(x, H - 56, note, 32, "Regular", SOFT, "lm", a)
                x += font(32, "Regular").getlength(note) + 70
            return f
        return draw

    def results_table(self):
        runs, truth = self.results["runs"], self.results["truth"]["objects"]
        moved = sum(o["kind"] == "moved" for o in truth)
        names = (("geometry", "Geometry only"), ("label", "Geometry + class label"), ("appearance", "Geometry + appearance"))

        def draw(t):
            f = Frame()
            f.text(120, 90, "Which evidence recognises moved objects?", 66, "SemiBold")
            f.text(120, 182, f"One simulated apartment, {moved} objects listed as moved, thresholds fixed before scoring", 36, "Regular", SOFT)
            cols = (930, 1160, 1480, 1710)
            f.text(1045, 292, "Detected masks", 40, "SemiBold", anchor="mm")
            f.text(1595, 292, "True masks", 40, "SemiBold", anchor="mm")
            for x, s in zip(cols, ("found again", "wrong pairs") * 2):
                f.text(x, 352, s, 32, "Regular", SOFT, "mm")
            for i, (m, name) in enumerate(names):
                a, y = ease((t - 0.6 - 0.9 * i) / 0.5), 460 + 130 * i
                if m == "appearance":
                    f.rect(90, y - 60, W - 90, y + 60, (28, 58, 62), 0.9 * a)
                f.text(120, y, name, 48, "SemiBold" if m == "appearance" else "Medium", anchor="lm", alpha=a)
                for j, source in enumerate(("yoloe", "truth")):
                    c = runs[f"{source}/{m}"]["counts"]
                    f.text(cols[2 * j], y, f"{c['moved_correct']} of {moved}", 58, "Bold", (90, 220, 190) if m == "appearance" else INK, "mm", a)
                    f.text(cols[2 * j + 1], y, str(c["wrong_pairs"]), 58, "Medium", INK, "mm", a)
            a = ease((t - 4.4) / 0.6)
            f.text(120, 850, "Appearance finds more moved objects, but with detected masks it makes as many", 40, "Medium", alpha=a)
            f.text(120, 904, "wrong pairs as labels. Identical objects are told apart only by their distance.", 40, "Medium", alpha=a)
            f.text(120, 984, "Geometry cannot recognise an object that no longer overlaps its old place, by definition.", 32, "Regular", SOFT, alpha=a)
            return f
        return draw

    def tum(self):
        scene, k = self.scene("tum"), self.kept["tum"]
        live = json.loads((REPO / "results/live_tum.json").read_text())["recording"]
        speed, images = k["seconds"] / SECONDS["tum"], sorted((self.out / "tum/images").glob("*.jpg"))
        labels = Labels(26)
        last = k["states"][max(k["states"])]
        centre = np.median([(lo + hi) / 2 for _, _, lo, hi in last], 0)

        def draw(t):
            n = min(k["keyframes"] - 1, int(t / SECONDS["tum"] * k["keyframes"]))
            f = Frame()
            from video_scene import Camera
            cam = Camera(target=centre, yaw=100 + 6 * t, pitch=50, distance=5.4, shift=(450, 60))
            f = Frame(scene.render(cam, upto=n))
            items = []
            for i, label, lo, hi in k["states"][max(s for s in k["states"] if s <= n)]:
                f.box3d(cam, lo, hi, BLUE, 1, 0.6)
                items.append((i, label, top(cam, lo, hi), INK, float(np.ptp(np.stack([lo, hi]), 0).max())))
            labels.draw(f, items, blocked=[(0, 0, 900, H)], limit=18)
            f.header("Real camera: vS-Graphs and the object map run together, live",
                     f"TUM RGB-D recording. {live['keyframes']} keyframes mapped at normal speed, {live['keyframes_dropped']} dropped.  Shown at {speed:.0f}x")
            image = cv2.imread(str(images[min(len(images) - 1, int(n / k["keyframes"] * len(images)))]))[:, :, ::-1]
            f.inset(image, 48, 260, 830, "Camera with detected objects")
            return f
        return draw

    def credits(self):
        lines = (("Limits", ("One simulated apartment, true camera poses for the two visits",
                             "2 cm of pose drift already causes false changes",
                             "Search finds only what the detector found")),
                 ("Built on", ("vS-Graphs, YOLOE, SigLIP 2, ROS 2 Jazzy",
                               "Data: Schmid et al. (Panoptic Multi-TSDFs), TUM RGB-D")))

        def draw(t):
            f = Frame()
            f.text(120, 90, "Open-vocabulary objects for vS-Graphs", 66, "SemiBold")
            y = 240
            for title, rows in lines:
                f.text(120, y, title, 44, "SemiBold", BLUE)
                for r in rows:
                    y += 66
                    f.text(120, y, r, 44, "Regular")
                y += 116
            f.text(120, 950, "github.com/toghrulkazimov/open_vocab_objects_ros", 48, "SemiBold", (90, 220, 190))
            return f
        return draw

    def segment(self, name):
        return getattr(self, "results_table" if name == "results" else name)()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("action", choices=("prepare", "render", "still"))
    p.add_argument("segment", nargs="?", choices=tuple(SECONDS))
    p.add_argument("seconds", nargs="*", type=float)
    args = p.parse_args()
    out = args.data / "runs/video"
    if args.action == "prepare":
        return prepare(args.data, out)
    draw = Video(args.data, out).segment(args.segment)
    if args.action == "still":
        for t in args.seconds:
            for u in np.arange(max(0, t - 0.4), t, 1 / FPS):  # let the labels fade in
                draw(u)
            cv2.imwrite(str(out / f"still_{args.segment}_{t:04.1f}.jpg"), draw(t).a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        return None
    target = out / f"part_{args.segment}.mp4"
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-maxrate", "9M", "-bufsize", "18M", "-pix_fmt", "yuv420p", "-threads", "4", str(target)], stdin=subprocess.PIPE)
    total = int(SECONDS[args.segment] * FPS)
    for i in range(total):
        f = draw(i / FPS)
        edge = min(i if args.segment != "problem" else total, total - 1 - i) / 9  # short fade between the parts
        pipe.stdin.write((f.a if edge >= 1 else (f.a * edge).astype(np.uint8)).tobytes())
    pipe.stdin.close()
    return pipe.wait()


if __name__ == "__main__":
    sys.exit(main())
