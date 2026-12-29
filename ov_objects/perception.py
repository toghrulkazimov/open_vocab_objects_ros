"""From images to observations. The models are imported only when they are used."""
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import backproject, largest_cluster, voxel_downsample
from .observations import Observation

LABEL_PROMPT = "this is a photo of a {}."


def models_folder():
    return Path(os.environ.get("OV_MODELS", Path.home() / ".cache/ov_objects"))


def limit_gpu_memory(fraction):
    """The GPU is shared, so this process takes at most this share of it."""
    import torch
    if torch.cuda.is_available() and fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))


def use_working_nms():
    """Run box suppression on the CPU if torchvision has no GPU code for this card.

    The torchvision build in the vS-Graphs image lacks kernels for the RTX 5090. Only this
    process is changed, not the installed package.
    """
    import torch
    import torchvision
    if not torch.cuda.is_available():
        return
    try:
        one = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda")
        torchvision.ops.nms(one, torch.ones(1, device="cuda"), 0.5)
    except RuntimeError:
        original = torchvision.ops.nms
        torchvision.ops.nms = lambda boxes, scores, iou: original(
            boxes.float().cpu(), scores.float().cpu(), iou).to(boxes.device)


@dataclass
class Detection:
    mask: np.ndarray
    label: str = ""
    score: float = 1.0
    truth_id: int = -1


def remove_duplicate_masks(detections, max_iou=0.6):
    """Keep the best-scored of masks that cover the same pixels, whatever their labels."""
    kept = []
    for d in sorted(detections, key=lambda d: -d.score):
        area = d.mask.sum()
        for k in kept:
            both = np.count_nonzero(d.mask & k.mask)
            if both and both / (area + k.mask.sum() - both) > max_iou:
                break
        else:
            kept.append(d)
    return kept


def lift_mask(depth, mask, K, zmin=0.3, zmax=5.0, erode=1, voxel=0.02, link=0.06, min_points=30):
    """Points of the largest connected part of a mask, in the camera frame, or None."""
    m = mask.astype(np.uint8)
    if erode:
        # A border of zeros keeps masks that touch the image edge from being cut there.
        m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=erode, borderType=cv2.BORDER_REPLICATE)
    points = voxel_downsample(backproject(depth, m.astype(bool), K, zmin, zmax), voxel)
    if len(points) < min_points:
        return None
    points = points[largest_cluster(points, link)]
    return points if len(points) >= min_points else None


def crop(image, mask, margin=0.1):
    """Bounding box of the mask with a little context around it."""
    v, u = np.nonzero(mask)
    h, w = v.max() - v.min() + 1, u.max() - u.min() + 1
    dv, du = int(round(h * margin)) + 2, int(round(w * margin)) + 2
    return image[max(0, v.min() - dv):v.max() + dv + 1, max(0, u.min() - du):u.max() + du + 1]


class YoloeDetector:
    """Open-vocabulary detector and segmenter."""

    def __init__(self, vocabulary, weights="yoloe-26l-seg.pt", confidence=0.25, image_size=640, device="cuda"):
        os.environ["YOLO_AUTOINSTALL"] = "false"
        from ultralytics import YOLOE, settings
        use_working_nms()
        folder = models_folder()
        if settings.get("weights_dir") != str(folder):
            settings.update({"weights_dir": str(folder)})  # where set_classes finds mobileclip2_b.ts
        self.model = YOLOE(str(folder / weights)).to(device)
        self.confidence, self.image_size, self.device = confidence, image_size, device
        self.set_vocabulary(vocabulary)

    def set_vocabulary(self, words):
        self.vocabulary = list(words)
        self.model.set_classes(self.vocabulary)

    def __call__(self, bgr):
        r = self.model.predict(bgr, conf=self.confidence, imgsz=self.image_size, retina_masks=True,
                               device=self.device, verbose=False)[0]
        if r.masks is None:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5
        return [Detection(m, self.vocabulary[int(c)], float(s)) for m, c, s in
                zip(masks, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]


class SiglipDescriber:
    """SigLIP 2 image and text descriptors as unit vectors in one shared space."""

    def __init__(self, folder="siglip2-base-patch16-224", device="cuda"):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
        path = str(models_folder() / folder)
        self.torch, self.device = torch, device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(path, dtype=self.dtype).to(device).eval()
        self.images = AutoImageProcessor.from_pretrained(path, use_fast=False)
        self.tokens = AutoTokenizer.from_pretrained(path)

    def _unit(self, x):
        x = x.float()
        return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float64)

    def describe(self, bgr_crops):
        if not bgr_crops:
            return np.zeros((0, 768))
        px = self.images(images=[c[..., ::-1].copy() for c in bgr_crops], return_tensors="pt")["pixel_values"]
        with self.torch.inference_mode():
            return self._unit(self.model.get_image_features(pixel_values=px.to(self.device, self.dtype)))

    def text(self, texts):
        # This model family was trained on lower-case text padded to 64 tokens.
        t = self.tokens([s.lower() for s in texts], padding="max_length", max_length=64,
                        truncation=True, return_tensors="pt")
        with self.torch.inference_mode():
            return self._unit(self.model.get_text_features(input_ids=t["input_ids"].to(self.device)))


def true_masks(ids, allowed):
    """Masks cut out with the dataset's object IDs. No name and no label is taken from it."""
    return [Detection(ids == i, truth_id=int(i)) for i in np.unique(ids) if int(i) in allowed]


def majority_id(mask, ids):
    """Dataset ID that covers most of a detected mask, for scoring only."""
    values, counts = np.unique(ids[mask], return_counts=True)
    i = counts.argmax()
    return int(values[i]) if counts[i] >= 0.5 * mask.sum() else -1


class FramePerception:
    """Detect, lift to 3D and describe the objects of one keyframe."""

    def __init__(self, K, describer, detector=None, vocabulary=(), true_ids=None, min_area=100,
                 max_iou=0.6, zmin=0.3, zmax=5.0, min_points=30, margin=0.1):
        self.K, self.describer, self.detector = K, describer, detector
        self.true_ids = true_ids
        self.min_area, self.max_iou, self.margin = min_area, max_iou, margin
        self.lift = dict(zmin=zmin, zmax=zmax, min_points=min_points)
        self.words = list(vocabulary)
        if detector is None:
            self.word_vectors = describer.text([LABEL_PROMPT.format(w) for w in self.words])

    def __call__(self, stamp, bgr, depth, ids=None):
        """Observations of this frame, and all detections for display."""
        found = self.detector(bgr) if self.detector else true_masks(ids, self.true_ids)
        found = remove_duplicate_masks([d for d in found if d.mask.sum() >= self.min_area], self.max_iou)
        kept, points = [], []
        for d in found:
            p = lift_mask(depth, d.mask, self.K, **self.lift)
            if p is not None:
                kept.append(d)
                points.append(p)
        vectors = self.describer.describe([crop(bgr, d.mask, self.margin) for d in kept])
        out = []
        for d, p, v in zip(kept, points, vectors):
            if self.detector is None:
                d.label, d.score = self.words[int(np.argmax(self.word_vectors @ v))], 1.0
            elif ids is not None:
                d.truth_id = majority_id(d.mask, ids)
            out.append(Observation(stamp, p, v, d.label, d.score, int(d.mask.sum()), d.truth_id))
        return out, found


COLORS = [(75, 180, 230), (60, 200, 120), (240, 160, 70), (200, 120, 220), (90, 220, 220),
          (110, 130, 250), (60, 190, 250), (170, 210, 90)]


def draw_detections(bgr, detections):
    """Image with coloured masks and labels."""
    out = bgr.copy()
    for i, d in enumerate(detections):
        c = np.array(COLORS[i % len(COLORS)], dtype=np.float32)
        out[d.mask] = (0.55 * out[d.mask] + 0.45 * c).astype(np.uint8)
        edges, _ = cv2.findContours(d.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, edges, -1, tuple(map(int, c)), 1)
    for i, d in enumerate(detections):
        v, u = np.nonzero(d.mask)
        text = f"{d.label} {d.score:.2f}" if d.score < 1 else d.label
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x = int(np.clip(u.mean() - w / 2, 0, out.shape[1] - w - 2))
        y = int(np.clip(v.mean(), h + 4, out.shape[0] - 4))
        cv2.rectangle(out, (x - 2, y - h - 3), (x + w + 2, y + 4), (30, 30, 30), -1)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, tuple(map(int, COLORS[i % len(COLORS)])), 1,
                    cv2.LINE_AA)
    return out
