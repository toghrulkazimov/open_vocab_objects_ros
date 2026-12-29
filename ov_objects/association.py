"""The three matching modes. They share all geometry and differ only in extra evidence.

geometry    3D overlap and position only
label       plus the class label, voted over an object's views
appearance  plus the SigLIP 2 image descriptor
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

MODES = ("geometry", "label", "appearance")


def assign(score, threshold):
    """One-to-one pairs (row, column) with the highest total score, none below threshold."""
    score = np.asarray(score, dtype=float)
    if score.size == 0:
        return []
    allowed = score >= threshold
    rows, cols = linear_sum_assignment(np.where(allowed, -score, 1e6))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if allowed[r, c]]


def label_agreement(a, b):
    """Overlap of two label vote distributions, from 0 to 1."""
    return float(sum(min(share, b.get(name, 0.0)) for name, share in a.items()))


@dataclass
class Matcher:
    """Likeness of two things that have `label_votes` and `descriptor`.

    The `same_place` thresholds are lenient, because overlap already is strong evidence.
    The `moved` thresholds are strict, because likeness is then the only evidence.
    """
    mode: str
    same_place_label: float = 0.2
    same_place_similarity: float = 0.6
    moved_label: float = 0.5
    moved_similarity: float = 0.8
    # Geometry can only pair objects that hardly moved.
    moved_distance: float = 0.5
    # Small shared preference for the shorter move, which decides between twins.
    distance_weight: float = 0.05
    distance_scale: float = 5.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

    def likeness(self, a, b):
        if self.mode == "label":
            return label_agreement(a.label_votes, b.label_votes)
        if self.mode == "appearance":
            return float(np.dot(a.descriptor, b.descriptor))
        return 1.0

    def compatible(self, a, b):
        """May these two be the same object, given that they are in the same place?"""
        limit = {"geometry": 0.0, "label": self.same_place_label,
                 "appearance": self.same_place_similarity}[self.mode]
        return self.likeness(a, b) >= limit

    def moved_score(self, a, b, distance):
        """Score for being the same object in two different places, 0 if not acceptable."""
        if self.mode == "geometry":
            return max(0.0, 1.0 - distance / self.moved_distance)
        likeness = self.likeness(a, b)
        if likeness < (self.moved_label if self.mode == "label" else self.moved_similarity):
            return 0.0
        return max(1e-6, likeness - self.distance_weight * min(distance / self.distance_scale, 1.0))
