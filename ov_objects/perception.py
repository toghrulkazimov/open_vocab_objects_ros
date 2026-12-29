"""From images to observations. The models are imported only when they are used."""
import cv2
import numpy as np

from .geometry import backproject, largest_cluster, voxel_downsample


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
