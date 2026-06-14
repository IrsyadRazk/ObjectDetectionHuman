"""
calibration.py
--------------
Convert pixel coordinates in the video frame into real-world ground-plane
coordinates (metres). Without this step, "speed" can only be expressed in
pixels/second, which is meaningless for research because it changes with
camera angle, zoom and distance.

Two strategies are provided:

* GroundCalibration  -- full perspective correction via a homography estimated
  from 4 (or more) known ground points. This is the rigorous choice for
  oblique / CCTV-style views and is what the Streamlit app uses by default.

* ScaleCalibration   -- a single metres-per-pixel factor. Only valid for
  near-top-down footage with negligible perspective. Kept as a simple fallback.

The homography maps the *ground plane* only. We therefore always track a
pedestrian by the mid-point of the bottom edge of their bounding box (the
"foot point"), which is where the person contacts the ground.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is a hard runtime dependency
    cv2 = None


class GroundCalibration:
    """Pixel -> metre mapping using a planar homography.

    Parameters
    ----------
    image_points : array-like, shape (>=4, 2)
        Pixel coordinates (x, y) of reference points visible on the ground.
    world_points : array-like, shape (>=4, 2)
        The corresponding real-world ground coordinates in metres (X, Y).
        Choose any convenient origin/orientation; only relative distances
        matter for speed.

    Notes
    -----
    Order the two lists so that ``image_points[i]`` corresponds to
    ``world_points[i]``. Avoid placing all points on a single line.
    """

    def __init__(self, image_points, world_points):
        if cv2 is None:
            raise ImportError("OpenCV (cv2) is required for GroundCalibration.")

        src = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        dst = np.asarray(world_points, dtype=np.float64).reshape(-1, 2)

        if src.shape[0] < 4 or dst.shape[0] < 4:
            raise ValueError("At least 4 point correspondences are required.")
        if src.shape[0] != dst.shape[0]:
            raise ValueError("image_points and world_points must have equal length.")

        # RANSAC is robust to a mildly mis-clicked point when >4 are given.
        method = cv2.RANSAC if src.shape[0] > 4 else 0
        H, _ = cv2.findHomography(src, dst, method)
        if H is None:
            raise ValueError(
                "Homography could not be estimated. Check that the points are "
                "not collinear and that correspondences are correct."
            )

        self.H = H
        self.image_points = src
        self.world_points = dst

    def to_world(self, points) -> np.ndarray:
        """Map an array of pixel points (N, 2) to world metres (N, 2)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        world = cv2.perspectiveTransform(pts, self.H)
        return world.reshape(-1, 2)

    def reprojection_error(self) -> float:
        """Mean reprojection error (metres) of the calibration points.

        A useful sanity check to surface in the UI: a large value means the
        clicked points or their real-world distances are inconsistent.
        """
        mapped = self.to_world(self.image_points)
        return float(np.mean(np.linalg.norm(mapped - self.world_points, axis=1)))

    def to_dict(self) -> dict:
        return {
            "type": "homography",
            "image_points": self.image_points.tolist(),
            "world_points": self.world_points.tolist(),
            "H": self.H.tolist(),
        }


class ScaleCalibration:
    """Simple isotropic metres-per-pixel mapping (no perspective correction)."""

    def __init__(self, metres_per_pixel: float):
        if metres_per_pixel <= 0:
            raise ValueError("metres_per_pixel must be positive.")
        self.mpp = float(metres_per_pixel)

    @classmethod
    def from_reference(cls, pixel_distance: float, real_distance_m: float):
        """Build from a known reference: ``real_distance_m`` over ``pixel_distance`` px."""
        if pixel_distance <= 0:
            raise ValueError("pixel_distance must be positive.")
        return cls(real_distance_m / pixel_distance)

    def to_world(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return pts * self.mpp

    def reprojection_error(self) -> float:
        return 0.0

    def to_dict(self) -> dict:
        return {"type": "scale", "metres_per_pixel": self.mpp}
