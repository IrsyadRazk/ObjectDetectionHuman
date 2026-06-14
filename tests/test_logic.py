"""
Synthetic unit tests for the calibration and metrics maths.
These do NOT require YOLO/torch — they validate the parts that turn tracks
into speeds, trajectories and avoidance events with known ground truth.

Run:  python -m pytest tests/  (or)  python tests/test_logic.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pedestrian_tracker.calibration import GroundCalibration, ScaleCalibration
from pedestrian_tracker import metrics


class _Det:
    def __init__(self, tid, cx, feet_y, w=20, h=60):
        self.track_id = tid
        self.x1, self.x2 = cx - w / 2, cx + w / 2
        self.y2 = feet_y
        self.y1 = feet_y - h
        self.conf = 0.9

    @property
    def foot(self):
        return ((self.x1 + self.x2) / 2.0, self.y2)


class _Frame:
    def __init__(self, idx, t, dets):
        self.frame_idx = idx
        self.time_s = t
        self.detections = dets


def test_homography_identity_scale():
    # A pure scale: 1 px == 0.1 m, square 100px -> 10m.
    img = [[0, 0], [100, 0], [100, 100], [0, 100]]
    world = [[0, 0], [10, 0], [10, 10], [0, 10]]
    c = GroundCalibration(img, world)
    out = c.to_world([[50, 50]])
    assert np.allclose(out[0], [5, 5], atol=1e-6), out
    assert c.reprojection_error() < 1e-6
    print("PASS  homography scale mapping")


def test_known_walking_speed():
    # Person walks straight in world X at a constant 1.4 m/s, fps=10.
    # With the scale calib above (0.1 m/px) that's 14 px/frame.
    img = [[0, 0], [100, 0], [100, 100], [0, 100]]
    world = [[0, 0], [10, 0], [10, 10], [0, 10]]
    c = GroundCalibration(img, world)
    fps = 10.0
    frames = []
    for i in range(20):
        # 1.4 px/frame * 0.1 m/px = 0.14 m/frame * 10 fps = 1.4 m/s
        feet_x = 10 + i * 1.4
        frames.append(_Frame(i, i / fps, [_Det(1, feet_x, 80.0)]))
    traj = metrics.build_trajectories(frames, c, smooth_window=3,
                                      max_plausible_speed_mps=3.0)
    med = traj["speed_mps"].dropna().median()
    assert abs(med - 1.4) < 0.05, f"expected ~1.4 m/s, got {med:.3f}"
    print(f"PASS  walking speed recovered: {med:.3f} m/s (truth 1.40)")


def test_avoidance_vs_close_pass():
    # Two pedestrians approach; A makes a sharp lateral turn near closest
    # approach (avoidance), B walks straight. They come within ~0.5 m.
    img = [[0, 0], [100, 0], [100, 100], [0, 100]]
    world = [[0, 0], [10, 0], [10, 10], [0, 10]]
    c = GroundCalibration(img, world)
    fps = 10.0
    frames = []
    for i in range(40):
        # B: straight along world Y at x=50px (world 5,*)
        b_feet = (50.0, 10.0 + i * 8.0)
        # A: heads toward B then swerves laterally after frame 20
        if i < 20:
            a_feet = (50.0 + (20 - i) * 1.0, 10.0 + i * 8.0)
        else:
            a_feet = (50.0 + (i - 20) * 6.0, 10.0 + i * 8.0)  # sharp lateral move
        dets = [_Det(1, a_feet[0], a_feet[1]), _Det(2, b_feet[0], b_feet[1])]
        frames.append(_Frame(i, i / fps, dets))
    traj = metrics.build_trajectories(frames, c, smooth_window=3,
                                      max_plausible_speed_mps=5.0)
    events = metrics.detect_avoidance(traj, fps=fps, proximity_threshold_m=1.5,
                                      deviation_angle_deg=20, window_s=0.8)
    assert not events.empty, "expected at least one close encounter"
    assert (events["event_type"] == "avoidance").any(), events
    print(f"PASS  avoidance detected: {len(events)} event(s), "
          f"types={list(events['event_type'])}")


def test_scale_calibration_helper():
    c = ScaleCalibration.from_reference(pixel_distance=200, real_distance_m=10)
    assert abs(c.mpp - 0.05) < 1e-9
    out = c.to_world([[100, 0]])
    assert np.allclose(out[0], [5, 0])
    print("PASS  scale calibration helper")


def main():
    test_homography_identity_scale()
    test_known_walking_speed()
    test_avoidance_vs_close_pass()
    test_scale_calibration_helper()
    print("\nAll logic tests passed.")


if __name__ == "__main__":
    main()
