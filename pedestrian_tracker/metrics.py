"""
metrics.py
----------
Turn raw per-frame detections into research-ready movement metrics:

* build_trajectories  -- long-format table of every pedestrian's position
                         (pixel + world metres) and instantaneous walking speed.
* track_summary       -- one row per pedestrian: duration, distance, mean/median
                         speed, etc.
* detect_avoidance    -- pairwise close-encounter events, classified as an
                         "avoidance" manoeuvre or a "close pass" based on how
                         much each person changes heading near the encounter.

Design choices worth knowing for a methods section
--------------------------------------------------
* A pedestrian is represented by their *foot point* (bottom-centre of the box),
  which is the part that touches the calibrated ground plane.
* Positions are de-jittered with a rolling median before differentiation;
  this is robust to the occasional box flicker that YOLO produces.
* Speeds above ``max_plausible_speed_mps`` are treated as tracking noise
  (ID swaps, missed frames) and set to NaN rather than averaged in.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Trajectories & speed
# --------------------------------------------------------------------------- #
def build_trajectories(
    frame_records: List,
    calibration,
    smooth_window: int = 5,
    max_plausible_speed_mps: float = 3.0,
) -> pd.DataFrame:
    """Build a long-format trajectory table with world coordinates and speed.

    Returns a DataFrame with columns:
        frame, time_s, track_id, img_x, img_y, world_x, world_y, speed_mps
    where (img_x, img_y) is the foot point in pixels and (world_x, world_y)
    is that point mapped to metres on the ground plane.
    """
    rows = []
    for rec in frame_records:
        for det in rec.detections:
            fx, fy = det.foot
            rows.append(
                {
                    "frame": rec.frame_idx,
                    "time_s": rec.time_s,
                    "track_id": det.track_id,
                    "img_x": fx,
                    "img_y": fy,
                    "conf": det.conf,
                }
            )

    cols = ["frame", "time_s", "track_id", "img_x", "img_y",
            "world_x", "world_y", "speed_mps", "conf"]
    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows).sort_values(["track_id", "frame"]).reset_index(drop=True)

    # Map all foot points to world metres in one vectorised call.
    world = calibration.to_world(df[["img_x", "img_y"]].to_numpy())
    df["world_x"] = world[:, 0]
    df["world_y"] = world[:, 1]

    # Per-track smoothing + speed (iterate groups explicitly to avoid the
    # pandas groupby-apply grouping-column warning and keep behaviour obvious).
    parts = [
        _add_speed(g, smooth_window, max_plausible_speed_mps)
        for _, g in df.groupby("track_id", sort=False)
    ]
    df = pd.concat(parts, ignore_index=True)
    return df[cols].reset_index(drop=True)


def _add_speed(g: pd.DataFrame, smooth_window: int, max_speed: float) -> pd.DataFrame:
    g = g.sort_values("frame").copy()

    # Rolling-median de-jitter on the world coordinates.
    w = max(1, int(smooth_window))
    sx = g["world_x"].rolling(w, center=True, min_periods=1).median()
    sy = g["world_y"].rolling(w, center=True, min_periods=1).median()

    dt = g["time_s"].diff()
    dist = np.hypot(sx.diff(), sy.diff())
    speed = dist / dt.replace(0, np.nan)

    # Clip implausible jumps (ID swap / teleport) to NaN.
    speed[speed > max_speed] = np.nan
    g["speed_mps"] = speed.values
    return g


def track_summary(traj: pd.DataFrame) -> pd.DataFrame:
    """One row per pedestrian with aggregate walking statistics."""
    if traj.empty:
        return pd.DataFrame(
            columns=["track_id", "n_frames", "duration_s", "path_length_m",
                     "net_displacement_m", "straightness", "mean_speed_mps",
                     "median_speed_mps", "max_speed_mps"]
        )

    out = []
    for tid, g in traj.groupby("track_id"):
        g = g.sort_values("frame")
        wx, wy = g["world_x"].to_numpy(), g["world_y"].to_numpy()
        seg = np.hypot(np.diff(wx), np.diff(wy))
        path_len = float(np.nansum(seg))
        net = float(np.hypot(wx[-1] - wx[0], wy[-1] - wy[0]))
        duration = float(g["time_s"].iloc[-1] - g["time_s"].iloc[0])
        out.append(
            {
                "track_id": int(tid),
                "n_frames": int(len(g)),
                "duration_s": round(duration, 2),
                "path_length_m": round(path_len, 2),
                "net_displacement_m": round(net, 2),
                # straightness index: 1.0 = perfectly straight, lower = more winding.
                "straightness": round(net / path_len, 3) if path_len > 1e-6 else np.nan,
                "mean_speed_mps": round(float(g["speed_mps"].mean()), 3),
                "median_speed_mps": round(float(g["speed_mps"].median()), 3),
                "max_speed_mps": round(float(g["speed_mps"].max()), 3),
            }
        )
    return pd.DataFrame(out).sort_values("track_id").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Avoidance / interaction events
# --------------------------------------------------------------------------- #
def _heading(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    """Heading angle (radians) of the velocity vector at each sample."""
    return np.arctan2(np.gradient(wy), np.gradient(wx))


def _angdiff(a: float, b: float) -> float:
    """Smallest absolute difference between two angles, in radians [0, pi]."""
    d = (a - b + np.pi) % (2 * np.pi) - np.pi
    return abs(d)


def detect_avoidance(
    traj: pd.DataFrame,
    fps: float,
    proximity_threshold_m: float = 1.2,
    deviation_angle_deg: float = 20.0,
    window_s: float = 1.0,
) -> pd.DataFrame:
    """Detect pairwise close encounters and classify avoidance manoeuvres.

    For every pair of pedestrians that are present at the same time, we follow
    their interpersonal distance. A contiguous spell where that distance drops
    below ``proximity_threshold_m`` is a *close encounter*. Within a time window
    around the closest approach we measure how much each person changes heading;
    if either turns by more than ``deviation_angle_deg`` we label the event an
    ``avoidance`` manoeuvre, otherwise a ``close_pass``.

    Returns a DataFrame with one row per encounter:
        id_a, id_b, t_start_s, t_min_s, t_end_s, min_distance_m,
        dev_a_deg, dev_b_deg, event_type
    """
    cols = ["id_a", "id_b", "t_start_s", "t_min_s", "t_end_s",
            "min_distance_m", "dev_a_deg", "dev_b_deg", "event_type"]
    if traj.empty:
        return pd.DataFrame(columns=cols)

    # Resample each track onto the integer frame grid so two tracks can be
    # compared frame-by-frame.
    tracks = {}
    for tid, g in traj.groupby("track_id"):
        g = g.sort_values("frame")
        tracks[int(tid)] = {
            "frame": g["frame"].to_numpy(),
            "t": g["time_s"].to_numpy(),
            "x": g["world_x"].to_numpy(),
            "y": g["world_y"].to_numpy(),
        }

    win = max(1, int(round(window_s * fps)))
    dev_thresh = np.radians(deviation_angle_deg)
    ids = sorted(tracks)
    events = []

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = tracks[ids[i]], tracks[ids[j]]
            # Overlapping frame range.
            lo = max(a["frame"].min(), b["frame"].min())
            hi = min(a["frame"].max(), b["frame"].max())
            if hi <= lo:
                continue
            grid = np.arange(lo, hi + 1)
            ax = np.interp(grid, a["frame"], a["x"])
            ay = np.interp(grid, a["frame"], a["y"])
            bx = np.interp(grid, b["frame"], b["x"])
            by = np.interp(grid, b["frame"], b["y"])
            dist = np.hypot(ax - bx, ay - by)

            below = dist < proximity_threshold_m
            if not below.any():
                continue

            ha = _heading(ax, ay)
            hb = _heading(bx, by)

            # Split the "below threshold" mask into contiguous encounter spells.
            for s, e in _contiguous_segments(below):
                k = s + int(np.argmin(dist[s : e + 1]))  # index of closest approach
                dev_a = _windowed_heading_change(ha, k, win, len(grid))
                dev_b = _windowed_heading_change(hb, k, win, len(grid))
                etype = ("avoidance"
                         if (dev_a > dev_thresh or dev_b > dev_thresh)
                         else "close_pass")
                events.append(
                    {
                        "id_a": ids[i],
                        "id_b": ids[j],
                        "t_start_s": round(grid[s] / fps, 2),
                        "t_min_s": round(grid[k] / fps, 2),
                        "t_end_s": round(grid[e] / fps, 2),
                        "min_distance_m": round(float(dist[k]), 2),
                        "dev_a_deg": round(float(np.degrees(dev_a)), 1),
                        "dev_b_deg": round(float(np.degrees(dev_b)), 1),
                        "event_type": etype,
                    }
                )

    return (pd.DataFrame(events, columns=cols)
            .sort_values("t_min_s")
            .reset_index(drop=True))


def _contiguous_segments(mask: np.ndarray):
    """Yield (start, end) inclusive index pairs of True runs in a boolean mask."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    for s in splits:
        yield int(s[0]), int(s[-1])


def _windowed_heading_change(heading: np.ndarray, k: int, win: int, n: int) -> float:
    """Heading change between the window *before* and *after* index k."""
    pre_lo, pre_hi = max(0, k - win), k
    post_lo, post_hi = k, min(n, k + win + 1)
    if pre_hi <= pre_lo or post_hi <= post_lo:
        return 0.0
    pre = _circular_mean(heading[pre_lo:pre_hi])
    post = _circular_mean(heading[post_lo:post_hi])
    return _angdiff(post, pre)


def _circular_mean(angles: np.ndarray) -> float:
    return float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
