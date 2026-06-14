"""
visualize.py
------------
Render the analysis into things a human (and a reviewer) can look at:

* annotate_video       -- re-draw the source video with boxes, IDs, live speed
                          labels and a fading trajectory trail per pedestrian.
* make_heatmap         -- spatial density of foot positions, blended over a
                          representative frame, showing where people walk/dwell.
* speed_distribution   -- histogram of instantaneous walking speeds.

All functions write a file and return its path.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

# Distinct, repeatable colours per track id.
_PALETTE = [
    (66, 133, 244), (219, 68, 55), (244, 180, 0), (15, 157, 88),
    (171, 71, 188), (0, 172, 193), (255, 112, 67), (158, 157, 36),
    (92, 107, 192), (38, 166, 154),
]


def _colour(track_id: int):
    return _PALETTE[track_id % len(_PALETTE)]


def annotate_video(
    video_path: str,
    frame_records: List,
    traj: pd.DataFrame,
    out_path: str,
    fps: float,
    trail_seconds: float = 2.0,
) -> str:
    """Write an annotated MP4 with boxes, IDs, speeds and trajectory trails."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    # Index detections and speeds by frame for quick lookup.
    rec_by_frame = {r.frame_idx: r for r in frame_records}
    speed_lookup = {
        (int(row.frame), int(row.track_id)): row.speed_mps
        for row in traj.itertuples(index=False)
    }
    trail_len = max(1, int(round(trail_seconds * fps)))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rec = rec_by_frame.get(frame_idx)
        if rec is not None:
            for det in rec.detections:
                col = _colour(det.track_id)
                p1 = (int(det.x1), int(det.y1))
                p2 = (int(det.x2), int(det.y2))
                cv2.rectangle(frame, p1, p2, col, 2)

                spd = speed_lookup.get((frame_idx, det.track_id))
                label = f"ID {det.track_id}"
                if spd is not None and not np.isnan(spd):
                    label += f"  {spd:.1f} m/s"
                cv2.putText(frame, label, (p1[0], max(0, p1[1] - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

            # Trajectory trails (pixel foot points over the last trail_len frames).
            recent = traj[(traj["frame"] <= frame_idx)
                          & (traj["frame"] > frame_idx - trail_len)]
            for tid, g in recent.groupby("track_id"):
                pts = g.sort_values("frame")[["img_x", "img_y"]].to_numpy(np.int32)
                if len(pts) >= 2:
                    cv2.polylines(frame, [pts], False, _colour(int(tid)), 2, cv2.LINE_AA)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    return out_path


def make_heatmap(
    traj: pd.DataFrame,
    background,
    out_path: str,
    bins: int = 120,
    blur_sigma: float = 12.0,
    alpha: float = 0.6,
) -> str:
    """Blend a foot-position density heatmap over a background frame (BGR array)."""
    bg = background.copy()
    h, w = bg.shape[:2]

    if traj.empty:
        cv2.imwrite(out_path, bg)
        return out_path

    xs = traj["img_x"].to_numpy()
    ys = traj["img_y"].to_numpy()
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    xs, ys = xs[valid], ys[valid]

    heat, _, _ = np.histogram2d(
        ys, xs, bins=[bins, bins], range=[[0, h], [0, w]]
    )
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    if heat.max() > 0:
        heat = heat / heat.max()
    heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_u8 = (heat * 255).astype(np.uint8)
    colour = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    mask = (heat_u8 > 8)[..., None]
    blended = np.where(mask, cv2.addWeighted(bg, 1 - alpha, colour, alpha, 0), bg)
    cv2.imwrite(out_path, blended)
    return out_path


def speed_distribution(traj: pd.DataFrame, out_path: str) -> Optional[str]:
    """Histogram of instantaneous walking speeds (matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    speeds = traj["speed_mps"].dropna()
    if speeds.empty:
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(speeds, bins=30, color="#4285F4", edgecolor="white")
    ax.axvline(speeds.median(), color="#DB4437", linestyle="--",
               label=f"median = {speeds.median():.2f} m/s")
    ax.set_xlabel("Walking speed (m/s)")
    ax.set_ylabel("Frame count")
    ax.set_title("Distribution of instantaneous walking speed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
