"""
pipeline.py
-----------
Glue that runs the whole analysis end-to-end and writes every output file.
Used by both the Streamlit app and the optional command-line entry point below.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import pandas as pd

from . import metrics, visualize
from .detector import PedestrianDetector, get_first_frame


@dataclass
class PipelineResult:
    trajectories: pd.DataFrame
    summary: pd.DataFrame
    avoidance: pd.DataFrame
    outputs: Dict[str, str] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def run_pipeline(
    video_path: str,
    calibration,
    output_dir: str,
    weights: str = "yolov8n.pt",
    conf: float = 0.30,
    iou: float = 0.50,
    device: str = "cpu",
    tracker: str = "bytetrack.yaml",
    frame_stride: int = 1,
    smooth_window: int = 5,
    max_plausible_speed_mps: float = 3.0,
    proximity_threshold_m: float = 1.2,
    deviation_angle_deg: float = 20.0,
    window_s: float = 1.0,
    make_video: bool = True,
    make_heatmap: bool = True,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> PipelineResult:
    os.makedirs(output_dir, exist_ok=True)

    # 1. Detect + track ----------------------------------------------------- #
    detector = PedestrianDetector(
        weights=weights, conf=conf, iou=iou, device=device,
        tracker=tracker, classes=[0],
    )
    frame_records, vmeta = detector.track_video(
        video_path, frame_stride=frame_stride, progress_cb=progress_cb
    )

    # 2. Metrics ------------------------------------------------------------ #
    traj = metrics.build_trajectories(
        frame_records, calibration,
        smooth_window=smooth_window,
        max_plausible_speed_mps=max_plausible_speed_mps,
    )
    summary = metrics.track_summary(traj)
    avoidance = metrics.detect_avoidance(
        traj, fps=vmeta.fps,
        proximity_threshold_m=proximity_threshold_m,
        deviation_angle_deg=deviation_angle_deg,
        window_s=window_s,
    )

    # 3. Outputs ------------------------------------------------------------ #
    outputs: Dict[str, str] = {}

    traj_csv = os.path.join(output_dir, "trajectories.csv")
    traj.to_csv(traj_csv, index=False)
    outputs["trajectories_csv"] = traj_csv

    summary_csv = os.path.join(output_dir, "track_summary.csv")
    summary.to_csv(summary_csv, index=False)
    outputs["summary_csv"] = summary_csv

    avoid_csv = os.path.join(output_dir, "avoidance_events.csv")
    avoidance.to_csv(avoid_csv, index=False)
    outputs["avoidance_csv"] = avoid_csv

    hist = visualize.speed_distribution(
        traj, os.path.join(output_dir, "speed_distribution.png")
    )
    if hist:
        outputs["speed_hist"] = hist

    if make_heatmap:
        bg = get_first_frame(video_path)
        heat = visualize.make_heatmap(
            traj, bg, os.path.join(output_dir, "heatmap.png")
        )
        outputs["heatmap"] = heat

    if make_video:
        annotated = visualize.annotate_video(
            video_path, frame_records, traj,
            os.path.join(output_dir, "annotated.mp4"), fps=vmeta.fps,
        )
        outputs["annotated_video"] = annotated

    meta = {
        "fps": vmeta.fps,
        "width": vmeta.width,
        "height": vmeta.height,
        "n_frames": vmeta.n_frames,
        "n_tracks": int(traj["track_id"].nunique()) if not traj.empty else 0,
        "calibration": calibration.to_dict(),
        "calibration_reprojection_error_m": round(calibration.reprojection_error(), 3),
        "params": {
            "weights": weights, "conf": conf, "iou": iou,
            "frame_stride": frame_stride, "smooth_window": smooth_window,
            "max_plausible_speed_mps": max_plausible_speed_mps,
            "proximity_threshold_m": proximity_threshold_m,
            "deviation_angle_deg": deviation_angle_deg, "window_s": window_s,
        },
    }
    with open(os.path.join(output_dir, "run_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    outputs["metadata"] = os.path.join(output_dir, "run_metadata.json")

    return PipelineResult(trajectories=traj, summary=summary,
                          avoidance=avoidance, outputs=outputs, meta=meta)


# --------------------------------------------------------------------------- #
# Optional command-line use:
#   python -m pedestrian_tracker.pipeline video.mp4 calib.json out/
# where calib.json = {"image_points": [[..],..], "world_points": [[..],..]}
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse

    from .calibration import GroundCalibration

    ap = argparse.ArgumentParser(description="Pedestrian movement analysis.")
    ap.add_argument("video")
    ap.add_argument("calibration_json")
    ap.add_argument("output_dir")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    with open(args.calibration_json) as f:
        c = json.load(f)
    calib = GroundCalibration(c["image_points"], c["world_points"])

    res = run_pipeline(
        args.video, calib, args.output_dir,
        weights=args.weights, frame_stride=args.stride,
        progress_cb=lambda i, n: print(f"\rframe {i}/{n}", end=""),
    )
    print("\nDone. Outputs:")
    for k, v in res.outputs.items():
        print(f"  {k}: {v}")
