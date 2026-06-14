"""
detector.py
-----------
Person detection + multi-object tracking on a video.

Uses Ultralytics YOLO for detection (COCO class 0 = "person") and the built-in
ByteTrack tracker to keep a stable identity for each pedestrian across frames.
The tracker is what turns isolated boxes into *trajectories*.

The heavy import (ultralytics / torch) is done lazily inside the class so that
the lighter modules (calibration, metrics) can be imported and unit-tested
without a full deep-learning stack installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import cv2


@dataclass
class Detection:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def foot(self) -> tuple[float, float]:
        """Ground-contact point: middle of the bottom edge of the box."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


@dataclass
class FrameRecord:
    frame_idx: int
    time_s: float
    detections: List[Detection] = field(default_factory=list)


@dataclass
class VideoMeta:
    fps: float
    width: int
    height: int
    n_frames: int


def read_video_meta(video_path: str) -> VideoMeta:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0:
        fps = 25.0  # sensible fallback when the container lacks fps metadata
    return VideoMeta(fps=fps, width=width, height=height, n_frames=n_frames)


def get_first_frame(video_path: str):
    """Return the first frame as a BGR numpy array (for calibration preview)."""
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"Could not read first frame from: {video_path}")
    return frame


class PedestrianDetector:
    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf: float = 0.30,
        iou: float = 0.50,
        device: str = "cpu",
        tracker: str = "bytetrack.yaml",
        classes: Optional[List[int]] = None,
    ):
        from ultralytics import YOLO  # lazy import (pulls in torch)

        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.tracker = tracker
        self.classes = classes if classes is not None else [0]  # person

    def track_video(
        self,
        video_path: str,
        frame_stride: int = 1,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> tuple[List[FrameRecord], VideoMeta]:
        """Run detection + tracking and return per-frame records.

        Parameters
        ----------
        frame_stride : int
            Analyse every Nth frame. ``time_s`` is still computed from the true
            frame index so speeds remain correct regardless of the stride.
        progress_cb : callable(current_frame_idx, total_frames)
            Optional callback for UI progress bars.
        """
        meta = read_video_meta(video_path)
        records: List[FrameRecord] = []

        # stream=True yields one Results object per frame without holding the
        # whole video in memory -- important on a laptop.
        results = self.model.track(
            source=video_path,
            stream=True,
            persist=True,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            tracker=self.tracker,
            device=self.device,
            verbose=False,
        )

        for frame_idx, res in enumerate(results):
            if frame_stride > 1 and (frame_idx % frame_stride != 0):
                if progress_cb:
                    progress_cb(frame_idx, meta.n_frames)
                continue

            rec = FrameRecord(frame_idx=frame_idx, time_s=frame_idx / meta.fps)
            boxes = res.boxes
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), tid, c in zip(xyxy, ids, confs):
                    rec.detections.append(
                        Detection(int(tid), float(x1), float(y1),
                                  float(x2), float(y2), float(c))
                    )
            records.append(rec)

            if progress_cb:
                progress_cb(frame_idx, meta.n_frames)

        return records, meta
