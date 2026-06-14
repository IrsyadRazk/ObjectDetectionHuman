"""
pedestrian_tracker
==================

A small, research-oriented toolkit for analysing human walking behaviour in
urban space from ordinary video footage.

Pipeline:
    video  ->  YOLO person detection + ByteTrack tracking   (detector.py)
           ->  pixel-to-metre ground calibration            (calibration.py)
           ->  trajectory / walking-speed / avoidance metrics (metrics.py)
           ->  annotated video, heatmap, CSV, event log      (visualize.py)

The orchestration lives in pipeline.py and the interactive front-end in
../app.py (Streamlit).
"""

from .calibration import GroundCalibration, ScaleCalibration
from .detector import PedestrianDetector
from . import metrics, visualize, pipeline

__all__ = [
    "GroundCalibration",
    "ScaleCalibration",
    "PedestrianDetector",
    "metrics",
    "visualize",
    "pipeline",
]

__version__ = "0.1.0"
