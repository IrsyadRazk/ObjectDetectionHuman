# Pedestrian Movement Analysis

A research tool for studying human walking behaviour in urban space from ordinary
video. It detects pedestrians, tracks each person across frames, converts pixel
positions into real-world metres, and produces walking speeds, trajectories, a
movement heatmap, and a log of avoidance behaviour between pedestrians.

Built on **YOLO** (Ultralytics) for person detection and **ByteTrack** for
multi-object tracking. Designed to run on a CPU-only laptop.

---

## Why this design (a note for the methods section)

The YOLO "MCP server" you linked lets a chat assistant run object detection
interactively on single images or a live camera. That is convenient for
demonstrations, but it is not built for *research*: you cannot feed it your own
video corpus reproducibly, it has no notion of real-world scale (so "speed" would
be in meaningless pixel units), and it produces no exportable quantitative data.

This project instead gives you a small, transparent, reproducible pipeline you can
cite and defend:

* **Detection + tracking** — YOLO finds people; ByteTrack assigns each a stable ID
  so isolated boxes become continuous *trajectories*.
* **Calibration** — a 4-point ground homography maps image pixels to metres, so
  walking speed is reported in m/s and is independent of camera angle or zoom.
* **Metrics** — per-person speed, path length, straightness, plus pairwise
  *avoidance* events.
* **Outputs** — annotated video, heatmap, and CSV files ready for stats software.

---

## Features

1. **Detect human movement from video** — YOLO person detection on every frame.
2. **Upload most video formats** — MP4, MOV, AVI, MKV, WEBM, M4V, MPG/MPEG, WMV, FLV.
3. **Walking speed** — instantaneous speed (m/s) per pedestrian, after pixel→metre
   calibration and de-jittering.
4. **Movement patterns** — full trajectories, a spatial heatmap of where people
   walk/dwell, a path-straightness index, and detected **avoidance** manoeuvres
   versus ordinary close passes.

---

## Installation

Requires Python 3.9–3.11.

```bash
cd ObjectDetectionHuman
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

The YOLO model weights (`yolov8n.pt`, ~6 MB) download automatically the first time
you run an analysis.

---

## Usage — the app

```bash
streamlit run app.py
```

Your browser opens with a four-step workflow:

1. **Upload** a video.
2. **Calibrate the ground plane.** Click 4 points on the first frame whose
   real-world positions you know — e.g. the corners of a paving slab, crosswalk
   stripes, or marks you measured on site — then type their X, Y in metres. Pick
   any origin; only relative distances matter. The app reports a *reprojection
   error*: under ~0.25 m means a good calibration.
3. **Set parameters** in the sidebar (model size, confidence, frame stride,
   smoothing, and the avoidance thresholds).
4. **Run**, then view and download results.

### Tips for good speed estimates

* Mount the camera as steady as possible; a shaking camera adds apparent motion.
* The more spread-out your 4 calibration points are across the walking area, the
  better the perspective correction.
* If processing is slow on a laptop, raise **Frame stride** to 2 or 3. Speeds stay
  correct because timing uses the true frame index.

---

## Usage — command line (batch)

For processing many clips reproducibly:

```bash
python -m pedestrian_tracker.pipeline VIDEO.mp4 calib.json OUTPUT_DIR/ --stride 1
```

where `calib.json` holds your calibration, for example:

```json
{
  "image_points": [[420, 880], [1180, 870], [1240, 1040], [360, 1050]],
  "world_points": [[0, 0], [3.0, 0], [3.0, 5.0], [0, 5.0]]
}
```

---

## Outputs

| File | What it contains |
|------|------------------|
| `annotated.mp4` | Video with boxes, track IDs, live speed labels and trajectory trails. |
| `trajectories.csv` | One row per pedestrian per frame: `frame, time_s, track_id, img_x, img_y, world_x, world_y, speed_mps, conf`. The core research dataset. |
| `track_summary.csv` | One row per pedestrian: duration, path length, net displacement, **straightness** (1.0 = perfectly straight), mean/median/max speed. |
| `avoidance_events.csv` | Pairwise close encounters with closest-approach distance, each person's heading change, and `event_type` = `avoidance` or `close_pass`. |
| `heatmap.png` | Density of foot positions over a frame — where people walk and linger. |
| `speed_distribution.png` | Histogram of instantaneous walking speeds. |
| `run_metadata.json` | All parameters, the calibration, and its reprojection error — for reproducibility. |

---

## How the metrics are defined

* **Foot point.** Each pedestrian is represented by the middle of the bottom edge
  of their bounding box — the part touching the calibrated ground plane.
* **Speed.** World positions are smoothed with a rolling median, then differenced
  over time. Speeds above a plausibility ceiling (default 3.0 m/s) are treated as
  tracking noise (ID swaps, missed frames) and excluded rather than averaged in.
* **Straightness.** Net displacement ÷ path length. Lower values mean more winding
  paths.
* **Avoidance.** For every pair of pedestrians present at the same time, the
  interpersonal distance is tracked. A spell below the proximity threshold
  (default 1.2 m) is a *close encounter*; if either person's heading changes by
  more than the deviation threshold (default 20°) near closest approach it is an
  **avoidance** manoeuvre, otherwise a **close pass**. All thresholds are adjustable.

---

## Validating the maths

The trajectory, speed, and avoidance calculations have unit tests with known
ground truth (they do not require the deep-learning stack):

```bash
python tests/test_logic.py
```

---

## Limitations & honest caveats

* Detection quality drops in crowds, heavy occlusion, low light, or with very
  small/distant people. The annotated video is the quickest way to spot failures.
* ByteTrack can occasionally swap or lose IDs; the speed plausibility filter
  reduces, but does not eliminate, the effect on statistics.
* The homography assumes people walk on one flat ground plane. Stairs, ramps, or
  strongly multi-level scenes need separate calibration per surface.
* Avoidance detection is a geometric proxy for social behaviour, not a validated
  psychological measure. Treat thresholds as tunable parameters and report them.

---

## Project layout

```
ObjectDetectionHuman/
├── app.py                       # Streamlit web app (upload → calibrate → run → results)
├── config.yaml                  # default parameters
├── requirements.txt
├── pedestrian_tracker/
│   ├── detector.py              # YOLO + ByteTrack tracking
│   ├── calibration.py           # pixel → metre homography
│   ├── metrics.py               # speed, trajectories, avoidance
│   ├── visualize.py             # annotated video, heatmap, plots
│   └── pipeline.py              # end-to-end orchestration + CLI
└── tests/
    └── test_logic.py            # ground-truth unit tests
```
