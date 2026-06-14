"""
Pedestrian Movement Analysis -- Streamlit front-end
===================================================

A browser app for studying human walking behaviour in urban space from video.

Run it with:
    streamlit run app.py

Workflow in the UI:
    1. Upload a video (most common formats accepted).
    2. Calibrate the ground plane by clicking 4 points whose real-world
       positions (in metres) you know, then typing those positions.
    3. Set parameters and run.
    4. Inspect / download the annotated video, heatmap, trajectory+speed CSV
       and the avoidance-event log.
"""

from __future__ import annotations

import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pedestrian_tracker.calibration import GroundCalibration
from pedestrian_tracker.detector import get_first_frame, read_video_meta
from pedestrian_tracker.pipeline import run_pipeline

# Optional click-to-pick component; fall back to manual entry if absent.
try:
    from streamlit_image_coordinates import streamlit_image_coordinates as st_img_coords
    HAS_CLICK = True
except Exception:
    HAS_CLICK = False


st.set_page_config(page_title="Pedestrian Movement Analysis", layout="wide")
st.title("🚶 Pedestrian Movement Analysis")
st.caption(
    "Detect pedestrians, measure walking speed, map trajectories and flag "
    "avoidance behaviour from ordinary video. YOLO + ByteTrack."
)


def _save_upload(uploaded) -> str:
    suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.read())
    tmp.flush()
    tmp.close()
    return tmp.name


# --------------------------------------------------------------------------- #
# Sidebar: model & analysis parameters
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Parameters")
    weights = st.selectbox(
        "YOLO model",
        ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolo11n.pt", "yolo11s.pt"],
        index=0,
        help="Nano (n) is fastest on a CPU laptop; small/medium are more accurate but slower.",
    )
    device = st.selectbox("Device", ["cpu", "0"], index=0,
                          help="'cpu' for laptops; '0' uses the first CUDA GPU if available.")
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.30, 0.05)
    frame_stride = st.slider("Frame stride (skip frames to go faster)", 1, 5, 1)
    smooth_window = st.slider("Trajectory smoothing window (frames)", 1, 15, 5)
    max_speed = st.slider("Max plausible speed (m/s)", 1.5, 6.0, 3.0, 0.1,
                          help="Faster jumps are treated as tracking noise.")

    st.subheader("Avoidance detection")
    proximity = st.slider("Close-encounter distance (m)", 0.5, 3.0, 1.2, 0.1)
    dev_angle = st.slider("Avoidance heading change (°)", 5, 60, 20)
    window_s = st.slider("Manoeuvre window (s)", 0.3, 3.0, 1.0, 0.1)

    st.subheader("Outputs")
    make_video = st.checkbox("Annotated video", True)
    make_heat = st.checkbox("Movement heatmap", True)


# --------------------------------------------------------------------------- #
# Step 1 -- upload
# --------------------------------------------------------------------------- #
st.header("1. Upload video")
uploaded = st.file_uploader(
    "Drag in a video file",
    type=["mp4", "mov", "avi", "mkv", "webm", "m4v", "mpg", "mpeg", "wmv", "flv"],
    help="OpenCV reads most common containers. Very unusual formats may need "
         "converting to MP4 first (e.g. with ffmpeg).",
)

if uploaded is None:
    st.info("Upload a video to begin.")
    st.stop()

if ("video_path" not in st.session_state) or (st.session_state.get("video_name") != uploaded.name):
    st.session_state.video_path = _save_upload(uploaded)
    st.session_state.video_name = uploaded.name
    st.session_state.pop("clicks", None)

video_path = st.session_state.video_path
meta = read_video_meta(video_path)
first_frame = get_first_frame(video_path)  # BGR
frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
H, W = first_frame.shape[:2]

st.success(f"Loaded **{uploaded.name}** — {W}×{H}px, {meta.fps:.1f} fps, "
           f"{meta.n_frames} frames (~{meta.n_frames / meta.fps:.0f} s).")


# --------------------------------------------------------------------------- #
# Step 2 -- ground-plane calibration (4-point homography)
# --------------------------------------------------------------------------- #
st.header("2. Calibrate the ground plane")
st.markdown(
    "Pick **4 points on the ground** whose real-world positions you know "
    "(e.g. the corners of a paving slab, crosswalk stripes, or measured marks). "
    "Click them in order on the frame, then enter their real-world X, Y in metres. "
    "Choose any origin — only the relative distances matter for speed."
)

if "clicks" not in st.session_state:
    st.session_state.clicks = []

col_img, col_pts = st.columns([3, 2])

with col_img:
    if HAS_CLICK:
        # Scale large frames down for display, keep mapping back to full-res px.
        disp_w = min(900, W)
        scale = disp_w / W
        disp = cv2.resize(frame_rgb, (disp_w, int(H * scale)))
        # draw existing clicks
        for i, (px, py) in enumerate(st.session_state.clicks):
            cv2.circle(disp, (int(px * scale), int(py * scale)), 6, (255, 0, 0), -1)
            cv2.putText(disp, str(i + 1), (int(px * scale) + 8, int(py * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        value = st_img_coords(disp, key="picker")
        if value is not None and len(st.session_state.clicks) < 4:
            fx, fy = value["x"] / scale, value["y"] / scale
            # avoid duplicate registration of the same click
            if not st.session_state.clicks or \
               (abs(st.session_state.clicks[-1][0] - fx) > 1 or
                    abs(st.session_state.clicks[-1][1] - fy) > 1):
                st.session_state.clicks.append((fx, fy))
                st.rerun()
        c1, c2 = st.columns(2)
        if c1.button("Undo last point"):
            if st.session_state.clicks:
                st.session_state.clicks.pop()
                st.rerun()
        if c2.button("Clear points"):
            st.session_state.clicks = []
            st.rerun()
    else:
        st.image(frame_rgb, caption="First frame", use_column_width=True)
        st.warning(
            "Click-to-pick component not installed — enter the 4 pixel "
            "coordinates manually on the right. (Optional: `pip install "
            "streamlit-image-coordinates` for clicking.)"
        )

with col_pts:
    st.markdown("**Calibration points**")
    if HAS_CLICK:
        default_img = [[round(x, 1), round(y, 1)] for x, y in st.session_state.clicks]
        while len(default_img) < 4:
            default_img.append([0.0, 0.0])
    else:
        default_img = [[0.0, 0.0], [float(W), 0.0], [float(W), float(H)], [0.0, float(H)]]

    img_df = pd.DataFrame(default_img, columns=["img_x (px)", "img_y (px)"])
    img_df = st.data_editor(img_df, key="img_pts", hide_index=True, use_container_width=True)

    world_df = st.data_editor(
        pd.DataFrame(
            [[0.0, 0.0], [3.0, 0.0], [3.0, 5.0], [0.0, 5.0]],
            columns=["world_X (m)", "world_Y (m)"],
        ),
        key="world_pts", hide_index=True, use_container_width=True,
        help="Real-world ground coordinates in metres, same order as the pixels.",
    )

calib = None
try:
    img_pts = img_df.to_numpy(dtype=float)
    world_pts = world_df.to_numpy(dtype=float)
    if not np.allclose(img_pts, 0):
        calib = GroundCalibration(img_pts, world_pts)
        err = calib.reprojection_error()
        msg = f"Calibration OK — reprojection error {err:.3f} m."
        (st.success if err < 0.25 else st.warning)(msg)
except Exception as e:  # noqa: BLE001
    st.error(f"Calibration not ready: {e}")


# --------------------------------------------------------------------------- #
# Step 3 -- run
# --------------------------------------------------------------------------- #
st.header("3. Run analysis")
if calib is None:
    st.info("Finish calibration above to enable the run button.")
run = st.button("▶ Run analysis", type="primary", disabled=(calib is None))

if run and calib is not None:
    out_dir = tempfile.mkdtemp(prefix="ped_out_")
    bar = st.progress(0.0, text="Detecting and tracking pedestrians…")

    def _cb(i, n):
        if n:
            bar.progress(min(1.0, (i + 1) / n),
                         text=f"Detecting & tracking… frame {i + 1}/{n}")

    with st.spinner("Running YOLO + ByteTrack (first run downloads model weights)…"):
        result = run_pipeline(
            video_path, calib, out_dir,
            weights=weights, conf=conf, device=device,
            frame_stride=frame_stride, smooth_window=smooth_window,
            max_plausible_speed_mps=max_speed,
            proximity_threshold_m=proximity, deviation_angle_deg=dev_angle,
            window_s=window_s, make_video=make_video, make_heatmap=make_heat,
            progress_cb=_cb,
        )
    bar.progress(1.0, text="Done")
    st.session_state.result = result
    st.session_state.out_dir = out_dir


# --------------------------------------------------------------------------- #
# Step 4 -- results
# --------------------------------------------------------------------------- #
if "result" in st.session_state:
    result = st.session_state.result
    traj, summary, avoid = result.trajectories, result.summary, result.avoidance

    st.header("4. Results")
    speeds = traj["speed_mps"].dropna()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pedestrians tracked", result.meta["n_tracks"])
    m2.metric("Median speed", f"{speeds.median():.2f} m/s" if not speeds.empty else "—")
    m3.metric("Mean speed", f"{speeds.mean():.2f} m/s" if not speeds.empty else "—")
    m4.metric("Avoidance events",
              int((avoid["event_type"] == "avoidance").sum()) if not avoid.empty else 0)

    tabs = st.tabs(["Video", "Heatmap", "Speeds", "Trajectories", "Avoidance", "Downloads"])

    with tabs[0]:
        v = result.outputs.get("annotated_video")
        if v and os.path.exists(v):
            st.video(v)
        else:
            st.info("Annotated video not generated.")

    with tabs[1]:
        h = result.outputs.get("heatmap")
        if h and os.path.exists(h):
            st.image(h, caption="Foot-position density (where people walk/dwell)",
                     use_column_width=True)
        else:
            st.info("Heatmap not generated.")

    with tabs[2]:
        sp = result.outputs.get("speed_hist")
        if sp and os.path.exists(sp):
            st.image(sp, use_column_width=True)
        st.dataframe(summary, use_container_width=True, hide_index=True)

    with tabs[3]:
        st.dataframe(traj.head(2000), use_container_width=True, hide_index=True)
        st.caption(f"Showing up to 2000 of {len(traj)} rows. Full data in the CSV download.")

    with tabs[4]:
        if avoid.empty:
            st.info("No close-encounter events detected with the current thresholds.")
        else:
            st.dataframe(avoid, use_container_width=True, hide_index=True)
            st.caption("`avoidance` = at least one pedestrian changed heading beyond "
                       "the threshold near closest approach; `close_pass` = they passed "
                       "close without a notable manoeuvre.")

    with tabs[5]:
        for label, key in [
            ("Trajectories + speed (CSV)", "trajectories_csv"),
            ("Per-pedestrian summary (CSV)", "summary_csv"),
            ("Avoidance events (CSV)", "avoidance_csv"),
            ("Run metadata (JSON)", "metadata"),
            ("Annotated video (MP4)", "annotated_video"),
            ("Heatmap (PNG)", "heatmap"),
        ]:
            path = result.outputs.get(key)
            if path and os.path.exists(path):
                with open(path, "rb") as f:
                    st.download_button(label, f.read(), file_name=os.path.basename(path))
