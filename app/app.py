# Run with:  streamlit run app\app.py

import os
import time
import tempfile
import threading
from collections import deque
from datetime import datetime

import cv2
import streamlit as st
from ultralytics import YOLO

PROJECT = r"C:\SentryVision"
MODEL_PATH = os.path.join(PROJECT, "models", "best.pt")
ALERT_DIR = os.path.join(PROJECT, "alerts")


MIN_FRAMES = 3   # gun must be seen in 3 frames in a row before we alert
COOLDOWN = 30    # seconds to wait before the next alert
BEFORE = 5       # seconds of video kept from BEFORE the alert
AFTER = 10       # seconds of video recorded AFTER the alert


def beep():
    # Plays the Windows alert sound without freezing the video
    try:
        import winsound
        winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
    except Exception:
        pass


def notify(stamp, snap_path):
    # Shows a Windows notification with the snapshot (runs in the background)
    def send():
        try:
            from winotify import Notification
            Notification(app_id="SentryVision",
                         title="FIREARM DETECTED",
                         msg=f"Alert at {stamp}. Snapshot and clip saved.",
                         icon=snap_path).show()
        except Exception:
            pass
    threading.Thread(target=send, daemon=True).start()


# 1. Page setup
st.set_page_config(page_title="SentryVision", layout="wide")
st.title("SentryVision: Live Handgun Detection")


# 2. Load our trained model (only once)
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()


# 3. Sidebar settings
st.sidebar.header("Settings")
source = st.sidebar.radio("Video source", ["Webcam", "Video file"])
conf = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.5, 0.05)
run = st.sidebar.toggle("Start detection")

video = 0  # 0 = the laptop's webcam
if source == "Video file":
    uploaded = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded:
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp.write(uploaded.read())
        video = temp.name
    else:
        video = None


# 4. Places on the page that we update
status_box = st.empty()
frame_box = st.empty()
st.subheader("Recent alerts")
alerts_box = st.empty()


def show_recent_alerts():
    snaps = sorted(f for f in os.listdir(ALERT_DIR) if f.endswith(".jpg"))[-3:][::-1]
    with alerts_box.container():
        if not snaps:
            st.write("No alerts yet.")
            return
        cols = st.columns(3)
        for col, name in zip(cols, snaps):
            col.image(os.path.join(ALERT_DIR, name), caption=name)

show_recent_alerts()


# 5. Detection loop
if run and video is not None:
    if video == 0:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # DirectShow: more reliable webcam on Windows
    else:
        cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        status_box.error("Could not open the camera/video. Close other apps or tabs using the webcam, then try again.")

    buffer = deque()   # the last few seconds of frames: (time, frame)
    streak = 0         # how many frames in a row had a gun
    last_alert = 0     # when the last alert happened
    writer = None      # the video clip being recorded
    record_until = 0   # when to stop recording

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            status_box.error("Could not read a frame. Close other apps or tabs using the webcam, then try again.")
            break

        now = time.time()
        result = model(frame, conf=conf, verbose=False)[0]
        guns = len(result.boxes)
        frame = result.plot()

        # Keep only the last BEFORE seconds of frames
        buffer.append((now, frame))
        while now - buffer[0][0] > BEFORE:
            buffer.popleft()

        # Count frames in a row with a gun (reset to 0 if no gun)
        streak = streak + 1 if guns > 0 else 0
        alarm = streak >= MIN_FRAMES

        # New alert: snapshot + beep + start the clip
        if alarm and now - last_alert > COOLDOWN:
            last_alert = now
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap_path = os.path.join(ALERT_DIR, f"snap_{stamp}.jpg")
            cv2.imwrite(snap_path, frame)
            beep()
            notify(datetime.now().strftime("%H:%M:%S"), snap_path)

            span = max(now - buffer[0][0], 0.001)
            fps = min(max(len(buffer) / span, 5), 30)
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(os.path.join(ALERT_DIR, f"clip_{stamp}.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for _, old_frame in buffer:   # the 5 seconds BEFORE the alert
                writer.write(old_frame)
            record_until = now + AFTER
            show_recent_alerts()

        # Keep recording the 10 seconds AFTER the alert
        elif writer is not None:
            writer.write(frame)
            if now >= record_until:
                writer.release()
                writer = None

        # Red border + status message
        if alarm:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 12)
            msg = "FIREARM DETECTED"
            if writer is not None:
                msg += " · recording clip"
            status_box.error(msg)
        elif guns > 0:
            status_box.warning(f"Possible firearm, checking ({streak}/{MIN_FRAMES} frames)")
        else:
            status_box.success("No firearm detected")

        fps_now = 1 / max(time.time() - now, 0.001)
        cv2.putText(frame, f"FPS: {fps_now:.0f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        frame_box.image(frame, channels="BGR")

    if writer is not None:
        writer.release()
    cap.release()
else:
    status_box.info("Turn on 'Start detection' in the sidebar.")
