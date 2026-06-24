"""Pre-pass: run YOLO over the video once and dump per-frame boxes to static/boxes.json.

The browser overlay plays the real video and draws these boxes on an HTML canvas,
so nothing is baked into the video pixels. Run this once whenever the video or model
changes:

    venv\\Scripts\\python detect_to_json.py
"""

import json
import os

import cv2
from ultralytics import YOLO

from config import Config


def main() -> None:
    cfg = Config.from_args()
    video_path = cfg.video_path
    model_path = cfg.legacy_detect.model
    output_path = cfg.boxes_json
    conf = cfg.legacy_detect.conf

    # Read video metadata once (fps + native resolution) so the frontend can map
    # video.currentTime -> frame index and size the canvas to native pixels.
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    model = YOLO(model_path)

    frames = []
    # stream=True yields one Result per frame without holding the whole video in memory.
    for result in model.predict(video_path, stream=True, conf=conf, verbose=False):
        boxes = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append(
                {
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                    "cls": model.names[int(box.cls)],
                    "conf": round(float(box.conf), 3),
                }
            )
        frames.append(boxes)
        if len(frames) % 50 == 0:
            print(f"  processed {len(frames)} frames...")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {
        "video": os.path.basename(video_path),
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Wrote {output_path}: {len(frames)} frames, {width}x{height} @ {fps:.2f} fps")


if __name__ == "__main__":
    main()
