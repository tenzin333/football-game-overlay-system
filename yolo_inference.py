"""Run the trained model over a video and write a browser-playable H.264 .mp4.

Ultralytics' `save=True` writes WMV2-in-AVI, and OpenCV's VideoWriter on Windows
only reliably produces mpeg4 (which browsers won't play). So we stream
predictions, render each annotated frame with result.plot(), and pipe the raw
frames into ffmpeg, which encodes H.264. Requires ffmpeg on PATH.

    venv\\Scripts\\python yolo_inference.py
"""

import os
import subprocess

import cv2
from ultralytics import YOLO

from config import Config


def main() -> None:
    cfg = Config.from_args()
    video_path = cfg.video_path
    output_path = cfg.pred_video
    conf = cfg.inference.conf

    # Read fps/size from the source so the output matches it.
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    model = YOLO(cfg.model_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # ffmpeg reads raw BGR frames on stdin (the exact format result.plot() returns)
    # and encodes H.264. +faststart moves the moov atom up front so the browser can
    # start playing before the whole file downloads.
    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            output_path,
        ],
        stdin=subprocess.PIPE,
    )

    count = 0
    # stream=True yields one Result per frame without buffering the whole video.
    for result in model.predict(video_path, stream=True, conf=conf, verbose=False):
        ffmpeg.stdin.write(result.plot().tobytes())  # plot() -> annotated BGR frame
        count += 1
        if count % 50 == 0:
            print(f"  wrote {count} frames...")

    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"Wrote {output_path}: {count} frames, {width}x{height} @ {fps:.2f} fps")


if __name__ == "__main__":
    main()
