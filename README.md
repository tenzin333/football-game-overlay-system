# Football Game Overlay System

A football (soccer) broadcast overlay. A custom-trained YOLO model detects players,
goalkeepers, referees, and the ball in a match video; the detections are drawn as
markers **in the browser, on top of the playing video** — not burned into the pixels.

The pipeline is **pre-computed**: there is no live inference in the request path. An
offline pass tracks every object (ByteTrack) and reads jersey numbers (OCR), writing a
per-frame JSON. The browser plays the real video and strokes ellipses / nameplates onto
a transparent canvas layered over it, synced frame-accurately via
`requestVideoFrameCallback`.

## Setup

Requires Python 3.10+.

```bash
python -m venv venv
# Windows:
venv\Scripts\python -m pip install -r requirements.txt
# macOS/Linux:
# venv/bin/python -m pip install -r requirements.txt
```

The custom 4-class model (`models/best.pt`) is included. The first OCR run downloads
EasyOCR models automatically.

## Run the overlay

```bash
# 1. Pre-compute the overlay data for the configured clip (tracking + jersey OCR).
#    On Windows, prefix the first run with UTF-8 mode so EasyOCR's progress bar
#    doesn't crash the cp1252 console:  set PYTHONUTF8=1
venv\Scripts\python tracks_to_json.py            # uses config.yaml's `video`
venv\Scripts\python tracks_to_json.py --video other.mp4   # or override per-run

# 2. Serve it, then open http://localhost:8000
venv\Scripts\python server.py
```

In the browser: `q` isolates one player (with re-acquisition across track-id switches),
`d` shows everyone; the side panel mirrors those keys. You can also drag a video into the
**Video input** card to upload and process it in the background (progress is polled live).

Long clips are streamed frame-by-frame through the tracker, so processing memory stays
flat regardless of video length.

## Other entry points

```bash
venv\Scripts\python main.py            # burn annotations into output_videos/<stem>_overlay.mp4
venv\Scripts\python yolo_inference.py  # quick model sanity-check
```

## Configuration

Everything tunable lives in [config.yaml](config.yaml) — change `video:` / `model:` to
switch what every script operates on. All artifact paths are derived per-video from the
filename stem, so different clips never clobber each other's caches/outputs. Override the
config file location with the `OVERLAY_CONFIG` env var.

After changing the video, model, or OCR settings, delete the relevant per-video stub
(`stubs/track_stubs_<stem>.pkl` / `stubs/jersey_numbers_<stem>.pkl`) to force a rebuild.

## Training

Training is done in [training/football_training_yolo.ipynb](training/football_training_yolo.ipynb),
which downloads the dataset from Roboflow and trains via the `yolo` CLI. Set a
`ROBOFLOW_API_KEY` environment variable before running the download cell (the key is no
longer hardcoded). The dataset images and run outputs are git-ignored; only the dataset's
`data.yaml` (which fixes the class order `['ball','goalkeeper','player','referee']`) is
kept in-repo. Copy a run's `weights/best.pt` into `models/best.pt` for inference.

## How it fits together

See [CLAUDE.md](CLAUDE.md) for the full architecture notes (the canvas-overlay design,
the tracking pipeline, per-video artifact paths, and known gaps).
