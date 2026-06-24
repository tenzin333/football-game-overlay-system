# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A football (soccer) broadcast overlay system. A YOLO model detects players/ball/referees in a match video; the detections are drawn as boxes in the browser **on top of the playing video** rather than burned into the video pixels. The custom model is trained on a 4-class Roboflow dataset: `ball`, `goalkeeper`, `player`, `referee`.

## Architecture: the canvas-overlay design

The core idea (documented in [static/app.js](static/app.js)) is a **pre-computed pipeline** — there is no live inference in the request path. The browser plays the real video and strokes per-frame markers onto a transparent canvas layered over it.

The **live overlay path** is fed by the tracking pipeline (see below), via [tracks_to_json.py](tracks_to_json.py):

1. **Offline pass** — [tracks_to_json.py](tracks_to_json.py) loads the cached ByteTrack tracks (`cfg.track_stub`), runs jersey OCR ([jersey_ocr.py](jersey_ocr.py)) to attach a number/name to each player track, and writes everything to `cfg.tracks_json` (`static/tracks_<stem>.json`). The JSON also stores `width`, `height`, and `fps` so the frontend can map `video.currentTime → frame index` and size the canvas to native pixels.
2. **Serve** — [server.py](server.py) is a small FastAPI app. It serves `index.html`, mounts `/static` (no-cache), `/media` (input videos), `/output` via `StaticFiles` (which honors HTTP **Range** requests — required for `<video>` seeking), and exposes **`/api/manifest`** returning `{video, video_url, tracks_url}` for the currently-configured clip. It also accepts **`POST /api/upload`** (a video file) which saves it to `input_dir` and runs the pipeline in a single-worker background thread, with progress polled via **`GET /api/jobs/{id}`** (`status` queued→processing→done/error, `stage` text, and on done a `result` of `{video, video_url, tracks_url}`). The UI's "Video input" card drives this.
3. **Render** — [static/app.js](static/app.js) fetches `/api/manifest`, sets `<video>.src` and loads the matching tracks JSON (nothing about the clip is hardcoded in the page), then on each frame looks up `frames[floor(currentTime * fps)]` and strokes ellipses/nameplates onto a transparent `<canvas>` over the video. `q` cycles to isolate one player (with velocity-based re-acquisition across ByteTrack id switches), `d` shows everyone; the side panel has buttons mirroring those keys. Uses `requestVideoFrameCallback` for frame-accurate sync (falls back to `requestAnimationFrame`).

Consequence: **if the video or model changes, re-run `tracks_to_json.py`** (and delete the stale stubs — see below) to regenerate the tracks JSON, or the overlay will be stale/misaligned. Boxes are stored in native video pixels; the canvas is sized to `videoWidth/videoHeight` and CSS scales it, so coordinates are used as-is.

## Configuration (config.yaml)

Everything that used to be hardcoded lives in [config.yaml](config.yaml), loaded by [config.py](config.py) into typed dataclasses (`Config.from_args()` also honors `--config/--video/--model`). Change `video:`/`model:` there to switch what every script operates on. **All artifact paths are derived per-video from the video's filename stem** (`config.py` properties: `track_stub`, `jersey_stub`, `jersey_votes`, `tracks_json`, `boxes_json`, `roster_json`, `overlay_video`, `pred_video`), so different clips never clobber each other's caches/outputs. `roster_json` prefers a per-clip `static/roster_<stem>.json` and falls back to the shared `static/roster.json`. Tunables (detection conf/batch, OCR knobs, annotation colors, output fps/fourcc, server host/port) are all there too. Override the config file location with the `OVERLAY_CONFIG` env var.

**Legacy path:** [detect_to_json.py](detect_to_json.py) → [static/boxes.json](static/boxes.json) was the original overlay source (raw boxes from the generic `yolo26m.pt` COCO model, no tracking/identity). `app.js` no longer reads `boxes.json`; `detect_to_json.py` is kept only for reference.

## The tracking pipeline

[main.py](main.py) runs the burn-to-video pipeline: `read_video` → `Tracker(cfg.model_path, …)` → `get_object_tracks` (caches to `cfg.track_stub`) → `draw_annotations` → `save_video(cfg.overlay_video, …)`.

- [trackers/tracker.py](trackers/tracker.py) — `Tracker(model_path, conf, batch_size, player_color, referee_color)` wraps YOLO + `supervision`'s `sv.ByteTrack` (colors are RGB from config, reversed to BGR internally). `get_object_tracks` builds a per-frame `{players, referees, ball}` dict keyed by stable track id (goalkeepers are remapped to `player`), cached via `read_from_stub`. `draw_annotations` burns player + referee ellipses into the frames (ball not yet drawn here).
- [jersey_ocr.py](jersey_ocr.py) — `read_jersey_numbers(video, tracks, stub_path, votes_path, cfg)` reads each player's shirt number with EasyOCR, votes per track id, and caches `{track_id: number}` to the jersey stub (raw votes dumped to `votes_path` for re-tuning without re-running OCR). `cfg` is the `Ocr` dataclass from config.yaml; sparse by nature at broadcast distance.
- [static/roster.json](static/roster.json) — user-edited `number → display name` map. Numbers not listed fall back to `#<number>`; unread players fall back to `PLAYER <id>`.

**Stubs are caches, not outputs:** `tracks_to_json.py`/`main.py` read the per-video `stubs/*.pkl` when present and skip the expensive work. After changing the model, video, or OCR knobs, delete the relevant stub (`stubs/track_stubs_<stem>.pkl` and/or `stubs/jersey_numbers_<stem>.pkl`) before re-running.

## Models — note which script uses which

There are two distinct model usages, and they are **not** the same model:
- [detect_to_json.py](detect_to_json.py) loads `yolo26m.pt` (a generic COCO model at repo root) — legacy path, see above.
- [trackers/tracker.py](trackers/tracker.py) and [yolo_inference.py](yolo_inference.py) load `models/best.pt` — the **custom-trained** 4-class football model.

`models/best.pt` and `models/last.pt` are the best/last checkpoints from training; `training/` holds the raw training run outputs (`runs/detect/train*`).

## Common commands

All Python runs through a local venv (git-ignored — create it with
`python -m venv venv` then `venv\Scripts\python -m pip install -r requirements.txt`).
On Windows:

```
# 1. (Re)generate the overlay's tracks JSON — run after any video/model change.
#    Reads the per-video track stub + runs jersey OCR; delete the stubs to force a rebuild.
venv\Scripts\python tracks_to_json.py                 # uses config.yaml's `video`
venv\Scripts\python tracks_to_json.py --video other.mp4   # or override per-run

# 2. Serve the overlay, then open http://localhost:8000
venv\Scripts\python server.py                         # honors config.yaml host/port
#   or: venv\Scripts\python -m uvicorn server:app --reload

# Burn annotations into a video instead of overlaying (writes output_videos/<stem>_overlay.mp4)
venv\Scripts\python main.py

# Quick model sanity-check (writes output_videos/<stem>_pred.mp4 via ffmpeg)
venv\Scripts\python yolo_inference.py
```

EasyOCR's first run downloads models and prints a Unicode progress bar that crashes the
default Windows cp1252 console; prefix the first `tracks_to_json.py` run with `set PYTHONUTF8=1`.

Dependencies ([requirements.txt](requirements.txt)): `ultralytics`, `fastapi`, `uvicorn[standard]`, `supervision`, `easyocr`, `pyyaml`, `python-multipart` (for upload form parsing). OpenCV (`cv2`) is pulled in transitively by ultralytics.

## In progress / known gaps

Working today: config-driven per-video pipeline, ByteTrack tracking, jersey OCR + roster identity, the canvas overlay, the burn-to-video path, and the web upload-and-process flow (UI "Video input" card → `/api/upload` → `/api/jobs/{id}`).

Open items, roughly in priority order:

- **Roster is placeholder.** [static/roster.json](static/roster.json) maps `9→Stafford, 12→Akers`, which don't match the numbers OCR reads for the demo clip `08fd33_4` (1, 3, 4, 15). Until real squad `number → name` mappings are added (shared file, or a per-clip `static/roster_<stem>.json`), identified players show as `#<number>` rather than a name.
- **Jersey OCR is sparse.** Broadcast-distance + CPU EasyOCR confidently reads ~5 of ~24 tracks per clip; this is inherent, not a bug. Levers live in `config.yaml` `ocr:` (raw votes cached to `jersey_votes` for re-tuning without re-running OCR).
- **`sv.ByteTrack` is deprecated** (supervision 0.28+, removed in 0.30; 0.29 installed). Needs migration before bumping supervision.
- **Ball not drawn in the burn path** — `Tracker.draw_annotations` draws only players + referees. The browser overlay *does* draw the ball.
- **`read_video` loads every frame into memory** ([utils/video_utils.py](utils/video_utils.py)) — still true for the **burn path** ([main.py](main.py)), which needs every frame to draw + save, so long clips OOM there. The **tracking/overlay path** ([tracks_to_json.py](tracks_to_json.py) → `Tracker.get_object_tracks_from_video`) now streams via `read_video_batches`, so it (and the web upload pipeline) processes arbitrarily long clips at flat (~one batch) memory.
- **Output fps defaults to 24** (`output.fps: null` → 24 in `main.py`) while the sample video is 25 fps; set `output.fps` to match a given source if exact timing matters.

## Training

Training is done in [training/football_training_yolo.ipynb](training/football_training_yolo.ipynb), not from a script. It downloads the dataset from Roboflow (`football-players-detection-3zvbc`, version 20) and trains via the `yolo` CLI:

```
yolo task=detect mode=train model=yolo26n.pt data=football-players-detection-20/data.yaml epochs=100 imgsz=640 batch=4 workers=2 cache=False
```

The notebook deliberately uses the **nano** model (`yolo26n.pt`) with `batch=4` because it targets a CPU-only, low-RAM machine — on a GPU (Colab/Kaggle) switch to `yolo26m.pt` and raise the batch. After training, copy the run's `weights/best.pt` into `models/best.pt` for inference. The dataset class order is fixed by [training/football-players-detection-20/data.yaml](training/football-players-detection-20/data.yaml): `['ball', 'goalkeeper', 'player', 'referee']`.
