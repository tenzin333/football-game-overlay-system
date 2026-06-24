"""Pre-pass: flatten the tracked objects into static/tracks_<stem>.json for the overlay.

Unlike detect_to_json.py (which dumps raw per-frame YOLO boxes from the generic model),
this reads the *tracked* objects produced by the ByteTrack pipeline in
trackers/tracker.py. Each object carries a stable track id, so the browser overlay can
isolate a single player (press `q`) or show everyone (press `d`).

The tracks are normally already cached in the per-video track stub, so this script just
loads that pickle directly (no need to import supervision or re-run inference). If the
stub is missing it falls back to running the Tracker over the video to regenerate it.

All paths/tunables come from config.yaml. Run once whenever the video or model changes:

    venv\\Scripts\\python tracks_to_json.py            # uses config.yaml's `video`
    venv\\Scripts\\python tracks_to_json.py --video other.mp4
"""

import json
import os
import pickle

import cv2

from config import Config
from jersey_ocr import read_jersey_numbers


def load_tracks(cfg: Config) -> dict:
    """Return the cached tracks dict, regenerating it from the model if needed."""
    if os.path.exists(cfg.track_stub):
        with open(cfg.track_stub, "rb") as f:
            return pickle.load(f)

    # No cache: run the full tracking pipeline (needs ultralytics + supervision).
    # Stream the video in batches so long clips don't OOM (see read_video_batches).
    from trackers import Tracker

    print(f"{cfg.track_stub} not found — streaming the video through the tracker to regenerate it...")
    tracker = Tracker(
        cfg.model_path,
        conf=cfg.detection.conf,
        batch_size=cfg.detection.batch_size,
        player_color=cfg.annotation.player_color,
        referee_color=cfg.annotation.referee_color,
    )
    return tracker.get_object_tracks_from_video(
        cfg.video_path, read_from_stub=True, stub_path=cfg.track_stub
    )


def round_bbox(bbox: list) -> list:
    return [round(float(v), 1) for v in bbox]


def load_roster(cfg: Config) -> dict:
    """Number -> display name map (user-editable); empty if the file is absent."""
    if not os.path.exists(cfg.roster_json):
        return {}
    with open(cfg.roster_json, "r", encoding="utf-8") as f:
        roster = json.load(f)
    # Ignore the documentation key and coerce keys to strings.
    return {str(k): v for k, v in roster.items() if not str(k).startswith("_")}


def player_name(number, roster):
    """Resolve a roster name from a jersey number, falling back to '#<number>' or None."""
    if number is None:
        return None
    return roster.get(str(number), f"#{number}")


def build_tracks_json(cfg: Config, progress=None) -> str:
    """Run the overlay pipeline for `cfg` and write its tracks JSON; return the path.

    `progress(stage: str)`, if given, is called before each slow stage so callers
    (e.g. the upload endpoint) can surface what's happening.
    """
    def _say(stage):
        if progress:
            progress(stage)

    # Read video metadata once (fps + native resolution) so the frontend can map
    # video.currentTime -> frame index and size the canvas to native pixels.
    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {cfg.video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    _say("Detecting & tracking players…")
    tracks = load_tracks(cfg)
    num_frames = len(tracks["players"])

    # Read jersey numbers (cached) and resolve names via the roster.
    if cfg.ocr.enabled:
        _say("Reading jersey numbers…")
        numbers = read_jersey_numbers(
            cfg.video_path,
            tracks,
            stub_path=cfg.jersey_stub,
            votes_path=cfg.jersey_votes,
            cfg=cfg.ocr,
        )
    else:
        numbers = {}
    roster = load_roster(cfg)

    _say("Building overlay data…")

    frames = []
    for frame_num in range(num_frames):
        objects = []

        # Players and referees are keyed by their ByteTrack track id.
        for track_id, player in tracks["players"][frame_num].items():
            number = numbers.get(track_id)
            objects.append(
                {
                    "id": int(track_id),
                    "cls": "player",
                    "bbox": round_bbox(player["bbox"]),
                    "number": number,
                    "name": player_name(number, roster),
                }
            )
        for track_id, referee in tracks["referees"][frame_num].items():
            objects.append(
                {"id": int(track_id), "cls": "referee", "bbox": round_bbox(referee["bbox"])}
            )

        # The ball isn't tracked with an id; it's a single optional detection per frame.
        ball = tracks["ball"][frame_num]
        if ball and "bbox" in ball:
            objects.append({"id": None, "cls": "ball", "bbox": round_bbox(ball["bbox"])})

        frames.append(objects)

    os.makedirs(os.path.dirname(cfg.tracks_json), exist_ok=True)
    payload = {
        "video": os.path.basename(cfg.video_path),
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
    }
    with open(cfg.tracks_json, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Wrote {cfg.tracks_json}: {len(frames)} frames, {width}x{height} @ {fps:.2f} fps")
    return cfg.tracks_json


def main() -> None:
    cfg = Config.from_args()
    build_tracks_json(cfg)


if __name__ == "__main__":
    main()
