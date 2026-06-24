"""Read each player's jersey number with OCR and aggregate it per ByteTrack track id.

This is what gives the overlay a player *identity*: the detector only knows "player", and
ByteTrack only assigns arbitrary integer ids, so to show a name we read the shirt number
from the video pixels and (later, in tracks_to_json.py) map number -> name via a roster.

OCR is slow, so the per-track result is cached to a pickle stub exactly like
trackers/tracker.py caches its tracks. Re-run only when the video or model changes.

Caveat: broadcast-distance jersey OCR is best-effort. Many tracks will get no confident
number and simply won't appear in the returned map (the caller falls back to the id).
The tuning knobs live in config.yaml (`ocr:`): sample rate, confidence, crop region,
vote thresholds.
"""

import os
import pickle
from collections import Counter

import cv2

from config import Ocr
from utils import get_bbox_width, get_center_of_bbox


def _plausible_number(digits):
    """True if `digits` is a plausible 1-99 shirt number (no lone 0, no leading zero)."""
    if not (digits.isdigit() and 1 <= len(digits) <= 2):
        return False
    if len(digits) == 2 and digits[0] == "0":  # "01".."09" are misreads, not shirt numbers
        return False
    return 1 <= int(digits) <= 99


def _jersey_crop(frame, bbox, cfg):
    """Crop the torso region of a player bbox, upscaled, or None if too small."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    cx, _ = get_center_of_bbox(bbox)
    half_w = (get_bbox_width(bbox) * cfg.crop_width) / 2

    left = max(0, int(cx - half_w))
    right = min(fw, int(cx + half_w))
    top = max(0, int(y1 + cfg.crop_top * h))
    bottom = min(fh, int(y1 + cfg.crop_bottom * h))
    if right - left < 4 or bottom - top < 4:
        return None

    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    scale = cfg.target_h / crop.shape[0]
    return cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), cfg.target_h))


def read_jersey_numbers(
    video_path,
    tracks,
    stub_path="stubs/jersey_numbers.pkl",
    votes_path=None,
    cfg=None,
    read_from_stub=True,
):
    """Return {track_id: number_str} for players whose number was read confidently.

    `cfg` is an `Ocr` config (defaults applied if omitted). `votes_path`, if given,
    receives the raw per-track vote counters so thresholds can be re-tuned later
    without re-running OCR.
    """
    cfg = cfg or Ocr()
    if read_from_stub and stub_path is not None and os.path.exists(stub_path):
        with open(stub_path, "rb") as f:
            return pickle.load(f)

    import easyocr  # imported lazily so the rest of the pipeline doesn't need it

    reader = easyocr.Reader(["en"], gpu=False)
    player_frames = tracks["players"]
    num_frames = len(player_frames)

    votes = {}  # track_id -> Counter of recognized digit strings

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    frame_num = -1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1
        if frame_num >= num_frames or frame_num % cfg.frame_step != 0:
            continue

        for track_id, player in player_frames[frame_num].items():
            if votes.get(track_id) and sum(votes[track_id].values()) >= cfg.max_votes:
                continue
            crop = _jersey_crop(frame, player["bbox"], cfg)
            if crop is None:
                continue
            for _box, text, conf in reader.readtext(crop, allowlist="0123456789"):
                digits = text.strip()
                if conf >= cfg.min_conf and _plausible_number(digits):
                    votes.setdefault(track_id, Counter())[digits] += 1

        if frame_num % 50 == 0:
            print(f"  OCR processed frame {frame_num}/{num_frames}...")

    cap.release()

    # Persist the raw per-track vote counters so the thresholds can be re-tuned later
    # without re-running the (slow) OCR pass.
    if votes_path is not None:
        os.makedirs(os.path.dirname(votes_path), exist_ok=True)
        with open(votes_path, "wb") as f:
            pickle.dump({int(tid): dict(c) for tid, c in votes.items()}, f)

    # Majority vote per track id: keep a number only when the track has enough votes and
    # the winner strictly beats the runner-up, so a single noisy frame (or a tie between
    # two equally-likely misreads) can't name a player.
    numbers = {}
    for tid, counter in votes.items():
        if sum(counter.values()) < cfg.min_votes:
            continue
        top = counter.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            numbers[tid] = top[0][0]

    if stub_path is not None:
        os.makedirs(os.path.dirname(stub_path), exist_ok=True)
        with open(stub_path, "wb") as f:
            pickle.dump(numbers, f)

    print(f"Read jersey numbers for {len(numbers)} of {len(player_frames[0]) if num_frames else 0}+ tracks")
    return numbers
