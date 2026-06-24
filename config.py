"""Central, file-driven configuration for the overlay system.

Loads `config.yaml` (overridable) into typed dataclasses and derives every artifact
path from the selected video's stem, so all scripts share one source of truth and
different clips never clobber each other's caches/outputs.

Typical use in a script::

    from config import Config
    cfg = Config.from_args()          # reads config.yaml + --config/--video/--model
    cap = cv2.VideoCapture(cfg.video_path)
    tracks_out = cfg.tracks_json      # static/tracks_<stem>.json

Nothing here imports cv2/torch/ultralytics, so it's cheap to import anywhere.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_CONFIG_PATH = os.environ.get("OVERLAY_CONFIG", "config.yaml")


@dataclass
class Paths:
    input_dir: str = "input_videos"
    output_dir: str = "output_videos"
    stub_dir: str = "stubs"
    static_dir: str = "static"
    models_dir: str = "models"


@dataclass
class Detection:
    conf: float = 0.1
    batch_size: int = 20


@dataclass
class Ocr:
    enabled: bool = True
    frame_step: int = 2
    min_conf: float = 0.45
    min_votes: int = 2
    max_votes: int = 25
    crop_top: float = 0.15
    crop_bottom: float = 0.55
    crop_width: float = 0.6
    target_h: int = 128


@dataclass
class Annotation:
    player_color: tuple = (255, 45, 85)
    referee_color: tuple = (255, 214, 10)


@dataclass
class Output:
    fps: Optional[float] = None
    fourcc: str = "mp4v"


@dataclass
class LegacyDetect:
    model: str = "yolo26m.pt"
    conf: float = 0.25


@dataclass
class Inference:
    conf: float = 0.25


@dataclass
class Server:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class Config:
    video: str = "08fd33_4.mp4"
    model: str = "models/best.pt"
    paths: Paths = field(default_factory=Paths)
    detection: Detection = field(default_factory=Detection)
    ocr: Ocr = field(default_factory=Ocr)
    annotation: Annotation = field(default_factory=Annotation)
    output: Output = field(default_factory=Output)
    legacy_detect: LegacyDetect = field(default_factory=LegacyDetect)
    inference: Inference = field(default_factory=Inference)
    server: Server = field(default_factory=Server)

    # -- loading -------------------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[str] = None, **overrides) -> "Config":
        """Build a Config from a YAML file (if present) plus keyword overrides."""
        path = path or DEFAULT_CONFIG_PATH
        data: dict = {}
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        return _build(cls, data)

    @classmethod
    def from_args(cls, argv=None, parser: Optional[argparse.ArgumentParser] = None) -> "Config":
        """Load config honoring the common --config/--video/--model CLI flags."""
        parser = parser or argparse.ArgumentParser()
        add_common_args(parser)
        args, _ = parser.parse_known_args(argv)
        return cls.load(args.config, video=args.video, model=args.model)

    # -- resolved inputs -----------------------------------------------------------
    @property
    def video_path(self) -> str:
        """Absolute-ish path to the source video (bare names resolve in input_dir)."""
        return _resolve(self.video, self.paths.input_dir)

    @property
    def model_path(self) -> str:
        return _resolve(self.model, self.paths.models_dir)

    @property
    def stem(self) -> str:
        """Video filename without extension — the key every artifact is named after."""
        return Path(self.video).stem

    # -- derived artifact paths (per-video, so clips don't collide) ----------------
    @property
    def track_stub(self) -> str:
        return self._stub(f"track_stubs_{self.stem}.pkl")

    @property
    def jersey_stub(self) -> str:
        return self._stub(f"jersey_numbers_{self.stem}.pkl")

    @property
    def jersey_votes(self) -> str:
        return self._stub(f"jersey_votes_{self.stem}.pkl")

    @property
    def tracks_json(self) -> str:
        return self._static(f"tracks_{self.stem}.json")

    @property
    def boxes_json(self) -> str:
        return self._static(f"boxes_{self.stem}.json")

    @property
    def roster_json(self) -> str:
        """Per-video roster if it exists, else the shared static/roster.json."""
        per_video = self._static(f"roster_{self.stem}.json")
        if os.path.exists(per_video):
            return per_video
        return self._static("roster.json")

    @property
    def overlay_video(self) -> str:
        return self._output(f"{self.stem}_overlay.mp4")

    @property
    def pred_video(self) -> str:
        return self._output(f"{self.stem}_pred.mp4")

    # URL paths used by the web frontend (mount points in server.py).
    @property
    def video_url(self) -> str:
        return f"/media/{Path(self.video_path).name}"

    @property
    def tracks_url(self) -> str:
        return f"/static/{Path(self.tracks_json).name}"

    # -- helpers -------------------------------------------------------------------
    def _stub(self, name: str) -> str:
        return os.path.join(self.paths.stub_dir, name)

    def _static(self, name: str) -> str:
        return os.path.join(self.paths.static_dir, name)

    def _output(self, name: str) -> str:
        return os.path.join(self.paths.output_dir, name)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Register the --config/--video/--model flags shared by the pipeline scripts."""
    parser.add_argument("--config", default=None, help="Path to a YAML config file.")
    parser.add_argument("--video", default=None, help="Override the input video.")
    parser.add_argument("--model", default=None, help="Override the model path.")


def _resolve(value: str, base_dir: str) -> str:
    """Return value as-is if it points at an existing/explicit path, else join base_dir."""
    if os.path.isabs(value) or os.path.exists(value) or os.path.dirname(value):
        return value
    return os.path.join(base_dir, value)


def _build(tp, value):
    """Recursively construct dataclass `tp` from a (possibly nested) dict.

    Unknown keys are ignored so the YAML can carry comments/extras, and nested
    dataclasses (identified via their default_factory) are built recursively.
    """
    if not is_dataclass(tp) or not isinstance(value, dict):
        return value
    sub_types = {
        f.name: f.default_factory
        for f in fields(tp)
        if f.default_factory is not MISSING and is_dataclass(f.default_factory)
    }
    known = {f.name for f in fields(tp)}
    kwargs = {}
    for key, raw in value.items():
        if key not in known:
            continue
        kwargs[key] = _build(sub_types[key], raw) if key in sub_types else raw
    return tp(**kwargs)
