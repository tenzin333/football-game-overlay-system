"""Burn tracked annotations into an output video (the non-browser path).

Reads the configured video, tracks objects (cached per-video), draws ellipses, and
writes output_videos/<stem>_overlay.mp4. All paths/tunables come from config.yaml;
override per-run with --config/--video/--model.
"""

from config import Config
from utils import read_video, save_video
from trackers import Tracker


def main():
    cfg = Config.from_args()

    videoFrames = read_video(cfg.video_path)

    tracker = Tracker(
        cfg.model_path,
        conf=cfg.detection.conf,
        batch_size=cfg.detection.batch_size,
        player_color=cfg.annotation.player_color,
        referee_color=cfg.annotation.referee_color,
    )

    tracks = tracker.get_object_tracks(videoFrames, read_from_stub=True, stub_path=cfg.track_stub)

    output_video_frames = tracker.draw_annotations(videoFrames, tracks)

    fps = cfg.output.fps or 24
    save_video(output_video_frames, cfg.overlay_video, fps=fps, fourcc=cfg.output.fourcc)
    print(f"Wrote {cfg.overlay_video}")


if __name__ == '__main__':
    main()
