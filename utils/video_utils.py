import cv2

def read_video(videoUrl):
    cap = cv2.VideoCapture(videoUrl)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    return frames

def read_video_batches(videoUrl, batch_size=20):
    """Yield frames in lists of up to `batch_size`, streaming from disk so the whole
    video is never materialized in memory at once.

    This is the memory-safe counterpart to read_video: peak usage is one batch of
    frames regardless of clip length, which is what lets the tracking pipeline handle
    long videos. The burn path (main.py) still uses read_video because draw_annotations
    + save_video need every frame retained.
    """
    cap = cv2.VideoCapture(videoUrl)
    try:
        batch = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            batch.append(frame)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
    finally:
        cap.release()

def save_video(outputVideoFrames, outputVideoPath, fps=24, fourcc="mp4v"):
    """Write frames to a video. fourcc/fps are configurable; mp4v matches an .mp4 container."""
    code = cv2.VideoWriter_fourcc(*fourcc)
    out = cv2.VideoWriter(outputVideoPath, code, fps, (outputVideoFrames[0].shape[1], outputVideoFrames[0].shape[0]))

    for frame in outputVideoFrames:
        out.write(frame)
    out.release()
