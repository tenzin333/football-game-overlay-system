"""FastAPI server for the canvas overlay.

Serves the page, the source video (with HTTP range support so seeking works), the
precomputed tracks JSON, and a small /api/manifest the frontend reads to learn which
video + tracks file to load — so nothing is hardcoded in the page.

It also accepts video uploads (/api/upload) and runs the full tracking + OCR pipeline
for them in a background worker, reporting progress via /api/jobs/{id}. All paths come
from config.yaml (override the file via the OVERLAY_CONFIG env var).

    venv\\Scripts\\python server.py                       # honors config.yaml host/port
    venv\\Scripts\\python -m uvicorn server:app --reload

then open http://localhost:8000
"""

import itertools
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import Config

# Make stdout tolerate the Unicode that ultralytics/easyocr print, even on a cp1252
# Windows console, so a stray glyph can't crash a background job.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

cfg = Config.load()

app = FastAPI(title="Football Game Overlay")


class NoCacheStaticFiles(StaticFiles):
    """StaticFiles that tells the browser never to cache — so UI/JSON edits show up on
    a normal refresh instead of being masked by a stale cached copy."""

    def is_not_modified(self, response_headers, request_headers) -> bool:
        return False  # never answer with 304 Not Modified

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response


# Code/data assets must never be cached (avoids stale UI); the video can be (it's big).
# StaticFiles honors HTTP Range requests, which the <video> element needs for seeking.
app.mount("/static", NoCacheStaticFiles(directory=cfg.paths.static_dir), name="static")
app.mount("/media", StaticFiles(directory=cfg.paths.input_dir), name="media")
app.mount("/output", StaticFiles(directory=cfg.paths.output_dir), name="output")


# ── Upload + background processing ────────────────────────────────────────────────
# One job at a time: the pipeline loads a model and runs CPU inference over every frame,
# so running several concurrently would thrash. (Frames are streamed in batches now, so
# clip length no longer blows up memory — see get_object_tracks_from_video.) Jobs live
# in memory (dev tool), but the
# queue is bounded and each job carries an ETA so the UI can show honest progress.
MAX_ACTIVE_JOBS = 4                 # queued + processing; further uploads get a 429
_DONE_TTL = 3600                    # keep finished jobs this long (s) for status polls
_DEFAULT_SECONDS_PER_FRAME = 0.25   # seed estimate until real timings calibrate it

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1)
_seq = itertools.count()            # submission order, for queue-position reporting

_rate_path = os.path.join(cfg.paths.stub_dir, "processing_rate.json")
_rate = {"spf": _DEFAULT_SECONDS_PER_FRAME, "n": 0}


def _load_rate() -> None:
    """Seed the per-frame processing rate from a prior run, if one was saved."""
    try:
        with open(_rate_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if float(saved.get("spf", 0)) > 0:
            _rate["spf"] = float(saved["spf"])
            _rate["n"] = int(saved.get("n", 0))
    except Exception:
        pass


def _record_rate(seconds: float, frames: int) -> None:
    """Fold a finished job's measured speed into a persisted moving average, so the
    ETA gets more accurate (and survives restarts) the more videos we process."""
    if frames <= 0 or seconds <= 0:
        return
    measured = seconds / frames
    with _jobs_lock:
        # First real sample replaces the seed outright; later ones blend in gently.
        _rate["spf"] = measured if _rate["n"] == 0 else 0.3 * measured + 0.7 * _rate["spf"]
        _rate["n"] += 1
        snapshot = dict(_rate)
    try:
        os.makedirs(os.path.dirname(_rate_path) or ".", exist_ok=True)
        with open(_rate_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f)
    except Exception:
        pass


def _frame_count(path: str) -> int:
    """Quick frame-count read (metadata only) for estimating processing time."""
    try:
        import cv2  # local import keeps server startup free of the heavy cv2 import
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n if n > 0 else 0
    except Exception:
        return 0


_load_rate()


def _set_job(job_id: str, **fields) -> None:
    with _jobs_lock:
        _jobs.setdefault(job_id, {"job_id": job_id}).update(fields)


def _active_jobs() -> list[dict]:
    """Jobs not yet finished. Caller must hold _jobs_lock."""
    return [j for j in _jobs.values() if j.get("status") in ("queued", "processing")]


def _purge_old_jobs() -> None:
    """Drop finished jobs past their TTL so the map can't grow unbounded. Caller
    must hold _jobs_lock."""
    now = time.time()
    stale = [
        jid for jid, j in _jobs.items()
        if j.get("status") in ("done", "error") and now - j.get("finished_at", now) > _DONE_TTL
    ]
    for jid in stale:
        _jobs.pop(jid, None)


def _describe(job: dict) -> dict:
    """A copy of `job` annotated with live queue position + ETA (seconds to this job
    finishing). Caller must hold _jobs_lock."""
    out = {k: v for k, v in job.items() if k != "seq"}
    if job.get("status") not in ("queued", "processing"):
        out["position"] = 0
        out["eta_seconds"] = None
        return out

    now = time.time()

    def remaining(j: dict) -> float:
        est = j.get("est_total") or 0.0
        if j.get("status") == "processing" and j.get("started_at"):
            return max(0.0, est - (now - j["started_at"]))
        return est

    seq = job.get("seq", 0)
    ahead = [j for j in _active_jobs() if j.get("seq", 0) < seq]
    out["position"] = len(ahead)
    eta = sum(remaining(j) for j in ahead) + remaining(job)
    out["eta_seconds"] = round(eta, 1) if (job.get("est_total") or 0) > 0 else None
    return out


def _safe_name(filename: str) -> str:
    """A filesystem-safe basename (no path traversal, no odd characters)."""
    base = os.path.basename(filename or "")
    return re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._") or ""


def _process(job_id: str, video_filename: str) -> None:
    """Background worker: run the overlay pipeline for an uploaded video."""
    start = time.time()
    with _jobs_lock:
        frames = _jobs.get(job_id, {}).get("frames", 0)
    try:
        _set_job(job_id, status="processing", stage="Preparing…", started_at=time.time())
        from tracks_to_json import build_tracks_json  # heavy imports, kept lazy

        job_cfg = Config.load(video=video_filename)
        build_tracks_json(job_cfg, progress=lambda s: _set_job(job_id, stage=s))
        _record_rate(time.time() - start, frames)  # calibrate future ETAs
        _set_job(
            job_id,
            status="done",
            stage="Done",
            finished_at=time.time(),
            result={
                "video": job_cfg.video,
                "video_url": job_cfg.video_url,
                "tracks_url": job_cfg.tracks_url,
            },
        )
    # Catch SystemExit too: build_tracks_json raises it for an unopenable video, and a
    # malformed upload must not wedge the single worker by leaving the job "processing".
    except (Exception, SystemExit) as exc:
        msg = str(exc) or "Processing failed"
        _set_job(job_id, status="error", stage="Failed", error=msg, finished_at=time.time())


@app.get("/")
def index() -> FileResponse:
    return FileResponse(f"{cfg.paths.static_dir}/index.html")


@app.get("/api/manifest")
def manifest() -> dict:
    """Tell the frontend which video + tracks file to load for the configured clip."""
    return {
        "video": cfg.video,
        "video_url": cfg.video_url,
        "tracks_url": cfg.tracks_url,
    }


@app.post("/api/upload")
def upload(file: UploadFile = File(...)) -> dict:
    """Save an uploaded video and queue pipeline processing; return a job id.

    Deliberately a *sync* handler so the blocking file write runs in FastAPI's
    threadpool instead of on the event loop — otherwise a large upload would freeze
    status polls and page loads for everyone while it copied.
    """
    name = _safe_name(file.filename)
    if not name:
        raise HTTPException(status_code=400, detail="Invalid or empty filename.")

    with _jobs_lock:
        _purge_old_jobs()
        active = len(_active_jobs())
    if active >= MAX_ACTIVE_JOBS:
        raise HTTPException(
            status_code=429,
            detail=f"Server busy — {active} videos already in the queue. Try again shortly.",
        )

    os.makedirs(cfg.paths.input_dir, exist_ok=True)
    dest = os.path.join(cfg.paths.input_dir, name)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)

    frames = _frame_count(dest)
    est_total = round(frames * _rate["spf"], 1) if frames > 0 else 0
    job_id = uuid.uuid4().hex[:12]
    _set_job(
        job_id,
        status="queued",
        stage="Queued…",
        video=name,
        frames=frames,
        est_total=est_total,
        seq=next(_seq),
        enqueued_at=time.time(),
    )
    _executor.submit(_process, job_id, name)
    return {"job_id": job_id, "video": name}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job id.")
        return _describe(job)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)
