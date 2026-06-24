// Draw tracked objects from tracks.json as ellipses on a canvas layered over the playing
// video. Boxes are stored in native video pixels; we size the canvas to the native
// resolution so coordinates are used as-is and CSS scales the canvas to fit.
//
// Interaction:
//   q  cycle through players one at a time, showing only that player's ellipse
//   d  show ellipses for all objects again

const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const clipText = document.getElementById("clipText");
const clipDot = document.getElementById("clipDot");
const btnAll = document.getElementById("btnAll");
const btnSolo = document.getElementById("btnSolo");
const btnPrev = document.getElementById("btnPrev");
const btnNext = document.getElementById("btnNext");
const cycleRow = document.getElementById("cycleRow");
const soloLabel = document.getElementById("soloLabel");
const fileInput = document.getElementById("fileInput");
const fileName = document.getElementById("fileName");
const btnUpload = document.getElementById("btnUpload");
const jobEl = document.getElementById("job");
const jobStage = document.getElementById("jobStage");
const jobEta = document.getElementById("jobEta");

let data = null;

// Drawing mode: "all" shows every object, "solo" shows a single cycled player.
let mode = "all";
let soloId = null; // track id of the player shown in "solo" mode
let soloTrail = []; // feet positions {x,y,t} of the soloed player (oldest -> newest)
const TRAIL_LEN = 250; // hard cap on points (safety bound)
const TRAIL_SECONDS = 1; // age after which a point is removed from the start of the trail

const COLORS = {
  player: "#ff2d55",
  referee: "#ffd60a",
  ball: "#00e5ff",
};

const DEG = Math.PI / 180;

// Run a drawing callback with a neon glow, then reset shadow state.
function withGlow(color, blur, fn) {
  ctx.save();
  ctx.shadowColor = color;
  ctx.shadowBlur = blur;
  fn();
  ctx.restore();
}

// Adopt a tracks payload as the active clip: reset view state and refresh the badge.
function applyClip(d) {
  data = d;
  mode = "all";
  soloId = null;
  soloTrail = [];
  clipDot.classList.remove("is-error");
  clipDot.classList.add("is-live");
  clipText.textContent = `${d.video} · ${d.width}×${d.height} · ${d.fps.toFixed(0)} fps · ${d.frames.length} frames`;
  updateStatus();
}

// Point the <video> at a clip and load its tracks JSON.
function loadClip(videoUrl, tracksUrl) {
  return fetch(tracksUrl)
    .then((r) => {
      if (!r.ok) throw new Error(`tracks ${r.status}`);
      return r.json();
    })
    .then((d) => {
      video.src = videoUrl;
      video.load();
      applyClip(d);
    });
}

// Ask the server which clip is configured and load it. Keeps the page free of any
// hardcoded video/tracks paths.
fetch("/api/manifest")
  .then((r) => {
    if (!r.ok) throw new Error(`manifest ${r.status}`);
    return r.json();
  })
  .then((m) => loadClip(m.video_url, m.tracks_url))
  .catch((err) => {
    clipDot.classList.add("is-error");
    clipText.textContent = "Not loaded";
    statusEl.textContent = `Failed to load overlay: ${err.message}. Run tracks_to_json.py first.`;
  });

video.addEventListener("loadedmetadata", () => {
  // Match the drawing surface to native pixels; CSS handles display scaling.
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
});

function updateStatus() {
  if (!data) return;
  const solo = mode === "solo" && soloId != null;
  btnAll.classList.toggle("is-active", !solo);
  btnSolo.classList.toggle("is-active", solo);
  cycleRow.hidden = !solo;
  if (solo) {
    soloLabel.textContent = `Player #${soloId}`;
    statusEl.textContent = "Tracking one player; the highlight follows them across id switches.";
  } else {
    statusEl.textContent = "Showing every tracked player, referee, and the ball.";
  }
}

// Player track ids visible in a given frame, sorted, for cycling with `q`.
function playerIdsInFrame(boxes) {
  return boxes
    .filter((o) => o.cls === "player" && o.id != null)
    .map((o) => o.id)
    .sort((a, b) => a - b);
}

function currentFrameBoxes() {
  if (!data) return [];
  const idx = Math.min(
    data.frames.length - 1,
    Math.floor(video.currentTime * data.fps)
  );
  return data.frames[idx] || [];
}

// Feet point (bottom-center of the bbox) — the ellipse anchor, used for spatial matching.
function feetOf(obj) {
  const [x1, , x2, y2] = obj.bbox;
  return { x: (x1 + x2) / 2, y: y2, w: x2 - x1 };
}

// Draw an object's base marker: a glowing arc ellipse for people, a pointer for the ball.
function drawObject(obj, scale, colorOverride) {
  if (obj.cls === "ball") {
    drawBallMarker(obj, scale);
    return;
  }
  const [x1, , x2, y2] = obj.bbox;
  const xCenter = (x1 + x2) / 2;
  const width = x2 - x1;
  const color = colorOverride || COLORS[obj.cls] || "#39ff14";

  // Faint ground tint inside the ellipse for a sense of "spotlight".
  ctx.save();
  ctx.globalAlpha = 0.12;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.ellipse(xCenter, y2, width, 0.35 * width, 0, 0, 2 * Math.PI);
  ctx.fill();
  ctx.restore();

  // The open arc (port of Tracker.draw_elipse) with a neon glow.
  withGlow(color, 8 * scale, () => {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.ellipse(xCenter, y2, width, 0.35 * width, 0, -45 * DEG, 235 * DEG);
    ctx.stroke();
  });
}

// A downward pointer that bobs gently above the ball, plus a small highlight ring.
function drawBallMarker(obj, scale) {
  const [x1, y1, x2, y2] = obj.bbox;
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;
  const r = Math.max(6 * scale, (x2 - x1) * 0.7);
  const size = 9 * scale;
  const bob = Math.sin(performance.now() / 200) * 3 * scale;
  const tipY = y1 - 5 * scale + bob;

  withGlow(COLORS.ball, 10 * scale, () => {
    // highlight ring on the ball
    ctx.strokeStyle = COLORS.ball;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, 2 * Math.PI);
    ctx.stroke();
    // pointer triangle aiming down at the ball
    ctx.fillStyle = COLORS.ball;
    ctx.beginPath();
    ctx.moveTo(cx, tipY + size);
    ctx.lineTo(cx - size * 0.75, tipY);
    ctx.lineTo(cx + size * 0.75, tipY);
    ctx.closePath();
    ctx.fill();
  });
}

// A rounded-pill label with the player's name (jersey number/roster), floating above
// their head. Falls back to the number, then the raw track id, when OCR is unsure.
function drawNameplate(obj, scale) {
  const [x1, y1, x2] = obj.bbox;
  const cx = (x1 + x2) / 2;
  const text = obj.name || (obj.number ? `#${obj.number}` : `PLAYER ${obj.id}`);
  ctx.save();
  ctx.font = `600 ${Math.round(13 * scale)}px system-ui, sans-serif`;
  const padX = 9 * scale;
  const h = 22 * scale;
  const w = ctx.measureText(text).width + padX * 2;
  const x = cx - w / 2;
  const y = y1 - h - 8 * scale;
  ctx.fillStyle = "rgba(10,10,14,0.72)";
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, h / 2);
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1.5 * scale);
  ctx.strokeStyle = COLORS.player;
  ctx.stroke();
  ctx.fillStyle = "#fff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, cx, y + h / 2 + 0.5 * scale);
  ctx.restore();
}

// Append a feet point to the soloed player's trail, capped at TRAIL_LEN.
function pushTrail(pos) {
  // Stamp each point with the video time so the tail can expire by age.
  soloTrail.push({ x: pos.x, y: pos.y, t: video.currentTime });
  if (soloTrail.length > TRAIL_LEN) soloTrail.shift();
}

// Drop points older than TRAIL_SECONDS so the trail erodes from its start over time.
function pruneTrail() {
  const now = video.currentTime;
  while (soloTrail.length && now - soloTrail[0].t > TRAIL_SECONDS) {
    soloTrail.shift();
  }
}

// Where the soloed player is expected this frame: extrapolate from the last two trail
// points (constant velocity). Falls back to the last known point when we can't.
function predictedSoloPos() {
  const n = soloTrail.length;
  if (n === 0) return null;
  if (n === 1) return soloTrail[0];
  const last = soloTrail[n - 1];
  const prev = soloTrail[n - 2];
  return { x: last.x + (last.x - prev.x), y: last.y + (last.y - prev.y) };
}

// Fading polyline through the trail, drawn under the ellipse so the followed player is
// easy to track by eye.
// A dashed ring around the bottom ellipse whose dashes march around the perimeter,
// giving a "spinning" highlight on the currently isolated player.
// Two concentric white dashed rings around the ellipse that spin in opposite directions.
// Equal dash/gap keeps the spacing consistent around each ring.
function drawSpinRing(obj, scale) {
  const [x1, , x2, y2] = obj.bbox;
  const xCenter = (x1 + x2) / 2;
  const width = x2 - x1;
  const t = performance.now();

  ctx.save();
  ctx.strokeStyle = "#ffffff";
  ctx.shadowColor = "#ffffff";
  ctx.shadowBlur = 8 * scale;
  ctx.lineWidth = Math.max(1.2, 2 * scale);
  ctx.setLineDash([10 * scale, 10 * scale]); // equal dash & gap = even spacing

  // Inner ring spins one way...
  ctx.lineDashOffset = -(t / 30);
  ctx.beginPath();
  ctx.ellipse(xCenter, y2, width * 1.15, 0.35 * width * 1.15, 0, 0, 2 * Math.PI);
  ctx.stroke();

  // ...outer ring spins the other way.
  ctx.lineDashOffset = t / 30;
  ctx.beginPath();
  ctx.ellipse(xCenter, y2, width * 1.38, 0.35 * width * 1.38, 0, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.restore();
}

function drawFrame(boxes) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // Scale line width with resolution so it looks consistent on any video.
  const scale = canvas.width / 1280;
  ctx.lineWidth = Math.max(1.5, 2 * scale);

  if (mode === "solo" && soloId != null) {
    let target = boxes.find((o) => o.cls === "player" && o.id === soloId);

    // ByteTrack sometimes hands the same player a new id after an occlusion. If our id
    // vanished, predict where the player should be (from the trail's velocity) and adopt
    // the nearest player to that prediction so the highlight sticks across id switches.
    if (!target) {
      const predicted = predictedSoloPos();
      if (predicted) {
        let best = null;
        let bestDist = Infinity;
        for (const o of boxes) {
          if (o.cls !== "player") continue;
          const f = feetOf(o);
          const d = Math.hypot(f.x - predicted.x, f.y - predicted.y);
          if (d < bestDist) {
            bestDist = d;
            best = o;
          }
        }
        // Only adopt if it's a plausible continuation (within ~3 player-widths).
        if (best && bestDist <= 3 * feetOf(best).w) {
          soloId = best.id;
          target = best;
          updateStatus();
        }
      }
    }

    if (target) {
      // Keep a short position history (no longer drawn) so re-acquisition can predict
      // where the player went when ByteTrack hands them a new id.
      pushTrail(feetOf(target));
      pruneTrail();
      drawObject(target, scale, "#ffffff");
      drawSpinRing(target, scale);
      drawNameplate(target, scale);
    }
  } else {
    for (const obj of boxes) drawObject(obj, scale);
  }
}

function render() {
  if (data) {
    const idx = Math.min(
      data.frames.length - 1,
      Math.floor(video.currentTime * data.fps)
    );
    drawFrame(data.frames[idx] || []);
  }
  scheduleNext();
}

// requestVideoFrameCallback gives frame-accurate sync; fall back to rAF otherwise.
function scheduleNext() {
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    video.requestVideoFrameCallback(render);
  } else {
    requestAnimationFrame(render);
  }
}

// Switch back to showing everything.
function showAll() {
  mode = "all";
  updateStatus();
}

// Enter/advance solo mode. dir +1 = next player id, -1 = previous, cycling through the
// players visible in the *current* frame so every step is visible on screen.
function cycleSolo(dir = 1) {
  const boxes = currentFrameBoxes();
  const ids = playerIdsInFrame(boxes);
  if (!ids.length) return;
  if (mode === "solo" && soloId != null) {
    if (dir >= 0) {
      const next = ids.find((id) => id > soloId);
      soloId = next != null ? next : ids[0]; // wrap to the lowest id
    } else {
      const prev = ids.filter((id) => id < soloId).pop();
      soloId = prev != null ? prev : ids[ids.length - 1]; // wrap to the highest id
    }
  } else {
    mode = "solo";
    soloId = ids[0];
  }
  // Reset the trail and seed it from the freshly picked player so neither the drawn
  // trail nor re-acquisition carries over from the previous selection.
  const picked = boxes.find((o) => o.cls === "player" && o.id === soloId);
  soloTrail = picked ? [feetOf(picked)] : [];
  updateStatus();
}

document.addEventListener("keydown", (e) => {
  const key = e.key.toLowerCase();
  if (key === "d") showAll();
  else if (key === "q") cycleSolo(1);
});

// Panel controls mirror the keyboard. blur() so a following Space doesn't re-trigger
// the focused button instead of toggling video playback.
btnAll.addEventListener("click", (e) => { showAll(); e.currentTarget.blur(); });
btnSolo.addEventListener("click", (e) => { cycleSolo(1); e.currentTarget.blur(); });
btnNext.addEventListener("click", (e) => { cycleSolo(1); e.currentTarget.blur(); });
btnPrev.addEventListener("click", (e) => { cycleSolo(-1); e.currentTarget.blur(); });

// ── Upload a video and process it on the server ───────────────────────────────────
let pollTimer = null;

function setJob(text, isError) {
  jobEl.hidden = false;
  jobEl.classList.toggle("is-error", !!isError);
  jobStage.textContent = text;
}

// Secondary line under the stage: queue position + estimated time remaining.
function setJobMeta(text) {
  jobEta.textContent = text || "";
}

// Render seconds as a compact "~Nm Ss" / "~Ns" estimate.
function fmtEta(secs) {
  if (secs == null || !isFinite(secs) || secs < 0) return "";
  const s = Math.round(secs);
  if (s < 60) return `~${s}s remaining`;
  const m = Math.floor(s / 60);
  return `~${m}m ${String(s % 60).padStart(2, "0")}s remaining`;
}

function jobFailed(message) {
  clearInterval(pollTimer);
  setJob(`Error: ${message}`, true);
  setJobMeta("");
  btnUpload.disabled = false;
}

fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  fileName.textContent = f ? f.name : "Choose a video…";
  fileName.classList.toggle("has-file", !!f);
  btnUpload.disabled = !f;
});

btnUpload.addEventListener("click", () => {
  const f = fileInput.files[0];
  if (!f) return;
  btnUpload.disabled = true;
  setJob("Uploading…", false);
  setJobMeta("");

  const form = new FormData();
  form.append("file", f);
  fetch("/api/upload", { method: "POST", body: form })
    .then((r) => r.json().then((j) => {
      if (!r.ok) throw new Error(j.detail || `upload ${r.status}`);
      return j;
    }))
    .then((j) => pollJob(j.job_id))
    .catch((err) => jobFailed(err.message));
});

// Poll job status until it finishes, then load the produced clip.
function pollJob(jobId) {
  clearInterval(pollTimer);
  pollTimer = setInterval(() => {
    fetch(`/api/jobs/${jobId}`)
      .then((r) => {
        if (!r.ok) throw new Error(`job ${r.status}`);
        return r.json();
      })
      .then((job) => {
        if (job.status === "error") return jobFailed(job.error || "Processing failed");
        setJob(job.stage || "Working…", false);
        // Build a clean "N ahead · ~Mm Ss remaining" estimate line.
        const meta = [];
        if (job.position > 0) meta.push(`${job.position} ahead in queue`);
        const eta = fmtEta(job.eta_seconds);
        if (eta) meta.push(eta);
        setJobMeta(meta.join(" · "));
        if (job.status === "done") {
          clearInterval(pollTimer);
          setJob("Loading clip…", false);
          setJobMeta("");
          loadClip(job.result.video_url, job.result.tracks_url)
            .then(() => {
              jobEl.hidden = true;
              btnUpload.disabled = false;
            })
            .catch((err) => jobFailed(err.message));
        }
      })
      .catch((err) => jobFailed(err.message));
  }, 1500);
}

scheduleNext();
