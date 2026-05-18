from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import miniaudio
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_SUFFIXES = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "40"))
FFT_BARS = 32
FPS = 20

app = FastAPI(title="TermAoke AI Music Player", version="1.0.0")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


class LyricLine(BaseModel):
    time: float = Field(ge=0)
    text: str


@dataclass(slots=True)
class TrackSession:
    id: str
    title: str
    filename: str
    path: Path
    duration: float
    bpm: float
    mood: str
    palette: list[str]
    lrc: str
    lyrics: list[LyricLine]
    frames: list[dict[str, Any]] = field(default_factory=list)
    instrumental: bool = False
    error: str | None = None


TRACKS: dict[str, TrackSession] = {}


HTML = r"""
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TermAoke AI Music Player</title>
  <style>
    :root {
      --bg: #050510;
      --surface: rgba(255,255,255,.08);
      --primary: #ff3bd4;
      --secondary: #13f1fc;
      --accent: #fff04d;
      --text: #f8fbff;
      --muted: rgba(248,251,255,.7);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; min-height: 100vh; color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background:
        radial-gradient(circle at 20% 15%, color-mix(in srgb, var(--primary) 40%, transparent), transparent 30%),
        radial-gradient(circle at 80% 10%, color-mix(in srgb, var(--secondary) 35%, transparent), transparent 35%),
        linear-gradient(145deg, var(--bg), #020208 65%);
      overflow-x: hidden;
    }
    .wrap { width: min(1100px, 94vw); margin: 0 auto; padding: 32px 0 48px; }
    header { display:flex; justify-content:space-between; align-items:center; gap:16px; margin-bottom:28px; }
    h1 { margin:0; font-size: clamp(2rem, 6vw, 4.5rem); letter-spacing:-.08em; line-height:.9; }
    .badge { border:1px solid color-mix(in srgb, var(--secondary) 60%, white); color:var(--secondary); padding:8px 12px; border-radius:999px; font-weight:800; background:rgba(0,0,0,.28); }
    .panel { background: linear-gradient(180deg, rgba(255,255,255,.12), rgba(255,255,255,.05)); border:1px solid rgba(255,255,255,.16); border-radius:28px; box-shadow: 0 24px 80px rgba(0,0,0,.35); backdrop-filter: blur(18px); }
    .uploader { padding: 24px; display:grid; gap:16px; }
    .drop { border:2px dashed color-mix(in srgb, var(--primary) 70%, white); border-radius:22px; padding:28px; text-align:center; background:rgba(0,0,0,.22); cursor:pointer; transition:.2s transform, .2s border-color; }
    .drop:hover, .drop.drag { transform: translateY(-2px); border-color: var(--accent); }
    .drop strong { display:block; font-size:1.25rem; margin-bottom:8px; }
    input[type=file] { display:none; }
    button { border:0; color:#03030b; font-weight:900; border-radius:16px; padding:14px 18px; cursor:pointer; background:linear-gradient(90deg, var(--primary), var(--secondary), var(--accent)); box-shadow: 0 12px 40px color-mix(in srgb, var(--primary) 35%, transparent); }
    button:disabled { opacity:.55; cursor:not-allowed; }
    .player { margin-top:22px; padding:22px; display:none; grid-template-columns: 1.2fr .8fr; gap:22px; }
    .player.active { display:grid; }
    .stage { min-height:460px; display:flex; flex-direction:column; gap:18px; }
    .meta { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; }
    .meta h2 { margin:0; font-size: clamp(1.5rem, 3vw, 2.4rem); }
    .mood { color:var(--accent); font-weight:900; text-transform:uppercase; letter-spacing:.1em; font-size:.8rem; }
    canvas { width:100%; height:260px; border-radius:22px; background:rgba(0,0,0,.32); border:1px solid rgba(255,255,255,.12); }
    audio { width:100%; accent-color: var(--primary); }
    .progress { height:10px; background:rgba(255,255,255,.14); border-radius:999px; overflow:hidden; }
    .bar { width:0%; height:100%; background:linear-gradient(90deg, var(--primary), var(--secondary), var(--accent)); transition: width .08s linear; }
    .lyrics { position:relative; height:460px; overflow:hidden; padding:28px; background:rgba(0,0,0,.24); border-radius:24px; border:1px solid rgba(255,255,255,.12); }
    .lyrics-list { transition: transform .35s ease; }
    .line { min-height:54px; display:flex; align-items:center; font-size:1.05rem; color:var(--muted); opacity:.48; transform:scale(.96); transition:.25s; font-weight:800; }
    .line.active { color:var(--text); opacity:1; transform:scale(1.04); text-shadow:0 0 18px var(--primary); }
    .line.past { opacity:.30; }
    .status { min-height:24px; color:var(--muted); font-weight:700; }
    .palette { display:flex; gap:8px; flex-wrap:wrap; }
    .swatch { width:32px; height:32px; border-radius:50%; border:2px solid rgba(255,255,255,.5); }
    @media (max-width: 820px) { .player.active { grid-template-columns: 1fr; } header { align-items:flex-start; flex-direction:column; } .lyrics { height:360px; } }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div><h1>TermAoke</h1><p>Reproductor musical inteligente con Gemini, WebSockets y visualizador FFT.</p></div>
      <span class="badge">AI + DSP</span>
    </header>

    <section class="panel uploader">
      <label id="drop" class="drop" for="fileInput">
        <strong>Sube tu MP3/WAV</strong>
        <span>Gemini genera letras LRC con emojis y el backend envía el ecualizador en tiempo real.</span>
      </label>
      <input id="fileInput" type="file" accept="audio/*" />
      <button id="uploadBtn" disabled>Procesar canción</button>
      <div id="status" class="status">Selecciona un archivo para comenzar.</div>
    </section>

    <section id="player" class="panel player">
      <div class="stage">
        <div class="meta">
          <div><h2 id="title">Canción</h2><div id="mood" class="mood">Mood</div></div>
          <div id="palette" class="palette"></div>
        </div>
        <canvas id="viz" width="1000" height="320"></canvas>
        <div class="progress"><div id="progressBar" class="bar"></div></div>
        <audio id="audio" controls playsinline></audio>
      </div>
      <aside class="lyrics"><div id="lyricsList" class="lyrics-list"></div></aside>
    </section>
  </div>
<script>
const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const statusEl = document.getElementById('status');
const drop = document.getElementById('drop');
const player = document.getElementById('player');
const audio = document.getElementById('audio');
const titleEl = document.getElementById('title');
const moodEl = document.getElementById('mood');
const paletteEl = document.getElementById('palette');
const lyricsList = document.getElementById('lyricsList');
const progressBar = document.getElementById('progressBar');
const canvas = document.getElementById('viz');
const ctx = canvas.getContext('2d');
let selectedFile, ws, lyrics = [], latestBars = Array(32).fill(0), activeIndex = -1;

fileInput.addEventListener('change', () => { selectedFile = fileInput.files[0]; uploadBtn.disabled = !selectedFile; });
['dragenter','dragover'].forEach(evt => drop.addEventListener(evt, e => { e.preventDefault(); drop.classList.add('drag'); }));
['dragleave','drop'].forEach(evt => drop.addEventListener(evt, e => { e.preventDefault(); drop.classList.remove('drag'); }));
drop.addEventListener('drop', e => { selectedFile = e.dataTransfer.files[0]; fileInput.files = e.dataTransfer.files; uploadBtn.disabled = !selectedFile; });

uploadBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  uploadBtn.disabled = true;
  statusEl.textContent = 'Subiendo y analizando audio...';
  const form = new FormData();
  form.append('file', selectedFile);
  try {
    const res = await fetch('/api/upload', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Error procesando audio');
    bootPlayer(data);
  } catch (err) {
    statusEl.textContent = 'Error: ' + err.message;
  } finally { uploadBtn.disabled = false; }
});

function bootPlayer(data) {
  player.classList.add('active');
  titleEl.textContent = data.title;
  moodEl.textContent = `${data.mood} · ${Math.round(data.bpm)} BPM${data.instrumental ? ' · Modo Instrumental' : ''}`;
  statusEl.textContent = data.instrumental ? 'Modo Instrumental activo: visualizador listo.' : 'Letras generadas: presiona play.';
  audio.src = data.audio_url;
  lyrics = data.lyrics || [];
  renderLyrics();
  applyPalette(data.palette);
  connectSocket(data.id);
}
function applyPalette(palette) {
  const p = [...palette, '#050510', '#ff3bd4', '#13f1fc', '#fff04d'];
  document.documentElement.style.setProperty('--bg', p[0]);
  document.documentElement.style.setProperty('--primary', p[1]);
  document.documentElement.style.setProperty('--secondary', p[2]);
  document.documentElement.style.setProperty('--accent', p[3]);
  paletteEl.innerHTML = p.slice(0,5).map(c => `<span class="swatch" style="background:${c}"></span>`).join('');
}
function renderLyrics() {
  lyricsList.innerHTML = lyrics.map((line, i) => `<div class="line" data-i="${i}">${line.text}</div>`).join('') || '<div class="line active">Visual instrumental listo ✨</div>';
}
function connectSocket(id) {
  if (ws) ws.close();
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/${id}`);
  ws.onmessage = e => {
    const msg = JSON.parse(e.data);
    if (msg.type === 'frame') {
      latestBars = msg.bars;
      progressBar.style.width = `${Math.min(100, msg.progress * 100)}%`;
      setActiveLyric(msg.lyric_index);
    }
  };
}
function send(type) { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type, time: audio.currentTime })); }
audio.addEventListener('play', () => send('start'));
audio.addEventListener('pause', () => send('pause'));
audio.addEventListener('seeked', () => send(audio.paused ? 'seek' : 'start'));
audio.addEventListener('timeupdate', () => { progressBar.style.width = `${(audio.currentTime / (audio.duration || 1)) * 100}%`; });
function setActiveLyric(i) {
  if (i === activeIndex) return;
  activeIndex = i;
  document.querySelectorAll('.line').forEach((el, idx) => {
    el.classList.toggle('active', idx === i);
    el.classList.toggle('past', idx < i);
  });
  lyricsList.style.transform = `translateY(${Math.max(0, 170 - i * 54)}px)`;
}
function draw() {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const grad = ctx.createLinearGradient(0, 0, w, h);
  grad.addColorStop(0, getComputedStyle(document.documentElement).getPropertyValue('--primary'));
  grad.addColorStop(.55, getComputedStyle(document.documentElement).getPropertyValue('--secondary'));
  grad.addColorStop(1, getComputedStyle(document.documentElement).getPropertyValue('--accent'));
  const gap = 8, bw = (w - gap * (latestBars.length + 1)) / latestBars.length;
  latestBars.forEach((v, i) => {
    const bh = Math.max(8, v * (h - 36));
    const x = gap + i * (bw + gap), y = h - bh - 16;
    ctx.fillStyle = grad;
    roundRect(ctx, x, y, bw, bh, 8); ctx.fill();
    ctx.globalAlpha = .28; roundRect(ctx, x, h - 10, bw, 6, 3); ctx.fill(); ctx.globalAlpha = 1;
  });
  requestAnimationFrame(draw);
}
function roundRect(c, x, y, w, h, r) { c.beginPath(); c.roundRect(x, y, w, h, r); }
draw();
</script>
</body>
</html>
"""


def clean_song_title(filename: str) -> str:
    name = Path(filename).stem.replace("_", " ").replace("-", " ")
    noise = r"\b(official\s*(video|audio|music\s*video)?|lyrics?|lyric\s*video|HD|4K|visualizer|remaster(ed)?|video\s*oficial)\b"
    name = re.sub(noise, " ", name, flags=re.IGNORECASE)
    name = re.sub(r"\s*[\[(].*?(official|lyrics?|video|audio|hd|4k).*?[\])]\s*", " ", name, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", name).strip().title() or "Canción sin título"


def safe_upload_name(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename).stem).strip("._") or "audio"
    return f"{uuid.uuid4().hex}_{stem}{suffix}"


def decode_audio(path: Path) -> tuple[np.ndarray, int]:
    decoded = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1)
    samples = np.asarray(decoded.samples, dtype=np.float32)
    if samples.size == 0:
        raise ValueError("El archivo no contiene muestras de audio decodificables.")
    peak = float(np.max(np.abs(samples))) or 1.0
    return samples / peak, int(decoded.sample_rate)


def estimate_bpm(samples: np.ndarray, sample_rate: int) -> float:
    hop = 512
    frame = 2048
    if samples.size < frame * 4:
        return 90.0
    energies = np.array([np.mean(samples[i:i + frame] ** 2) for i in range(0, len(samples) - frame, hop)])
    novelty = np.maximum(0, np.diff(energies, prepend=energies[0]))
    if not np.any(novelty):
        return 80.0
    novelty -= novelty.mean()
    corr = np.correlate(novelty, novelty, mode="full")[len(novelty) - 1:]
    min_bpm, max_bpm = 60, 180
    min_lag = max(1, int((60 / max_bpm) * sample_rate / hop))
    max_lag = min(len(corr) - 1, int((60 / min_bpm) * sample_rate / hop))
    if max_lag <= min_lag:
        return 100.0
    lag = int(np.argmax(corr[min_lag:max_lag]) + min_lag)
    return float(np.clip(60 * sample_rate / (lag * hop), 60, 180))


def rhythm_palette(bpm: float, centroid: float) -> tuple[str, list[str]]:
    if bpm >= 130 or centroid > 2800:
        return "Energético", ["#07020f", "#ff2fb3", "#10f3ff", "#fff04d", "#39ff88"]
    if bpm <= 82:
        return "Melancólico", ["#08111f", "#5b8cff", "#b46dff", "#d9f6ff", "#172554"]
    return "Groove nocturno", ["#050510", "#f72585", "#4cc9f0", "#fee440", "#00f5d4"]


def build_fft_frames(samples: np.ndarray, sample_rate: int, bars: int = FFT_BARS, fps: int = FPS) -> tuple[list[dict[str, Any]], float]:
    window = 2048
    hop = max(1, int(sample_rate / fps))
    freqs = np.fft.rfftfreq(window, d=1 / sample_rate)
    edges = np.geomspace(30, min(sample_rate / 2, 16000), bars + 1)
    frames: list[dict[str, Any]] = []
    centroids: list[float] = []
    hann = np.hanning(window).astype(np.float32)
    for start in range(0, max(1, len(samples) - window), hop):
        chunk = samples[start:start + window]
        if chunk.size < window:
            chunk = np.pad(chunk, (0, window - chunk.size))
        spectrum = np.abs(np.fft.rfft(chunk * hann))
        total = spectrum.sum() or 1.0
        centroids.append(float((freqs * spectrum).sum() / total))
        values = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (freqs >= lo) & (freqs < hi)
            values.append(float(np.mean(spectrum[mask])) if np.any(mask) else 0.0)
        arr = np.log1p(np.array(values))
        arr = arr / (np.max(arr) or 1.0)
        frames.append({"t": start / sample_rate, "bars": np.round(arr, 3).tolist()})
    return frames, float(np.mean(centroids) if centroids else 1200.0)


def parse_lrc(lrc: str) -> list[LyricLine]:
    lines: list[LyricLine] = []
    for raw in lrc.splitlines():
        match = re.match(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,2}))?\]\s*(.+)", raw.strip())
        if not match:
            continue
        minutes, seconds, hundredths, text = match.groups()
        timestamp = int(minutes) * 60 + int(seconds) + (int((hundredths or "0").ljust(2, "0")[:2]) / 100)
        lines.append(LyricLine(time=timestamp, text=text.strip()))
    return sorted(lines, key=lambda item: item.time)


def fallback_lrc(title: str, duration: float, bpm: float) -> str:
    step = max(4.0, min(8.0, 60 / max(bpm, 60) * 8))
    phrases = [
        f"{title} respira en luces de neón ✨",
        "El ritmo dibuja colores en la habitación 🌈",
        "Cada golpe enciende otra barra del corazón 💓",
        "Déjate llevar por la frecuencia y el pulso 🎧",
    ]
    output = []
    t = 0.0
    idx = 0
    while t < max(duration, step):
        output.append(f"[{int(t//60):02d}:{int(t%60):02d}.{int((t%1)*100):02d}] {phrases[idx % len(phrases)]}")
        t += step
        idx += 1
    return "\n".join(output)


def extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start:end + 1]
    return json.loads(cleaned)


async def gemini_metadata(path: Path, title: str) -> tuple[str, str, list[str]]:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY no está configurada.")

    def _call() -> dict[str, Any]:
        client = genai.Client(api_key=api_key)
        uploaded = client.files.upload(file=str(path))
        for _ in range(30):
            info = client.files.get(name=uploaded.name)
            state = getattr(getattr(info, "state", None), "name", getattr(info, "state", ""))
            if str(state).upper().endswith("ACTIVE"):
                break
            if str(state).upper().endswith("FAILED"):
                raise RuntimeError("Gemini no pudo activar el archivo de audio.")
            time.sleep(2)
        prompt = f"""
Analiza el audio titulado "{title}". Responde solo JSON estricto, sin markdown, con estas claves:
"lrc": letra sincronizada en formato LRC [mm:ss.xx] Línea de texto, añadiendo 1 o 2 emojis contextuales al final de cada línea. Si no hay voz, crea líneas instrumentales descriptivas.
"mood": una palabra o frase corta en español.
"palette": arreglo de 5 colores hexadecimales CSS que combinen con el mood.
"""
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[uploaded, prompt],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        return extract_json(response.text or "{}")

    data = await asyncio.to_thread(_call)
    lrc = str(data.get("lrc", "")).strip()
    mood = str(data.get("mood", "AI Mood")).strip() or "AI Mood"
    palette = [str(c).strip() for c in data.get("palette", []) if re.match(r"^#(?:[0-9a-fA-F]{3}){1,2}$", str(c).strip())]
    if not lrc:
        raise RuntimeError("Gemini no devolvió letras LRC.")
    return lrc, mood, (palette[:5] or ["#050510", "#ff3bd4", "#13f1fc", "#fff04d", "#39ff88"])


def lyric_index(lyrics: list[LyricLine], current_time: float) -> int:
    index = -1
    for i, line in enumerate(lyrics):
        if line.time <= current_time:
            index = i
        else:
            break
    return index


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return HTML


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="Formato no soportado. Sube MP3, WAV, M4A, FLAC u OGG.")
    saved_name = safe_upload_name(file.filename or f"audio{suffix}")
    path = UPLOAD_DIR / saved_name
    size = 0
    with path.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"El archivo supera {MAX_UPLOAD_MB} MB.")
            handle.write(chunk)

    title = clean_song_title(file.filename or saved_name)
    try:
        samples, sample_rate = await asyncio.to_thread(decode_audio, path)
        duration = float(len(samples) / sample_rate)
        frames, centroid = await asyncio.to_thread(build_fft_frames, samples, sample_rate)
        bpm = await asyncio.to_thread(estimate_bpm, samples, sample_rate)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"No se pudo decodificar el audio: {exc}") from exc

    instrumental = False
    error = None
    try:
        gemini_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                shutil.copyfile(path, tmp.name)
                gemini_path = Path(tmp.name)
            lrc, mood, palette = await gemini_metadata(gemini_path, title)
        finally:
            if gemini_path is not None:
                gemini_path.unlink(missing_ok=True)
    except Exception as exc:
        instrumental = True
        error = str(exc)
        mood, palette = rhythm_palette(bpm, centroid)
        lrc = fallback_lrc(title, duration, bpm)

    lyrics = parse_lrc(lrc)
    if not lyrics:
        instrumental = True
        error = error or "No se encontraron timestamps LRC válidos; se activó el modo instrumental."
        lrc = fallback_lrc(title, duration, bpm)
        lyrics = parse_lrc(lrc)
    track = TrackSession(
        id=uuid.uuid4().hex,
        title=title,
        filename=saved_name,
        path=path,
        duration=duration,
        bpm=bpm,
        mood=mood,
        palette=palette,
        lrc=lrc,
        lyrics=lyrics,
        frames=frames,
        instrumental=instrumental,
        error=error,
    )
    TRACKS[track.id] = track
    return JSONResponse(track_payload(track))


def track_payload(track: TrackSession) -> dict[str, Any]:
    return {
        "id": track.id,
        "title": track.title,
        "audio_url": f"/api/audio/{track.id}",
        "duration": track.duration,
        "bpm": track.bpm,
        "mood": track.mood,
        "palette": track.palette,
        "lrc": track.lrc,
        "lyrics": [line.model_dump() for line in track.lyrics],
        "instrumental": track.instrumental,
        "error": track.error,
    }


@app.get("/api/audio/{track_id}")
async def audio_file(track_id: str) -> FileResponse:
    track = TRACKS.get(track_id)
    if not track:
        raise HTTPException(status_code=404, detail="Canción no encontrada.")
    media_type = mimetypes.guess_type(track.filename)[0] or "application/octet-stream"
    return FileResponse(track.path, media_type=media_type, filename=track.filename)


@app.websocket("/ws/{track_id}")
async def websocket_fft(websocket: WebSocket, track_id: str) -> None:
    track = TRACKS.get(track_id)
    if not track:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    playing = False
    started_at = time.monotonic()
    offset = 0.0
    frame_idx = 0
    try:
        await websocket.send_json({"type": "ready", "duration": track.duration})
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=1 / FPS)
                data = json.loads(message)
                offset = float(data.get("time", offset))
                if data.get("type") == "pause":
                    playing = False
                elif data.get("type") in {"start", "seek"}:
                    playing = data.get("type") == "start"
                    started_at = time.monotonic() - offset
                    frame_idx = min(range(len(track.frames)), key=lambda i: abs(track.frames[i]["t"] - offset)) if track.frames else 0
            except asyncio.TimeoutError:
                pass

            current = (time.monotonic() - started_at) if playing else offset
            if track.frames:
                while frame_idx + 1 < len(track.frames) and track.frames[frame_idx + 1]["t"] <= current:
                    frame_idx += 1
                frame = track.frames[min(frame_idx, len(track.frames) - 1)]
                bars = frame["bars"]
            else:
                bars = [0.0] * FFT_BARS
            await websocket.send_json({
                "type": "frame",
                "t": current,
                "bars": bars,
                "progress": min(1.0, current / max(track.duration, 0.1)),
                "lyric_index": lyric_index(track.lyrics, current),
            })
    except WebSocketDisconnect:
        return
