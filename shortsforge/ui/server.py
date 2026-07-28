"""STEP 9 — Local web UI: run the pipeline without touching the CLI.

Single-user, localhost-only tool. Each pipeline step still runs through the exact same
core/*.run(args, config) functions the CLI uses -- this is just a browser front-end that
constructs the same argparse.Namespace the CLI would and streams the step's log output
back over Server-Sent Events while it runs in a background thread.
"""

import argparse
import json
import logging
import queue
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import audio_features, detect, export, ffmpeg_utils, ingest, rank, render, research, transcribe
from core.config import video_id_for

logger = logging.getLogger("shortsforge.ui")

STATIC_DIR = Path(__file__).parent / "static"

STEP_FUNCS = {
    "ingest": ingest.run,
    "transcribe": transcribe.run,
    "analyze": audio_features.run,
    "detect": detect.run,
    "rank": rank.run,
    "export": export.run,
    "render": render.run,
}

# Single-user local tool: one step at a time, both to keep log streaming simple (see
# QueueLogHandler below) and because the steps are sequential dependencies anyway.
_run_lock = threading.Lock()

app = FastAPI(title="ShortsForge")


class RegisterVideoRequest(BaseModel):
    video_path: str


class QueueLogHandler(logging.Handler):
    def __init__(self, q: "queue.Queue[str | None]"):
        super().__init__()
        self.q = q

    def emit(self, record: logging.LogRecord) -> None:
        self.q.put(self.format(record))


def _make_args(**overrides: Any) -> argparse.Namespace:
    ns = argparse.Namespace()
    ns.force = False
    ns.yes = True  # the web UI can't answer input(); the button click + shown estimate is the confirmation
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def _video_dir(config: dict[str, Any], video_id: str) -> Path:
    return config["_data_dir"] / video_id


def _video_status(config: dict[str, Any], video_id: str) -> dict[str, Any]:
    video_dir = _video_dir(config, video_id)
    out_dir = config["_output_dir"] / video_id
    metadata_path = video_dir / "metadata.json"

    duration_seconds = None
    analysis_start = None
    analysis_end = None
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        duration_seconds = metadata.get("duration_seconds")
        analysis_start = metadata.get("analysis_start", 0.0)
        analysis_end = metadata.get("analysis_end", duration_seconds)
    elif video_id in app.state.video_paths:
        # not ingested yet, but registered this session -- probe just for duration
        # so the range slider has bounds before the user ever clicks "Correr"
        try:
            duration_seconds = ffmpeg_utils.probe_metadata(app.state.video_paths[video_id])["duration_seconds"]
        except RuntimeError:
            pass

    return {
        "video_id": video_id,
        "duration_seconds": duration_seconds,
        "analysis_start": analysis_start,
        "analysis_end": analysis_end,
        "ingest": metadata_path.exists(),
        "transcribe": (video_dir / "transcript.json").exists(),
        "analyze": (video_dir / "audio_features.json").exists(),
        "detect": (video_dir / "clips_detected.json").exists(),
        "rank": (video_dir / "candidates.json").exists(),
        "export": out_dir.exists() and any(out_dir.glob("*.fcpxml")),
        "render": (out_dir / "render").exists() and any((out_dir / "render").glob("*.mp4")),
    }


def _resolve_video_path(config: dict[str, Any], video_id: str) -> Path:
    registry: dict[str, Path] = app.state.video_paths
    if video_id in registry:
        return registry[video_id]
    metadata_path = _video_dir(config, video_id) / "metadata.json"
    if metadata_path.exists():
        source_path = Path(json.loads(metadata_path.read_text(encoding="utf-8"))["source_path"])
        registry[video_id] = source_path
        return source_path
    raise HTTPException(404, "Video no encontrado. Cargalo primero desde la pantalla principal.")


VIDEO_EXTENSIONS = {".mp4", ".mkv"}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/browse")
def browse_directory(path: str | None = None) -> dict[str, Any]:
    base = Path(path) if path else Path.home()
    if not base.exists() or not base.is_dir():
        base = Path.home()

    dirs = []
    videos = []
    try:
        for p in base.iterdir():
            try:
                if p.is_dir():
                    dirs.append(p.name)
                elif p.suffix.lower() in VIDEO_EXTENSIONS:
                    videos.append(p.name)
            except OSError:
                continue  # broken symlinks, permission-denied junctions, etc.
    except PermissionError:
        pass

    shortcuts = {name: str(d) for name, d in {
        "Inicio": Path.home(),
        "Videos": Path.home() / "Videos",
        "Escritorio": Path.home() / "Desktop",
        "Descargas": Path.home() / "Downloads",
    }.items() if d.is_dir()}

    return {
        "path": str(base),
        "parent": str(base.parent) if base.parent != base else None,
        "dirs": [{"name": n, "path": str(base / n)} for n in sorted(dirs, key=str.lower)],
        "videos": [{"name": n, "path": str(base / n)} for n in sorted(videos, key=str.lower)],
        "shortcuts": shortcuts,
    }


@app.get("/api/videos")
def list_videos(request: Request) -> list[dict[str, Any]]:
    config = request.app.state.config
    data_dir = config["_data_dir"]
    if not data_dir.exists():
        return []
    videos = []
    for d in sorted(data_dir.iterdir()):
        if d.is_dir() and d.name != "research" and (d / "metadata.json").exists():
            videos.append(_video_status(config, d.name))
    return videos


@app.post("/api/videos")
def register_video(req: RegisterVideoRequest, request: Request) -> dict[str, Any]:
    config = request.app.state.config
    video_path = Path(req.video_path.strip('"'))
    if not video_path.exists():
        raise HTTPException(400, f"No existe el archivo: {video_path}")
    video_id = video_id_for(video_path)
    request.app.state.video_paths[video_id] = video_path
    return {"video_id": video_id, "status": _video_status(config, video_id)}


@app.get("/api/videos/{video_id}/status")
def video_status(video_id: str, request: Request) -> dict[str, Any]:
    return _video_status(request.app.state.config, video_id)


@app.get("/api/videos/{video_id}/candidates")
def get_candidates(video_id: str, request: Request) -> dict[str, Any]:
    config = request.app.state.config
    path = _video_dir(config, video_id) / "candidates.json"
    if not path.exists():
        return {"candidates": []}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/videos/{video_id}/report", response_class=HTMLResponse)
def get_report(video_id: str, request: Request) -> str:
    config = request.app.state.config
    path = config["_output_dir"] / video_id / "report.md"
    if not path.exists():
        return "(todavia no hay reporte -- corre el paso 'rank' primero)"
    return path.read_text(encoding="utf-8")


@app.get("/api/videos/{video_id}/exports")
def list_exports(video_id: str, request: Request) -> dict[str, list[str]]:
    config = request.app.state.config
    out_dir = config["_output_dir"] / video_id
    if not out_dir.exists():
        return {"files": []}
    files = [f.relative_to(config["_output_dir"]).as_posix() for f in out_dir.rglob("*") if f.is_file() and f.suffix != ".ass"]
    return {"files": sorted(files)}


@app.get("/api/videos/{video_id}/estimate_detect_cost")
def estimate_detect_cost(video_id: str, request: Request) -> dict[str, Any]:
    config = request.app.state.config
    try:
        cost, n_calls = detect.estimate_cost(config, _video_dir(config, video_id))
    except FileNotFoundError as e:
        raise HTTPException(400, str(e)) from e
    return {"estimated_cost_usd": round(cost, 4), "n_calls": n_calls}


def _stream_step(func, args: argparse.Namespace, config: dict[str, Any]):
    if not _run_lock.acquire(blocking=False):
        def busy():
            yield "event: error\ndata: Ya hay otro paso corriendo, esperá a que termine.\n\n"
        return StreamingResponse(busy(), media_type="text/event-stream")

    def generate():
        log_queue: "queue.Queue[str | None]" = queue.Queue()
        handler = QueueLogHandler(log_queue)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S"))
        target_logger = logging.getLogger("shortsforge")
        target_logger.addHandler(handler)
        result: dict[str, str | None] = {"error": None}

        def worker():
            # Release tied to the *work* finishing, not to this SSE response being
            # fully drained -- a client that disconnects mid-run (closed tab, browser
            # crash) must not leave the lock held until this generator gets GC'd.
            try:
                func(args, config)
            except Exception as e:
                result["error"] = str(e)
            finally:
                log_queue.put(None)
                _run_lock.release()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        try:
            while True:
                line = log_queue.get()
                if line is None:
                    break
                yield f"data: {line}\n\n"
            thread.join()
            if result["error"]:
                yield f"event: error\ndata: {result['error']}\n\n"
            else:
                yield "event: done\ndata: ok\n\n"
        finally:
            target_logger.removeHandler(handler)

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/videos/{video_id}/run/{step}")
def run_step(video_id: str, step: str, request: Request, force: bool = False, start: float | None = None, end: float | None = None):
    if step not in STEP_FUNCS:
        raise HTTPException(404, f"Step desconocido: {step}")
    config = request.app.state.config
    video_path = _resolve_video_path(config, video_id)
    args = _make_args(video=video_path, force=force, start=start, end=end)
    return _stream_step(STEP_FUNCS[step], args, config)


@app.get("/api/research/run")
def run_research(request: Request, urls: str, force: bool = False):
    url_list = [u.strip() for u in urls.split(",") if u.strip()]
    if not url_list:
        raise HTTPException(400, "No se paso ninguna URL.")
    config = request.app.state.config
    args = _make_args(urls=url_list, force=force)
    return _stream_step(research.run, args, config)


@app.get("/api/patterns")
def get_patterns(request: Request) -> dict[str, str]:
    config = request.app.state.config
    path = config["_data_dir"] / "patterns.md"
    return {"content": path.read_text(encoding="utf-8") if path.exists() else ""}


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    import uvicorn

    app.state.config = config
    app.state.video_paths = {}

    output_dir = config["_output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/files", StaticFiles(directory=str(output_dir)), name="files")

    port = getattr(args, "port", 8000)
    if not getattr(args, "no_browser", False):
        def _open_browser():
            time.sleep(1.0)
            webbrowser.open(f"http://127.0.0.1:{port}")
        threading.Thread(target=_open_browser, daemon=True).start()

    logger.info("ShortsForge UI en http://127.0.0.1:%d", port)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
