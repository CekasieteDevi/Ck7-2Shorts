"""STEP 8 (optional) — Analyze reference viral shorts (yt-dlp + Claude multimodal) to
build data/patterns.md, which detect.py (STEP 4) injects as extra context.

For personal/educational use: analyzing a handful of manually-chosen reference shorts
to learn structural patterns, not scraping at scale.
"""

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from core import ffmpeg_utils, llm
from core.transcribe import transcribe_audio

logger = logging.getLogger("shortsforge.research")

YTDLP_NOT_FOUND_HINT = (
    "No encuentro 'yt-dlp' en el PATH.\n"
    "Instalalo con: pip install yt-dlp"
)

ANALYSIS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "hook": {"type": "string", "description": "Como engancha en los primeros segundos"},
        "estructura": {"type": "string", "description": "Estructura narrativa del short (setup/payoff, loop, etc.)"},
        "ritmo": {"type": "string", "description": "Descripcion del ritmo, relacionado con la densidad de cortes"},
        "texto_en_pantalla": {"type": "string", "description": "Texto/graficos superpuestos visibles en los frames, si hay"},
        "patrones_notables": {
            "type": "array", "items": {"type": "string"},
            "description": "Patrones reutilizables para aplicar a otros shorts de gameplay",
        },
    },
    "required": ["hook", "estructura", "ritmo", "texto_en_pantalla", "patrones_notables"],
}


def _check_ytdlp() -> str:
    path = shutil.which("yt-dlp")
    if path is None:
        # pip installs yt-dlp's console script next to the interpreter that ran pip; if
        # this venv was never "activated", its Scripts/bin dir isn't on PATH but this
        # sibling lookup still finds it.
        candidate = Path(sys.executable).parent / ("yt-dlp.exe" if sys.platform == "win32" else "yt-dlp")
        if candidate.exists():
            return str(candidate)
        raise RuntimeError(YTDLP_NOT_FOUND_HINT)
    return path


def _fallback_id_for(url: str) -> str:
    tail = re.sub(r"[^a-zA-Z0-9]+", "-", url.strip().rstrip("/").split("/")[-1])
    return tail[:60] or "short"


def _fetch_metadata(ytdlp_bin: str, url: str) -> dict[str, Any]:
    result = subprocess.run(
        [ytdlp_bin, "--dump-json", "--no-playlist", url],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp no pudo obtener metadata de {url}:\n{result.stderr.strip()[:500]}")
    raw = json.loads(result.stdout)
    return {
        "id": raw.get("id"),
        "title": raw.get("title"),
        "uploader": raw.get("uploader"),
        "duration": raw.get("duration"),
        "view_count": raw.get("view_count"),
        "like_count": raw.get("like_count"),
        "comment_count": raw.get("comment_count"),
        "webpage_url": raw.get("webpage_url", url),
    }


def _download_video(ytdlp_bin: str, url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ytdlp_bin, "--no-playlist",
        "-f", "bv*+ba/b", "--merge-output-format", "mp4",
        "-o", str(output_path), url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp no pudo descargar {url}:\n{result.stderr.strip()[:500]}")


def _extract_frames(video_path: Path, duration: float, n_frames: int, frames_dir: Path) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(1, n_frames + 1):
        t = duration * i / (n_frames + 1)
        frame_path = frames_dir / f"frame_{i:02d}.jpg"
        ffmpeg_utils.extract_frame(video_path, t, frame_path)
        paths.append(frame_path)
    return paths


def _analyze_short(
    cfg: dict[str, Any], metadata: dict[str, Any], transcript_text: str,
    frame_paths: list[Path], cuts_per_minute: float,
) -> tuple[dict[str, Any], float]:
    frames_block = "\n".join(f"- {p.resolve()}" for p in frame_paths)
    prompt = f"""Sos un analista de contenido viral de shorts/reels de gaming. Analiza este short de
referencia para extraer patrones reutilizables (para aprender su estructura, no para copiarlo).

Titulo: {metadata.get("title")}
Duracion: {metadata.get("duration")}s
Vistas: {metadata.get("view_count")}
Likes: {metadata.get("like_count")}
Comentarios: {metadata.get("comment_count")}
Densidad de cortes: {cuts_per_minute:.1f} cortes/minuto

Transcripcion:
{transcript_text or "(sin dialogo o silencioso)"}

Mira estos frames clave del short, en orden cronologico:
{frames_block}

Analiza: el hook de los primeros segundos, la estructura narrativa, el ritmo (en relacion a la
densidad de cortes), el texto en pantalla si lo hay, y patrones notables que se puedan reutilizar
en otros shorts de gameplay."""

    return llm.complete_json(
        prompt, model=cfg["analysis_model"], json_schema=ANALYSIS_JSON_SCHEMA,
        timeout_seconds=cfg.get("timeout_seconds", 300), allow_read_tool=True,
    )


def _append_to_patterns_file(patterns_path: Path, metadata: dict[str, Any], analysis: dict[str, Any]) -> None:
    patterns_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not patterns_path.exists()
    with open(patterns_path, "a", encoding="utf-8") as f:
        if is_new:
            f.write("# Patrones de shorts virales analizados\n\n")
            f.write("Este archivo se inyecta como contexto en el prompt de deteccion (STEP 4).\n\n")
        f.write(f"## {metadata.get('title')}\n\n")
        f.write(f"- Fuente: {metadata.get('webpage_url')}\n")
        f.write(f"- Vistas: {metadata.get('view_count')} | Likes: {metadata.get('like_count')} | Comentarios: {metadata.get('comment_count')}\n")
        f.write(f"- Hook: {analysis['hook']}\n")
        f.write(f"- Estructura: {analysis['estructura']}\n")
        f.write(f"- Ritmo: {analysis['ritmo']}\n")
        f.write(f"- Texto en pantalla: {analysis['texto_en_pantalla']}\n")
        f.write("- Patrones notables:\n")
        for p in analysis["patrones_notables"]:
            f.write(f"  - {p}\n")
        f.write("\n---\n\n")


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    ffmpeg_utils.check_ffmpeg_tools()
    ytdlp_bin = _check_ytdlp()
    llm.check_claude_cli()

    cfg = config["research"]
    research_dir = config["_data_dir"] / "research"
    patterns_path = config["_data_dir"] / "patterns.md"

    urls: list[str] = args.urls
    logger.info("Analizando %d short(s) de referencia...", len(urls))

    for idx, url in enumerate(urls, start=1):
        logger.info("[%d/%d] %s", idx, len(urls), url)
        try:
            metadata = _fetch_metadata(ytdlp_bin, url)
        except Exception as e:
            logger.warning("No pude obtener metadata de %s: %s. Saltando.", url, e)
            continue

        short_id = metadata.get("id") or _fallback_id_for(url)
        short_dir = research_dir / short_id
        video_path = short_dir / "video.mp4"
        audio_path = short_dir / "audio.wav"
        frames_dir = short_dir / "frames"
        analysis_path = short_dir / "analysis.json"
        force = getattr(args, "force", False)

        if analysis_path.exists() and not force:
            logger.info("Ya analizado '%s' (usa --force para re-generar). Saltando.", short_id)
            continue

        short_dir.mkdir(parents=True, exist_ok=True)
        with open(short_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        if not video_path.exists() or force:
            logger.info("Descargando video...")
            _download_video(ytdlp_bin, url, video_path)

        ffmpeg_utils.extract_audio(video_path, audio_path, sample_rate=16000, channels=1)

        transcribe_cfg = {**config["transcribe"], "language": "auto"}
        transcript = transcribe_audio(audio_path, transcribe_cfg)
        with open(short_dir / "transcript.json", "w", encoding="utf-8") as f:
            json.dump(transcript, f, indent=2, ensure_ascii=False)
        transcript_text = " ".join(seg["text"] for seg in transcript["segments"])

        duration = metadata.get("duration") or ffmpeg_utils.probe_metadata(video_path)["duration_seconds"]
        frame_paths = _extract_frames(video_path, duration, cfg.get("frames_per_short", 5), frames_dir)

        cuts = ffmpeg_utils.detect_scene_cuts(video_path, cfg.get("scene_change_threshold", 0.3))
        cuts_per_minute = len(cuts) / (duration / 60) if duration else 0.0
        with open(short_dir / "scene_cuts.json", "w", encoding="utf-8") as f:
            json.dump({"cuts": cuts, "cuts_per_minute": round(cuts_per_minute, 2)}, f, indent=2)

        logger.info("Analizando con %s (multimodal)...", cfg["analysis_model"])
        analysis, shadow_cost = _analyze_short(cfg, metadata, transcript_text, frame_paths, cuts_per_minute)
        with open(analysis_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)

        _append_to_patterns_file(patterns_path, metadata, analysis)
        logger.info("Analisis completo para '%s' (costo referencial ~$%.3f)", short_id, shadow_cost)

        if idx < len(urls):
            time.sleep(cfg.get("sleep_between_urls_seconds", 3))

    logger.info("Research completo. Patrones acumulados en: %s", patterns_path)
