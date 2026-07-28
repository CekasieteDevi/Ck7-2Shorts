"""STEP 1 — Extract audio (ffmpeg) and metadata (ffprobe) from a source video."""

import argparse
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from core.config import video_id_for

logger = logging.getLogger("shortsforge.ingest")

FFMPEG_INSTALL_HINT = (
    "ffmpeg/ffprobe no estan disponibles en el PATH.\n"
    "Instalalos con winget:  winget install -e --id Gyan.FFmpeg\n"
    "o descargalos de https://ffmpeg.org/download.html y agregalos al PATH.\n"
    "Si acabas de instalar, abri una terminal nueva (el PATH no se actualiza en la actual)."
)

SUPPORTED_EXTENSIONS = (".mp4", ".mkv")


def _check_ffmpeg_tools() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError(FFMPEG_INSTALL_HINT)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    logger.debug("Ejecutando: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Comando '{cmd[0]}' fallo:\n{result.stderr.strip()}")
    return result


def _parse_frame_rate(rate_str: str) -> float:
    if rate_str and "/" in rate_str:
        num, den = rate_str.split("/")
        den = float(den)
        return float(num) / den if den else 0.0
    return float(rate_str) if rate_str else 0.0


def probe_metadata(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(video_path),
    ]
    result = _run(cmd)
    raw = json.loads(result.stdout)

    video_stream = next((s for s in raw.get("streams", []) if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in raw.get("streams", []) if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise RuntimeError(f"No encontre un stream de video en {video_path.name}. ¿Es un archivo de video valido?")

    duration = raw.get("format", {}).get("duration") or video_stream.get("duration") or 0.0

    return {
        "source_path": str(video_path.resolve()),
        "duration_seconds": float(duration),
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
        "fps": round(_parse_frame_rate(video_stream.get("r_frame_rate", "0/1")), 6),
        "fps_raw": video_stream.get("r_frame_rate"),
        "video_codec": video_stream.get("codec_name"),
        "has_audio": audio_stream is not None,
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "container_format": raw.get("format", {}).get("format_name"),
        "size_bytes": int(raw.get("format", {}).get("size", 0)),
    }


def extract_audio(video_path: Path, audio_path: Path, sample_rate: int, channels: int) -> None:
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", str(channels),
        "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        str(audio_path),
    ]
    _run(cmd)


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    _check_ffmpeg_tools()

    video_path: Path = args.video
    if not video_path.exists():
        raise FileNotFoundError(f"No encuentro el video: {video_path}")
    if video_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        logger.warning("Extension '%s' no testeada (esperado: %s). Intento igual.", video_path.suffix, SUPPORTED_EXTENSIONS)

    video_id = video_id_for(video_path)
    video_dir = config["_data_dir"] / video_id
    video_dir.mkdir(parents=True, exist_ok=True)

    audio_path = video_dir / "audio.wav"
    metadata_path = video_dir / "metadata.json"

    if metadata_path.exists() and audio_path.exists() and not getattr(args, "force", False):
        logger.info("Ingest ya existe para '%s' en %s (usa --force para re-generar). Saltando.", video_id, video_dir)
        return

    logger.info("Analizando metadata de %s ...", video_path.name)
    metadata = probe_metadata(video_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info(
        "Metadata: %.1fs, %dx%d @ %.2ffps, audio=%s",
        metadata["duration_seconds"], metadata["width"], metadata["height"],
        metadata["fps"], metadata["has_audio"],
    )

    if not metadata["has_audio"]:
        raise RuntimeError(f"{video_path.name} no tiene stream de audio, no puedo continuar el pipeline con este archivo.")

    sample_rate = config["ingest"]["audio_sample_rate"]
    channels = config["ingest"]["audio_channels"]
    logger.info("Extrayendo audio a %dHz mono -> %s ...", sample_rate, audio_path)
    extract_audio(video_path, audio_path, sample_rate, channels)
    logger.info("Ingest completo: %s", video_dir)
