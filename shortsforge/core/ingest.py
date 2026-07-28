"""STEP 1 — Extract audio (ffmpeg) and metadata (ffprobe) from a source video."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from core import ffmpeg_utils
from core.config import video_id_for

logger = logging.getLogger("shortsforge.ingest")

SUPPORTED_EXTENSIONS = (".mp4", ".mkv")


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    ffmpeg_utils.check_ffmpeg_tools()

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
    metadata = ffmpeg_utils.probe_metadata(video_path)

    # Optional analysis range (from --start/--end or the UI's slider): only this window
    # gets transcribed/analyzed downstream. Kept separate from duration_seconds (which
    # stays the full source video's length -- export/render still cut clips from the
    # original file at absolute timestamps, so they need the real total duration/fps).
    analysis_start = max(0.0, getattr(args, "start", None) or 0.0)
    analysis_end = getattr(args, "end", None) or metadata["duration_seconds"]
    analysis_end = min(analysis_end, metadata["duration_seconds"])
    if analysis_end <= analysis_start:
        raise RuntimeError(f"Rango invalido: start={analysis_start}s >= end={analysis_end}s.")
    metadata["analysis_start"] = analysis_start
    metadata["analysis_end"] = analysis_end

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info(
        "Metadata: %.1fs, %dx%d @ %.2ffps, audio=%s",
        metadata["duration_seconds"], metadata["width"], metadata["height"],
        metadata["fps"], metadata["has_audio"],
    )
    if analysis_start > 0 or analysis_end < metadata["duration_seconds"]:
        logger.info("Rango de analisis: %.1fs -> %.1fs (de %.1fs totales)", analysis_start, analysis_end, metadata["duration_seconds"])

    if not metadata["has_audio"]:
        raise RuntimeError(f"{video_path.name} no tiene stream de audio, no puedo continuar el pipeline con este archivo.")

    sample_rate = config["ingest"]["audio_sample_rate"]
    channels = config["ingest"]["audio_channels"]
    logger.info("Extrayendo audio a %dHz mono -> %s ...", sample_rate, audio_path)
    ffmpeg_utils.extract_audio(
        video_path, audio_path, sample_rate, channels,
        start=analysis_start if analysis_start > 0 else None,
        duration=(analysis_end - analysis_start) if analysis_end < metadata["duration_seconds"] else None,
    )
    logger.info("Ingest completo: %s", video_dir)
