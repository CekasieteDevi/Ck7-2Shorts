"""STEP 2 — Transcribe audio with faster-whisper (word-level timestamps)."""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from core.config import video_id_for

logger = logging.getLogger("shortsforge.transcribe")


def _resolve_device_and_compute(device_cfg: str, compute_type_cfg: str) -> tuple[str, str]:
    device = device_cfg
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    compute_type = compute_type_cfg
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    return device, compute_type


def _load_model(model_size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    logger.info("Cargando modelo whisper '%s' (device=%s, compute_type=%s)...", model_size, device, compute_type)
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_audio(audio_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    device, compute_type = _resolve_device_and_compute(cfg["device"], cfg["compute_type"])
    language = None if cfg.get("language") in (None, "auto", "") else cfg["language"]

    model_size = cfg["model"]
    try:
        model = _load_model(model_size, device, compute_type)
    except Exception as e:
        fallback = cfg.get("fallback_model")
        if not fallback or fallback == model_size:
            raise RuntimeError(f"No pude cargar el modelo whisper '{model_size}': {e}") from e
        logger.warning("Fallo cargando '%s' (%s). Reintentando con fallback '%s'...", model_size, e, fallback)
        model_size = fallback
        model = _load_model(model_size, device, compute_type)

    logger.info("Transcribiendo %s (esto puede tardar varios minutos)...", audio_path.name)
    start_time = time.time()
    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=cfg.get("word_timestamps", True),
        vad_filter=cfg.get("vad_filter", True),
    )

    total_duration = info.duration or 0.0
    segments = []
    last_progress_pct = -1
    for seg in segments_iter:
        words = [
            {
                "start": round(w.start, 3),
                "end": round(w.end, 3),
                "word": w.word.strip(),
                "probability": round(w.probability, 3),
            }
            for w in (seg.words or [])
        ]
        segments.append({
            "id": seg.id,
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
            "words": words,
        })

        if total_duration > 0:
            pct = int((seg.end / total_duration) * 100)
            if pct >= last_progress_pct + 10:
                logger.info("Progreso: %d%% (%.0fs / %.0fs)", pct, seg.end, total_duration)
                last_progress_pct = pct

    elapsed = time.time() - start_time
    logger.info(
        "Transcripcion completa en %.1fs: %d segmentos, idioma=%s (p=%.2f)",
        elapsed, len(segments), info.language, info.language_probability,
    )

    return {
        "model": model_size,
        "device": device,
        "compute_type": compute_type,
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration_seconds": total_duration,
        "segments": segments,
    }


def _shift_segments(segments: list[dict[str, Any]], offset: float) -> None:
    """audio.wav may start partway into the source video (analysis range from STEP 1);
    shift timestamps back to absolute video time so detect/rank/export/render -- which
    all cut the ORIGINAL video at these timestamps -- stay correct."""
    if not offset:
        return
    for seg in segments:
        seg["start"] += offset
        seg["end"] += offset
        for w in seg.get("words", []):
            w["start"] += offset
            w["end"] += offset


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    video_path: Path = args.video
    video_id = video_id_for(video_path)
    video_dir = config["_data_dir"] / video_id
    audio_path = video_dir / "audio.wav"
    metadata_path = video_dir / "metadata.json"
    transcript_path = video_dir / "transcript.json"

    if not audio_path.exists():
        raise FileNotFoundError(
            f"No encuentro {audio_path}. Corre primero: python cli.py ingest \"{video_path}\""
        )

    if transcript_path.exists() and not getattr(args, "force", False):
        logger.info("Transcript ya existe para '%s' en %s (usa --force para re-generar). Saltando.", video_id, transcript_path)
        return

    result = transcribe_audio(audio_path, config["transcribe"])

    analysis_start = 0.0
    if metadata_path.exists():
        analysis_start = json.loads(metadata_path.read_text(encoding="utf-8")).get("analysis_start", 0.0)
    _shift_segments(result["segments"], analysis_start)

    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info("Transcript guardado: %s", transcript_path)
