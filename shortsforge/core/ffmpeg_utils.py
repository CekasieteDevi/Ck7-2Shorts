"""Shared ffmpeg/ffprobe helpers used by ingest.py (STEP 1) and research.py (STEP 8)."""

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger("shortsforge.ffmpeg")

FFMPEG_INSTALL_HINT = (
    "ffmpeg/ffprobe no estan disponibles en el PATH.\n"
    "Instalalos con winget:  winget install -e --id Gyan.FFmpeg\n"
    "o descargalos de https://ffmpeg.org/download.html y agregalos al PATH.\n"
    "Si acabas de instalar, abri una terminal nueva (el PATH no se actualiza en la actual)."
)


def check_ffmpeg_tools() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError(FFMPEG_INSTALL_HINT)


def run(cmd: list[str]) -> subprocess.CompletedProcess:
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
    result = run(cmd)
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


def extract_audio(
    video_path: Path, audio_path: Path, sample_rate: int, channels: int,
    start: float | None = None, duration: float | None = None,
) -> None:
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video_path)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += [
        "-vn",
        "-ac", str(channels),
        "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        str(audio_path),
    ]
    run(cmd)


def extract_frame(video_path: Path, timestamp_seconds: float, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{timestamp_seconds:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-update", "1",
        str(output_path),
    ]
    run(cmd)


def detect_scene_cuts(video_path: Path, threshold: float) -> list[float]:
    """Timestamps (seconds) of detected scene changes via ffmpeg's scene-score filter."""
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"select='gt(scene,{threshold})',showinfo",
        "-f", "null", "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    timestamps = []
    for line in result.stderr.splitlines():
        if "pts_time:" not in line:
            continue
        marker = line.split("pts_time:", 1)[1]
        value = marker.split()[0]
        try:
            timestamps.append(float(value))
        except ValueError:
            continue
    return timestamps
