"""STEP 6 — Export candidates to FCPXML 1.9 / EDL CMX3600 / SRT for DaVinci Resolve.

Uses exact rational arithmetic (fractions.Fraction) for every timestamp instead of
decimal seconds. Video frame rates are rarely whole numbers (29.97fps is really
30000/1001), and rounding that to a decimal before writing it into an FCPXML/EDL is
the classic cause of timelines drifting out of sync -- small per-frame errors that
compound over a clip. Working in exact fractions derived straight from ffprobe's
r_frame_rate sidesteps that entirely.
"""

import argparse
import json
import logging
import re
from fractions import Fraction
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from core.config import video_id_for

logger = logging.getLogger("shortsforge.export")


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:max_len] or "clip"


def parse_fps(fps_raw: str | None, fallback: float = 30.0) -> Fraction:
    if fps_raw and "/" in str(fps_raw):
        num, den = str(fps_raw).split("/")
        return Fraction(int(num), int(den))
    return Fraction(str(fps_raw)) if fps_raw else Fraction(fallback).limit_denominator(1000)


def frame_accurate_seconds(seconds: float, fps: Fraction) -> Fraction:
    """Snap a timestamp to the nearest exact frame boundary, as a Fraction."""
    frame_duration = 1 / fps
    frame_index = round(seconds / frame_duration)
    return frame_index * frame_duration


def fraction_to_fcpxml_time(value: Fraction) -> str:
    if value.denominator == 1:
        return f"{value.numerator}s"
    return f"{value.numerator}/{value.denominator}s"


def build_fcpxml(video_path: Path, metadata: dict[str, Any], clip: dict[str, Any], clip_name: str) -> str:
    fps = parse_fps(metadata.get("fps_raw"), metadata.get("fps", 30.0))
    frame_duration = 1 / fps

    clip_start = frame_accurate_seconds(clip["start"], fps)
    clip_end = frame_accurate_seconds(clip["end"], fps)
    clip_duration = clip_end - clip_start
    asset_duration = frame_accurate_seconds(metadata["duration_seconds"], fps)

    width = metadata.get("width") or 1920
    height = metadata.get("height") or 1080
    asset_name = video_path.stem
    has_audio = bool(metadata.get("has_audio"))

    root = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources, "format", id="r1", name=f"FFVideoFormat{height}p",
        frameDuration=fraction_to_fcpxml_time(frame_duration), width=str(width), height=str(height),
    )

    asset_attrs = {
        "id": "r2", "name": asset_name, "start": "0s",
        "duration": fraction_to_fcpxml_time(asset_duration),
        "hasVideo": "1", "format": "r1",
        "hasAudio": "1" if has_audio else "0",
    }
    if has_audio:
        asset_attrs["audioSources"] = "1"
        asset_attrs["audioChannels"] = "2"
    asset = ET.SubElement(resources, "asset", **asset_attrs)
    ET.SubElement(asset, "media-rep", kind="original-media", src=video_path.resolve().as_uri())

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name="ShortsForge")
    project = ET.SubElement(event, "project", name=clip_name)
    sequence = ET.SubElement(project, "sequence", format="r1", tcStart="0s", tcFormat="NDF")
    spine = ET.SubElement(sequence, "spine")
    ET.SubElement(
        spine, "asset-clip", name=clip_name, ref="r2", offset="0s",
        start=fraction_to_fcpxml_time(clip_start),
        duration=fraction_to_fcpxml_time(clip_duration), format="r1",
    )

    ET.indent(root, space="    ")
    body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n\n{body}\n'


def seconds_to_edl_timecode(seconds: float, fps: Fraction) -> str:
    fps_int = round(fps)
    total_frames = round(seconds * float(fps))
    frames = total_frames % fps_int
    total_secs = total_frames // fps_int
    s = total_secs % 60
    m = (total_secs // 60) % 60
    h = total_secs // 3600
    return f"{h:02d}:{m:02d}:{s:02d}:{frames:02d}"


def build_edl(video_path: Path, metadata: dict[str, Any], clip: dict[str, Any], clip_name: str, event_number: int) -> str:
    fps = parse_fps(metadata.get("fps_raw"), metadata.get("fps", 30.0))
    src_in = seconds_to_edl_timecode(clip["start"], fps)
    src_out = seconds_to_edl_timecode(clip["end"], fps)
    duration = clip["end"] - clip["start"]
    rec_in = seconds_to_edl_timecode(0.0, fps)
    rec_out = seconds_to_edl_timecode(duration, fps)

    lines = [
        f"TITLE: {clip_name}",
        "FCM: NON-DROP FRAME",
        "",
        f"{event_number:03d}  AX       AA/V  C        {src_in} {src_out} {rec_in} {rec_out}",
        f"* FROM CLIP NAME: {video_path.name}",
        "",
    ]
    return "\n".join(lines)


def _srt_timestamp(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(words: list[dict[str, Any]], clip_start: float, clip_end: float, max_words_per_line: int) -> str:
    clip_words = [w for w in words if w["end"] > clip_start and w["start"] < clip_end]
    blocks = []
    for i in range(0, len(clip_words), max_words_per_line):
        group = clip_words[i:i + max_words_per_line]
        start = max(0.0, group[0]["start"] - clip_start)
        end = max(start + 0.1, group[-1]["end"] - clip_start)
        text = " ".join(w["word"] for w in group)
        idx = i // max_words_per_line + 1
        blocks.append(f"{idx}\n{_srt_timestamp(start)} --> {_srt_timestamp(end)}\n{text}\n")
    return "\n".join(blocks)


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    video_path: Path = args.video
    video_id = video_id_for(video_path)
    video_dir = config["_data_dir"] / video_id
    candidates_path = video_dir / "candidates.json"
    metadata_path = video_dir / "metadata.json"
    transcript_path = video_dir / "transcript.json"
    out_dir = config["_output_dir"] / video_id

    if not candidates_path.exists():
        raise FileNotFoundError(f"No encuentro {candidates_path}. Corre primero: python cli.py rank \"{video_path}\"")
    if not metadata_path.exists():
        raise FileNotFoundError(f"No encuentro {metadata_path}. Corre primero: python cli.py ingest \"{video_path}\"")

    if out_dir.exists() and any(out_dir.glob("*.fcpxml")) and not getattr(args, "force", False):
        logger.info("Ya hay exports en %s (usa --force para re-generar). Saltando.", out_dir)
        return

    with open(candidates_path, encoding="utf-8") as f:
        candidates = json.load(f)["candidates"]
    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    if not candidates:
        logger.warning("candidates.json esta vacio, nada para exportar.")
        return

    words: list[dict[str, Any]] = []
    if transcript_path.exists():
        with open(transcript_path, encoding="utf-8") as f:
            transcript = json.load(f)
        for seg in transcript.get("segments", []):
            words.extend(seg.get("words", []))
    else:
        logger.warning("No encuentro transcript.json, exporto sin subtitulos (.srt).")

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = config["export"]
    formats = set(cfg.get("formats", ["fcpxml", "edl", "srt"]))
    max_words = cfg.get("srt_max_words_per_line", 4)

    for i, clip in enumerate(candidates, start=1):
        slug = _slugify(clip.get("titulo_sugerido") or clip.get("hook") or f"clip{i}")
        base_name = f"{i:02d}_{slug}"
        clip_display_name = clip.get("titulo_sugerido") or base_name

        if "fcpxml" in formats:
            (out_dir / f"{base_name}.fcpxml").write_text(
                build_fcpxml(video_path, metadata, clip, clip_display_name), encoding="utf-8",
            )
        if "edl" in formats:
            (out_dir / f"{base_name}.edl").write_text(
                build_edl(video_path, metadata, clip, clip_display_name, i), encoding="utf-8",
            )
        if "srt" in formats and words:
            (out_dir / f"{base_name}.srt").write_text(
                build_srt(words, clip["start"], clip["end"], max_words), encoding="utf-8",
            )

        logger.info("Exportado clip %d/%d: %s", i, len(candidates), base_name)

    logger.info("Export completo: %d clips en %s", len(candidates), out_dir)
