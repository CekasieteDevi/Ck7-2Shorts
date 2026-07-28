"""STEP 7 (optional) — Crop to 9:16, burn in subtitles, render final clips with ffmpeg.

Optional/heavy per the original design: STEP 6 (export) already gives an editor full
control over crop/pacing per clip; this step skips that human review entirely and
produces a finished, ready-to-upload vertical MP4 straight from the pipeline.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from core import ffmpeg_utils
from core.config import video_id_for
from core.export import slugify

logger = logging.getLogger("shortsforge.render")

OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920


def _ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_cs = round(seconds * 100)
    h, rem = divmod(total_cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(words: list[dict[str, Any]], clip_start: float, clip_end: float, style_cfg: dict[str, Any]) -> str:
    """One word on screen at a time -- the common shorts/TikTok caption style."""
    font = style_cfg.get("font", "Arial Black")
    font_size = style_cfg.get("font_size", 72)
    outline_width = style_cfg.get("outline_width", 4)

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {OUTPUT_WIDTH}\n"
        f"PlayResY: {OUTPUT_HEIGHT}\n"
        "WrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font},{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline_width},0,2,60,60,160,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    clip_words = [w for w in words if w["end"] > clip_start and w["start"] < clip_end]
    events = []
    for w in clip_words:
        text = w["word"].strip().upper()
        if not text:
            continue
        start = max(0.0, w["start"] - clip_start)
        end = max(start + 0.05, w["end"] - clip_start)
        events.append(f"Dialogue: 0,{_ass_timestamp(start)},{_ass_timestamp(end)},Default,,0,0,0,,{text}")

    return header + "\n".join(events) + "\n"


def _escape_path_for_ffmpeg_filter(path: Path) -> str:
    # Forward slashes sidestep backslash-escaping headaches on Windows; only the
    # drive-letter colon still needs escaping for ffmpeg's filtergraph parser.
    p = str(path.resolve()).replace("\\", "/")
    return p.replace(":", r"\:")


def build_video_filter(layout: str, cfg: dict[str, Any], ass_path: Path) -> str:
    ass_escaped = _escape_path_for_ffmpeg_filter(ass_path)
    subtitles_filter = f"subtitles='{ass_escaped}'"

    if layout == "facecam_top_gameplay_bottom":
        fc = cfg["facecam"]
        if not fc.get("width") or not fc.get("height"):
            raise RuntimeError(
                "render.layout es 'facecam_top_gameplay_bottom' pero render.facecam.width/height "
                "no estan configurados en config.yaml. Configuralos con las coordenadas de tu "
                "facecam, o usa layout: centered_crop."
            )
        top_h = OUTPUT_HEIGHT // 2
        bottom_h = OUTPUT_HEIGHT - top_h
        return (
            f"[0:v]crop={fc['width']}:{fc['height']}:{fc['x']}:{fc['y']},"
            f"scale={OUTPUT_WIDTH}:{top_h}:force_original_aspect_ratio=increase,"
            f"crop={OUTPUT_WIDTH}:{top_h}[top];"
            f"[0:v]crop=ih*9/16:ih:(iw-ih*9/16)/2:0,scale={OUTPUT_WIDTH}:{bottom_h}[bottom];"
            f"[top][bottom]vstack=inputs=2,{subtitles_filter}[vout]"
        )

    return f"[0:v]crop=ih*9/16:ih:(iw-ih*9/16)/2:0,scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT},{subtitles_filter}[vout]"


def render_clip(video_path: Path, clip: dict[str, Any], words: list[dict[str, Any]], cfg: dict[str, Any], ass_path: Path, output_path: Path) -> None:
    clip_start = clip["start"]
    duration = clip["end"] - clip["start"]

    ass_content = build_ass_subtitles(words, clip["start"], clip["end"], cfg["subtitles"])
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(ass_content, encoding="utf-8")

    video_filter = build_video_filter(cfg["layout"], cfg, ass_path)

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{clip_start:.3f}",
        "-i", str(video_path),
        "-t", f"{duration:.3f}",
        "-filter_complex", video_filter,
        "-map", "[vout]",
        "-map", "0:a?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k",
        str(output_path),
    ]
    ffmpeg_utils.run(cmd)


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    ffmpeg_utils.check_ffmpeg_tools()

    cfg = config["render"]
    if not cfg.get("enabled", False):
        raise RuntimeError(
            "render.enabled esta en false en config.yaml. Es un paso opcional/pesado -- "
            "poné enabled: true (y revisa render.layout / render.facecam) antes de correrlo."
        )

    video_path: Path = args.video
    video_id = video_id_for(video_path)
    video_dir = config["_data_dir"] / video_id
    candidates_path = video_dir / "candidates.json"
    transcript_path = video_dir / "transcript.json"
    out_dir = config["_output_dir"] / video_id / "render"

    if not candidates_path.exists():
        raise FileNotFoundError(f"No encuentro {candidates_path}. Corre primero: python cli.py rank \"{video_path}\"")

    if out_dir.exists() and any(out_dir.glob("*.mp4")) and not getattr(args, "force", False):
        logger.info("Ya hay renders en %s (usa --force para re-generar). Saltando.", out_dir)
        return

    with open(candidates_path, encoding="utf-8") as f:
        candidates = json.load(f)["candidates"]

    if not candidates:
        logger.warning("candidates.json esta vacio, nada para renderizar.")
        return

    words: list[dict[str, Any]] = []
    if transcript_path.exists():
        with open(transcript_path, encoding="utf-8") as f:
            transcript = json.load(f)
        for seg in transcript.get("segments", []):
            words.extend(seg.get("words", []))
    else:
        logger.warning("No encuentro transcript.json, renderizo sin subtitulos quemados.")

    out_dir.mkdir(parents=True, exist_ok=True)

    for i, clip in enumerate(candidates, start=1):
        slug = slugify(clip.get("titulo_sugerido") or clip.get("hook") or f"clip{i}")
        base_name = f"{i:02d}_{slug}"
        ass_path = out_dir / f"{base_name}.ass"
        output_path = out_dir / f"{base_name}.mp4"

        logger.info("Renderizando clip %d/%d: %s ...", i, len(candidates), base_name)
        render_clip(video_path, clip, words, cfg, ass_path, output_path)
        logger.info("Render listo: %s", output_path)

    logger.info("Render completo: %d clips en %s", len(candidates), out_dir)
