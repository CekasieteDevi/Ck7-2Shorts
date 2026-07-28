"""STEP 4 — LLM clip detection via Claude Code CLI headless mode (`claude -p`).

Sends the full transcript (plus a compact summary of audio energy peaks from STEP 3)
to Claude in as few calls as possible, asking it to identify clip candidates directly.
See core/llm.py for why this uses the Claude Code CLI instead of the Anthropic API.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from core import llm
from core.config import video_id_for
from core.models import CLIP_JSON_SCHEMA, DetectionResponse

logger = logging.getLogger("shortsforge.detect")


def _merge_ranges(windows: list[dict], key: str) -> list[tuple[float, float]]:
    ranges = []
    start = None
    prev_end = None
    for w in windows:
        if w[key]:
            if start is None:
                start = w["start"]
            prev_end = w["end"]
        elif start is not None:
            ranges.append((start, prev_end))
            start = None
    if start is not None:
        ranges.append((start, prev_end))
    return ranges


def _split_into_chunks(segments: list[dict], max_chars: int, overlap_seconds: float) -> list[list[dict]]:
    if not segments:
        return []

    raw_chunks: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0
    for seg in segments:
        seg_chars = len(seg["text"])
        if current and current_chars + seg_chars > max_chars:
            raw_chunks.append(current)
            current = []
            current_chars = 0
        current.append(seg)
        current_chars += seg_chars
    if current:
        raw_chunks.append(current)

    if len(raw_chunks) <= 1:
        return raw_chunks

    with_overlap = []
    for i, chunk in enumerate(raw_chunks):
        extended = list(chunk)
        if i > 0:
            boundary = chunk[0]["start"]
            extra = [s for s in raw_chunks[i - 1] if s["end"] >= boundary - overlap_seconds]
            extended = extra + extended
        with_overlap.append(extended)
    return with_overlap


def _load_patterns_block(data_dir: Path) -> str:
    patterns_path = data_dir / "patterns.md"
    if not patterns_path.exists():
        return ""
    content = patterns_path.read_text(encoding="utf-8").strip()
    if not content:
        return ""
    return f"\n\nPatrones aprendidos de shorts virales de referencia (STEP 8, usalos como guia, no como regla rigida):\n{content}"


def _build_prompt(chunk_segments: list[dict], peaks_block: str, laughs_block: str, patterns_block: str, cfg: dict[str, Any]) -> str:
    transcript_block = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}s] {s['text']}" for s in chunk_segments)
    return f"""Sos un editor experto en encontrar momentos cortables (shorts) de videos de gameplay en espanol.

Tu tarea es identificar TODOS los momentos con potencial real de convertirse en un short (YouTube Shorts / TikTok / Reels) dentro de esta transcripcion.

Tipos de momento a buscar:
- clutch: jugada decisiva o de alta habilidad
- fail: error comico o fracaso notorio
- reaccion: reaccion genuina y fuerte (sorpresa, enojo, alegria)
- humor: chiste o comentario gracioso
- informativo: dato, tip o insight sorprendente/util

Reglas duras:
- Cada clip debe durar entre {cfg["clip_min_seconds"]} y {cfg["clip_max_seconds"]} segundos.
- El hook (lo que engancha) tiene que estar en los primeros 3 segundos del clip.
- El corte debe arrancar EN el momento de tension/interes, no antes -- nada de contexto muerto al principio.
- Los timestamps (start/end) tienen que ser los reales de la transcripcion de abajo, en segundos, no inventados.
- Si un tramo no tiene ningun momento con potencial real, no inventes clips ahi. Es mejor devolver pocos clips buenos que muchos mediocres.

Transcripcion (formato [inicio-fin en segundos] texto):
{transcript_block}

Picos de energia de audio detectados en este tramo (posibles reacciones fuertes):
{peaks_block}

Ventanas marcadas como risa/grito por heuristica de audio:
{laughs_block}
{patterns_block}

Devolve los clips ordenados por score descendente."""


def _confirm_cost(estimated_usd: float, threshold: float, auto_yes: bool) -> None:
    if estimated_usd <= threshold:
        return
    logger.info(
        "Costo estimado (referencial -- tu plan Pro no te cobra esto por separado, "
        "pero da una idea de cuanta cuota va a consumir): ~$%.2f",
        estimated_usd,
    )
    if auto_yes:
        return
    answer = input(f"Esto va a consumir cuota equivalente a ~${estimated_usd:.2f}. Continuar? [y/N] ").strip().lstrip("﻿").lower()
    if answer not in ("y", "yes", "s", "si"):
        raise RuntimeError("Deteccion cancelada por el usuario.")


def build_prompts(config: dict[str, Any], video_dir: Path) -> list[str]:
    """Everything needed to know the prompts (and thus estimate cost) without calling
    the LLM -- shared by run() and the web UI's pre-flight cost estimate."""
    transcript_path = video_dir / "transcript.json"
    features_path = video_dir / "audio_features.json"
    if not transcript_path.exists():
        raise FileNotFoundError(f"No encuentro {transcript_path}. Corre primero el STEP 2 (transcribe).")
    if not features_path.exists():
        raise FileNotFoundError(f"No encuentro {features_path}. Corre primero el STEP 3 (analyze).")

    cfg = config["detect"]
    with open(transcript_path, encoding="utf-8") as f:
        transcript = json.load(f)
    with open(features_path, encoding="utf-8") as f:
        features = json.load(f)

    segments = transcript.get("segments", [])
    if not segments:
        return []

    peaks = _merge_ranges(features["windows"], "is_emotion_peak")
    laughs = _merge_ranges(features["windows"], "is_laugh_or_scream")
    peaks_block = ", ".join(f"{s:.1f}s-{e:.1f}s" for s, e in peaks) or "(ninguno)"
    laughs_block = ", ".join(f"{s:.1f}s-{e:.1f}s" for s, e in laughs) or "(ninguno)"

    patterns_block = _load_patterns_block(config["_data_dir"])

    max_chars = int(cfg["max_input_tokens_per_call"] * llm.CHARS_PER_TOKEN_ESTIMATE * 0.7)
    chunks = _split_into_chunks(segments, max_chars, cfg["chunk_overlap_seconds"])
    return [_build_prompt(chunk, peaks_block, laughs_block, patterns_block, cfg) for chunk in chunks]


def estimate_cost(config: dict[str, Any], video_dir: Path) -> tuple[float, int]:
    """(estimated_shadow_cost_usd, n_calls) for detecting on this video, without calling the LLM."""
    prompts = build_prompts(config, video_dir)
    model = config["detect"]["model"]
    return sum(llm.estimate_cost_usd(p, model) for p in prompts), len(prompts)


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    video_path: Path = args.video
    video_id = video_id_for(video_path)
    video_dir = config["_data_dir"] / video_id
    output_path = video_dir / "clips_detected.json"

    if output_path.exists() and not getattr(args, "force", False):
        logger.info("clips_detected.json ya existe para '%s' (usa --force para re-generar). Saltando.", video_id)
        return

    cfg = config["detect"]
    llm.check_claude_cli()

    prompts = build_prompts(config, video_dir)
    if not prompts:
        logger.warning("Transcript sin segmentos, no hay nada para detectar.")
        _write_output(output_path, cfg["model"], [], 0, 0.0)
        return

    if config["_data_dir"].joinpath("patterns.md").exists():
        logger.info("Usando patrones aprendidos de data/patterns.md como contexto extra.")

    logger.info("Transcript dividido en %d llamada(s) a Claude Code.", len(prompts))

    total_estimated = sum(llm.estimate_cost_usd(p, cfg["model"]) for p in prompts)
    _confirm_cost(total_estimated, cfg["cost_confirmation_threshold_usd"], getattr(args, "yes", False))

    all_clips = []
    total_shadow_cost = 0.0
    for i, prompt in enumerate(prompts, start=1):
        logger.info("Analizando bloque %d/%d con modelo '%s'...", i, len(prompts), cfg["model"])
        structured, shadow_cost = llm.complete_json(
            prompt, model=cfg["model"], json_schema=CLIP_JSON_SCHEMA, timeout_seconds=cfg["timeout_seconds"],
        )
        total_shadow_cost += shadow_cost

        try:
            parsed = DetectionResponse.model_validate(structured)
        except Exception as e:
            raise llm.LLMError(f"El bloque {i} devolvio datos que no matchean el esquema esperado: {e}") from e

        for clip in parsed.clips:
            if not (cfg["clip_min_seconds"] <= clip.duration <= cfg["clip_max_seconds"]):
                logger.warning("Descarto clip fuera de rango de duracion (%.1fs): %s", clip.duration, clip.hook[:60])
                continue
            all_clips.append(clip)

        logger.info("Bloque %d/%d: %d clips (costo referencial ~$%.3f)", i, len(prompts), len(parsed.clips), shadow_cost)

    logger.info("Deteccion completa: %d clips candidatos (costo referencial total: ~$%.2f)", len(all_clips), total_shadow_cost)
    _write_output(output_path, cfg["model"], all_clips, len(prompts), total_shadow_cost)


def _write_output(path: Path, model: str, clips: list, n_chunks: int, shadow_cost_usd: float) -> None:
    result = {
        "model": model,
        "n_chunks": n_chunks,
        "shadow_cost_usd": round(shadow_cost_usd, 4),
        "clips": [c.model_dump() if hasattr(c, "model_dump") else c for c in clips],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info("Clips detectados guardados: %s", path)
