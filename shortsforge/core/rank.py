"""STEP 5 — Merge overlapping candidates, compute final score, emit report."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from core.config import video_id_for
from core.models import ClipCandidate

logger = logging.getLogger("shortsforge.rank")


def _format_timestamp(seconds: float) -> str:
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _avg_audio_intensity(clip_start: float, clip_end: float, windows: list[dict]) -> float:
    overlapping = [w["intensity"] for w in windows if w["start"] < clip_end and clip_start < w["end"]]
    return sum(overlapping) / len(overlapping) if overlapping else 0.0


def _clips_overlap(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def _merge_overlapping(scored_clips: list[dict]) -> list[dict]:
    """Group time-overlapping clips (transitively) and keep only the highest-scored one per group."""
    ordered = sorted(scored_clips, key=lambda c: c["start"])
    groups: list[list[dict]] = []
    for clip in ordered:
        if groups and any(_clips_overlap(clip, member) for member in groups[-1]):
            groups[-1].append(clip)
        else:
            groups.append([clip])

    kept = []
    for group in groups:
        best = max(group, key=lambda c: c["final_score"])
        if len(group) > 1:
            logger.info(
                "Merge: %d clips solapados en %s-%s, me quedo con el de score %.1f ('%s')",
                len(group), _format_timestamp(best["start"]), _format_timestamp(best["end"]),
                best["final_score"], best["hook"][:50],
            )
        kept.append(best)
    return kept


def _write_report(report_path: Path, video_id: str, video_path: Path, candidates: list[dict]) -> None:
    lines = [f"# Candidatos a Short — {video_id}", ""]
    lines.append(f"Video fuente: `{video_path}`")
    lines.append(f"Total de candidatos: {len(candidates)}")
    lines.append("")

    for i, c in enumerate(candidates, start=1):
        ts_range = f"{_format_timestamp(c['start'])} - {_format_timestamp(c['end'])}"
        video_link = f"{video_path.resolve().as_uri()}#t={int(c['start'])}"
        lines.append(f"## {i}. [{ts_range}]({video_link}) — {c['tipo']} (score {c['final_score']:.1f}/100)")
        lines.append("")
        lines.append(f"**Titulo sugerido:** {c['titulo_sugerido']}")
        lines.append("")
        lines.append(f"**Hook:** {c['hook']}")
        lines.append("")
        lines.append(f"**Por que:** {c['razon']}")
        lines.append("")
        lines.append(f"**Corte sugerido:** {c['corte_sugerido_inicio']}")
        lines.append("")
        lines.append(f"_Duracion: {c['end'] - c['start']:.1f}s | score LLM: {c['score']:.0f} | intensidad audio: {c['audio_intensity']:.2f}_")
        lines.append("")
        lines.append("---")
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    video_path: Path = args.video
    video_id = video_id_for(video_path)
    video_dir = config["_data_dir"] / video_id
    clips_path = video_dir / "clips_detected.json"
    features_path = video_dir / "audio_features.json"
    candidates_path = video_dir / "candidates.json"
    report_path = config["_output_dir"] / video_id / "report.md"

    if not clips_path.exists():
        raise FileNotFoundError(f"No encuentro {clips_path}. Corre primero: python cli.py detect \"{video_path}\"")
    if not features_path.exists():
        raise FileNotFoundError(f"No encuentro {features_path}. Corre primero: python cli.py analyze \"{video_path}\"")

    if candidates_path.exists() and not getattr(args, "force", False):
        logger.info("candidates.json ya existe para '%s' (usa --force para re-generar). Saltando.", video_id)
        return

    with open(clips_path, encoding="utf-8") as f:
        detected = json.load(f)
    with open(features_path, encoding="utf-8") as f:
        features = json.load(f)

    cfg = config["rank"]
    windows = features["windows"]

    scored = []
    for raw_clip in detected.get("clips", []):
        clip = ClipCandidate.model_validate(raw_clip)
        audio_intensity = _avg_audio_intensity(clip.start, clip.end, windows)
        final_score = cfg["llm_weight"] * clip.score + cfg["audio_weight"] * (audio_intensity * 100)
        scored.append({
            **clip.model_dump(),
            "audio_intensity": round(audio_intensity, 4),
            "final_score": round(final_score, 2),
        })

    if not scored:
        logger.warning("No hay clips candidatos para rankear (clips_detected.json esta vacio).")
        with open(candidates_path, "w", encoding="utf-8") as f:
            json.dump({"candidates": []}, f, indent=2, ensure_ascii=False)
        _write_report(report_path, video_id, video_path, [])
        logger.info("Reporte vacio guardado: %s", report_path)
        return

    merged = _merge_overlapping(scored)
    merged.sort(key=lambda c: c["final_score"], reverse=True)

    logger.info("Ranking completo: %d candidatos detectados -> %d despues del merge de solapados.", len(scored), len(merged))

    with open(candidates_path, "w", encoding="utf-8") as f:
        json.dump({"candidates": merged}, f, indent=2, ensure_ascii=False)
    logger.info("Candidatos guardados: %s", candidates_path)

    _write_report(report_path, video_id, video_path, merged)
    logger.info("Reporte guardado: %s", report_path)
