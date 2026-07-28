"""ShortsForge CLI entrypoint.

Usage:
    python cli.py <subcommand> [options]

Run `python cli.py <subcommand> --help` for options specific to each step.
"""

import argparse
import logging
import sys
from pathlib import Path

from core import audio_features, detect, export, ingest, rank, render, research, transcribe
from core.config import load_config, setup_logging
from ui import server as ui_server

logger = logging.getLogger("shortsforge")


def _add_video_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("video", type=Path, help="Ruta al video de entrada (mp4/mkv)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shortsforge", description="Genera candidatos a Shorts a partir de gameplay largo.")
    parser.add_argument("--config", type=Path, default=None, help="Ruta a config.yaml (default: ./config.yaml)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Logging en modo debug")

    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="STEP 1: extraer audio y metadata del video")
    _add_video_arg(p_ingest)
    p_ingest.add_argument("--force", action="store_true", help="Re-generar aunque ya exista audio.wav/metadata.json")
    p_ingest.add_argument("--start", type=float, default=None, help="Analizar solo desde este segundo (default: 0)")
    p_ingest.add_argument("--end", type=float, default=None, help="Analizar solo hasta este segundo (default: duracion total)")
    p_ingest.set_defaults(func=ingest.run)

    p_transcribe = sub.add_parser("transcribe", help="STEP 2: transcribir audio con faster-whisper")
    _add_video_arg(p_transcribe)
    p_transcribe.add_argument("--force", action="store_true", help="Re-transcribir aunque ya exista transcript.json")
    p_transcribe.set_defaults(func=transcribe.run)

    p_analyze = sub.add_parser("analyze", help="STEP 3: features de audio (energia, picos)")
    _add_video_arg(p_analyze)
    p_analyze.add_argument("--force", action="store_true", help="Re-generar aunque ya exista audio_features.json")
    p_analyze.set_defaults(func=audio_features.run)

    p_detect = sub.add_parser("detect", help="STEP 4: deteccion de clips via LLM (Claude Code CLI)")
    _add_video_arg(p_detect)
    p_detect.add_argument("--yes", action="store_true", help="No pedir confirmacion de costo estimado antes de llamar al LLM")
    p_detect.add_argument("--force", action="store_true", help="Re-generar aunque ya exista clips_detected.json")
    p_detect.set_defaults(func=detect.run)

    p_rank = sub.add_parser("rank", help="STEP 5: merge y ranking de candidatos")
    _add_video_arg(p_rank)
    p_rank.add_argument("--force", action="store_true", help="Re-generar aunque ya exista candidates.json")
    p_rank.set_defaults(func=rank.run)

    p_export = sub.add_parser("export", help="STEP 6: exportar FCPXML / EDL / SRT para DaVinci Resolve")
    _add_video_arg(p_export)
    p_export.add_argument("--force", action="store_true", help="Re-generar aunque ya existan exports")
    p_export.set_defaults(func=export.run)

    p_render = sub.add_parser("render", help="STEP 7 (opcional): renderizar clips finales 9:16 con subtitulos")
    _add_video_arg(p_render)
    p_render.add_argument("--force", action="store_true", help="Re-renderizar aunque ya existan renders")
    p_render.set_defaults(func=render.run)

    p_research = sub.add_parser("research", help="STEP 8 (opcional): analizar shorts virales de referencia")
    p_research.add_argument("urls", nargs="+", help="URLs de shorts a analizar")
    p_research.add_argument("--force", action="store_true", help="Re-analizar aunque ya exista analysis.json para ese short")
    p_research.set_defaults(func=research.run)

    p_pipeline = sub.add_parser("pipeline", help="Correr ingest -> transcribe -> analyze -> detect -> rank -> export en secuencia")
    _add_video_arg(p_pipeline)
    p_pipeline.add_argument("--yes", action="store_true", help="No pedir confirmacion de costo antes de la pasada 2 de detect")
    p_pipeline.add_argument("--skip", nargs="*", default=[], choices=["ingest", "transcribe", "analyze", "detect", "rank", "export"], help="Steps a saltear")
    p_pipeline.add_argument("--start", type=float, default=None, help="Analizar solo desde este segundo (default: 0)")
    p_pipeline.add_argument("--end", type=float, default=None, help="Analizar solo hasta este segundo (default: duracion total)")
    p_pipeline.set_defaults(func=None)  # handled separately in main()

    p_ui = sub.add_parser("ui", help="STEP 9: interfaz web local (sin comandos)")
    p_ui.add_argument("--port", type=int, default=8000, help="Puerto (default: 8000)")
    p_ui.add_argument("--no-browser", action="store_true", help="No abrir el navegador automaticamente")
    p_ui.set_defaults(func=ui_server.run)

    return parser


def run_pipeline(args: argparse.Namespace, config: dict) -> None:
    steps = [
        ("ingest", ingest.run),
        ("transcribe", transcribe.run),
        ("analyze", audio_features.run),
        ("detect", detect.run),
        ("rank", rank.run),
        ("export", export.run),
    ]
    for name, func in steps:
        if name in args.skip:
            logger.info("Saltando step: %s", name)
            continue
        logger.info("=== STEP: %s ===", name)
        func(args, config)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(args.verbose)

    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1

    try:
        if args.command == "pipeline":
            run_pipeline(args, config)
        else:
            args.func(args, config)
    except NotImplementedError as e:
        logger.error(str(e))
        return 1
    except (RuntimeError, FileNotFoundError) as e:
        logger.error(str(e))
        return 1
    except KeyboardInterrupt:
        logger.warning("Interrumpido por el usuario.")
        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
