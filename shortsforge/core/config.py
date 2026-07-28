"""Config and environment loading shared by every subcommand."""

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"No encuentro config.yaml en {config_path}. "
            "Copia config.yaml al root del proyecto o pasa --config con la ruta correcta."
        )
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["_project_root"] = PROJECT_ROOT
    config["_data_dir"] = PROJECT_ROOT / config["project"]["data_dir"]
    config["_output_dir"] = PROJECT_ROOT / config["project"]["output_dir"]
    return config


def load_api_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Falta ANTHROPIC_API_KEY. Copia .env.example a .env y completa tu API key "
            "(https://console.anthropic.com/settings/keys)."
        )
    return api_key


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("filelock").setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)


def video_id_for(video_path: Path) -> str:
    """Stable id used as the subfolder name under data/ for a given source video."""
    return video_path.stem
