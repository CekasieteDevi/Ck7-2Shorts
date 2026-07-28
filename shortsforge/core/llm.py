"""Thin wrapper around the Claude Code CLI (`claude -p`) used as the LLM backend for
detect.py (STEP 4) and research.py (STEP 8), instead of paying for the Anthropic API
directly. This piggybacks on the user's Claude Code subscription (Pro/Max) quota rather
than metered per-token billing.

Requires Claude Code to be installed and already logged in (`claude` on PATH).
"""

import json
import logging
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("shortsforge.llm")

CLAUDE_NOT_FOUND_HINT = (
    "No encuentro el comando 'claude' (Claude Code CLI) en el PATH.\n"
    "Instalalo y logueate: https://docs.claude.com/claude-code"
)

# Rough per-token pricing used only to estimate a "shadow cost" before calling, so we can
# warn before burning a lot of subscription quota on one call. Not an actual charge on a
# Pro/Max plan; treat as an order-of-magnitude signal, not a bill.
ESTIMATED_PRICE_PER_M_INPUT_TOKENS = {"haiku": 1.0, "sonnet": 3.0, "opus": 15.0}
ESTIMATED_PRICE_PER_M_OUTPUT_TOKENS = {"haiku": 5.0, "sonnet": 15.0, "opus": 75.0}
CHARS_PER_TOKEN_ESTIMATE = 4.0


class LLMError(RuntimeError):
    pass


def _resolve_windows_shim(shim_path: str) -> str:
    """On Windows, npm installs `claude` as a .cmd shim wrapping a real .exe. Invoking
    the shim through subprocess routes args through cmd.exe's own parser, which mangles
    multi-line/quote-heavy prompts (and caps command length far lower). Resolve straight
    to the wrapped .exe so args go through CreateProcess untouched."""
    if not shim_path.lower().endswith(".cmd"):
        return shim_path
    try:
        content = Path(shim_path).read_text(encoding="utf-8", errors="ignore")
        match = re.search(r'"%dp0%\\(.+?)"', content)
        if match:
            real_exe = Path(shim_path).parent / match.group(1)
            if real_exe.exists():
                return str(real_exe)
    except OSError:
        pass
    return shim_path


def _claude_executable() -> str:
    path = shutil.which("claude")
    if path is None:
        raise LLMError(CLAUDE_NOT_FOUND_HINT)
    return _resolve_windows_shim(path)


def check_claude_cli() -> None:
    _claude_executable()


def estimate_cost_usd(prompt: str, model: str, estimated_output_tokens: int = 2000) -> float:
    input_tokens = len(prompt) / CHARS_PER_TOKEN_ESTIMATE
    price_in = ESTIMATED_PRICE_PER_M_INPUT_TOKENS.get(model, 3.0)
    price_out = ESTIMATED_PRICE_PER_M_OUTPUT_TOKENS.get(model, 15.0)
    return (input_tokens / 1e6) * price_in + (estimated_output_tokens / 1e6) * price_out


def complete_json(
    prompt: str,
    model: str,
    json_schema: dict[str, Any],
    system: str | None = None,
    max_retries: int = 3,
    timeout_seconds: int = 300,
    allow_read_tool: bool = False,
) -> tuple[dict[str, Any], float]:
    """Run one headless Claude Code call constrained to json_schema.

    Returns (structured_output, shadow_cost_usd). Retries with backoff on transient
    failures (non-zero exit, timeout, is_error, missing structured_output).

    allow_read_tool=True enables (and pre-authorizes) the Read tool, so the prompt can
    reference local image file paths for Claude to view -- used by research.py's
    multimodal frame analysis (STEP 8). Read can view images as well as text files.
    """
    claude_bin = _claude_executable()

    cmd = [
        claude_bin, "-p", prompt,
        "--model", model,
        "--output-format", "json",
        "--no-session-persistence",
        "--exclude-dynamic-system-prompt-sections",
        "--json-schema", json.dumps(json_schema),
    ]
    if allow_read_tool:
        cmd += ["--tools", "Read", "--allowedTools", "Read"]
    else:
        cmd += ["--tools", ""]
    if system:
        cmd += ["--append-system-prompt", system]

    last_error = "desconocido"
    for attempt in range(1, max_retries + 1):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds, encoding="utf-8")
        except subprocess.TimeoutExpired:
            last_error = f"timeout despues de {timeout_seconds}s"
            logger.warning("Intento %d/%d fallo (%s), reintentando...", attempt, max_retries, last_error)
            time.sleep(2 ** attempt)
            continue

        if result.returncode != 0:
            last_error = (result.stderr or result.stdout).strip()[:500]
            logger.warning("Intento %d/%d fallo (exit %d: %s), reintentando...", attempt, max_retries, result.returncode, last_error)
            time.sleep(2 ** attempt)
            continue

        try:
            envelope = json.loads(result.stdout)
        except json.JSONDecodeError as e:
            last_error = f"salida no es JSON valido: {e}"
            logger.warning("Intento %d/%d fallo (%s), reintentando...", attempt, max_retries, last_error)
            time.sleep(2 ** attempt)
            continue

        if envelope.get("is_error"):
            last_error = envelope.get("result", "error desconocido de Claude Code")
            logger.warning("Intento %d/%d fallo (%s), reintentando...", attempt, max_retries, last_error)
            time.sleep(2 ** attempt)
            continue

        structured = envelope.get("structured_output")
        if structured is None:
            last_error = "la respuesta no incluyo structured_output valido segun el json_schema"
            logger.warning("Intento %d/%d fallo (%s), reintentando...", attempt, max_retries, last_error)
            time.sleep(2 ** attempt)
            continue

        return structured, float(envelope.get("total_cost_usd", 0.0))

    raise LLMError(f"Fallaron {max_retries} intentos llamando a Claude Code CLI: {last_error}")
