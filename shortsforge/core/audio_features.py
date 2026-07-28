"""STEP 3 — Audio feature timeline (RMS energy, spectral flux, emotion peaks) via librosa."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from core.config import video_id_for

logger = logging.getLogger("shortsforge.audio_features")

HIGH_BAND_HZ = 2000.0          # rough band where laughter/shout energy concentrates
LOUD_THRESHOLD = 0.6           # normalized RMS threshold for "loud"
BRIGHT_THRESHOLD = 0.6         # normalized high-band energy threshold for "bright" (laugh/scream-like)
SUSTAIN_MIN_WINDOWS = 2        # consecutive windows required to flag laugh/scream (filters single blips)


def _normalize(values: np.ndarray) -> np.ndarray:
    vmin, vmax = float(values.min()), float(values.max())
    if vmax - vmin < 1e-9:
        return np.zeros_like(values)
    return (values - vmin) / (vmax - vmin)


def _sustain_filter(flags: np.ndarray, min_consecutive: int) -> np.ndarray:
    """Keep only runs of True that are at least min_consecutive windows long."""
    result = np.zeros_like(flags, dtype=bool)
    run_start = None
    for i, v in enumerate(flags):
        if v:
            if run_start is None:
                run_start = i
        elif run_start is not None:
            if i - run_start >= min_consecutive:
                result[run_start:i] = True
            run_start = None
    if run_start is not None and len(flags) - run_start >= min_consecutive:
        result[run_start:] = True
    return result


def compute_features(audio_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    window_seconds = float(cfg["window_seconds"])
    peak_percentile = float(cfg["peak_percentile"])

    logger.info("Cargando audio %s ...", audio_path.name)
    y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    total_duration = len(y) / sr
    window_samples = int(window_seconds * sr)
    n_windows = max(1, int(np.ceil(len(y) / window_samples)))
    logger.info("Duracion: %.1fs, %d ventanas de %.1fs", total_duration, n_windows, window_seconds)

    # RMS energy per window (vectorized: pad to a multiple of window_samples, reshape, sqrt(mean(x^2)))
    pad_len = n_windows * window_samples - len(y)
    y_padded = np.pad(y, (0, pad_len)) if pad_len > 0 else y
    rms = np.sqrt(np.mean(y_padded.reshape(n_windows, window_samples) ** 2, axis=1))

    # Spectral flux + high-band energy: small per-window STFT keeps memory bounded on long videos
    n_fft = min(1024, window_samples)
    hop_length = max(1, n_fft // 4)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    high_band_mask = freqs >= HIGH_BAND_HZ

    flux = np.zeros(n_windows)
    high_band_energy = np.zeros(n_windows)
    last_logged_pct = -1
    for i in range(n_windows):
        chunk = y[i * window_samples:(i + 1) * window_samples]
        if len(chunk) >= n_fft:
            mag = np.abs(librosa.stft(chunk, n_fft=n_fft, hop_length=hop_length))
            if mag.shape[1] > 1:
                diffs = np.clip(np.diff(mag, axis=1), 0, None)  # half-wave rectified flux
                flux[i] = np.mean(np.sqrt(np.sum(diffs ** 2, axis=0)))
            if high_band_mask.any():
                high_band_energy[i] = mag[high_band_mask].mean()

        pct = int((i + 1) / n_windows * 100)
        if pct >= last_logged_pct + 10:
            logger.info("Progreso: %d%% (%d/%d ventanas)", pct, i + 1, n_windows)
            last_logged_pct = pct

    rms_norm = _normalize(rms)
    flux_norm = _normalize(flux)
    high_band_norm = _normalize(high_band_energy)

    intensity = (rms_norm + flux_norm) / 2.0
    peak_threshold = float(np.percentile(intensity, peak_percentile))

    raw_laugh_scream = (rms_norm > LOUD_THRESHOLD) & (high_band_norm > BRIGHT_THRESHOLD)
    laugh_or_scream = _sustain_filter(raw_laugh_scream, SUSTAIN_MIN_WINDOWS)

    windows = []
    for i in range(n_windows):
        windows.append({
            "start": round(i * window_seconds, 3),
            "end": round(min((i + 1) * window_seconds, total_duration), 3),
            "rms": round(float(rms_norm[i]), 4),
            "spectral_flux": round(float(flux_norm[i]), 4),
            "high_band_energy": round(float(high_band_norm[i]), 4),
            "intensity": round(float(intensity[i]), 4),
            "is_emotion_peak": bool(intensity[i] >= peak_threshold),
            "is_laugh_or_scream": bool(laugh_or_scream[i]),
        })

    n_peaks = sum(w["is_emotion_peak"] for w in windows)
    n_laughs = sum(w["is_laugh_or_scream"] for w in windows)
    logger.info(
        "Picos de emocion (p%d): %d/%d ventanas. Laugh/scream heuristico: %d ventanas.",
        int(peak_percentile), n_peaks, n_windows, n_laughs,
    )

    return {
        "window_seconds": window_seconds,
        "peak_percentile": peak_percentile,
        "duration_seconds": round(total_duration, 3),
        "windows": windows,
    }


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    video_path: Path = args.video
    video_id = video_id_for(video_path)
    video_dir = config["_data_dir"] / video_id
    audio_path = video_dir / "audio.wav"
    metadata_path = video_dir / "metadata.json"
    features_path = video_dir / "audio_features.json"

    if not audio_path.exists():
        raise FileNotFoundError(
            f"No encuentro {audio_path}. Corre primero: python cli.py ingest \"{video_path}\""
        )

    if features_path.exists() and not getattr(args, "force", False):
        logger.info("audio_features.json ya existe para '%s' (usa --force para re-generar). Saltando.", video_id)
        return

    result = compute_features(audio_path, config["audio_features"])

    # audio.wav may start partway into the source video (analysis range from STEP 1);
    # shift window timestamps back to absolute video time, same reasoning as transcribe.py.
    analysis_start = 0.0
    if metadata_path.exists():
        analysis_start = json.loads(metadata_path.read_text(encoding="utf-8")).get("analysis_start", 0.0)
    if analysis_start:
        for w in result["windows"]:
            w["start"] += analysis_start
            w["end"] += analysis_start

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info("Features guardadas: %s", features_path)
