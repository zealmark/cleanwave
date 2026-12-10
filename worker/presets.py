"""
Per-generator CleanWave processing presets.

Each preset is a dict of keyword arguments passed directly to process_job()
/ the Celery task. Parameters are tuned based on each generator's known
artifact profile (cutoff, codec, timing quantization, noise floor).

Sources:
  arXiv:2604.16254  (ArtifactNet — codec residual / HPSS signals)
  arXiv:2506.19108  (ISMIR 2025 — deconvolution peak suppression)
  arXiv:2606.08663  (Probing Token Spaces — codec clustering)
"""

from __future__ import annotations
from typing import Any

# ── Base defaults (mirrors process_job() / tasks.py defaults) ─────────────────
_BASE: dict[str, Any] = {
    "hf_notch":              True,
    "spectral_smooth":       True,
    "spectral_kernel":       3,
    "stereo_strength":       0.25,
    "stealth_level":         0,
    "use_undetectr":         True,
    "v1_spectral":           True,
    "v1_deconv_peaks":       True,
    "v1_rvq_dither":         True,
    "v2_timing":             True,
    "v2_tempo_drift":        True,
    "v3_metadata":           True,
    "v4_noise_floor":        True,
    "v5_dynamics":           True,
    "v6_timbral_variance":   True,
    "v7_micro_room":         True,
    "v8_harmonic_residual":  True,
    "spectral_scatter":      0.015,
    "spectral_flux":         0.008,
    "hf_rolloff_hz":         15800.0,
    "timing_jitter_ms":      8.0,
    "timing_fbm_correlation":0.70,
    "noise_floor_dbfs":      -75.0,
    "deconv_mad_threshold":  4.5,
    "tempo_drift_bpm":       1.2,
    "section_eq_db_range":   1.5,
    "room_mix":              0.012,
    "platform":              "spotify",
    "use_demucs":            False,
}

# ── Generator-specific overrides ─────────────────────────────────────────────
PRESETS: dict[str, dict[str, Any]] = {

    # ── Suno ─────────────────────────────────────────────────────────────────
    # Hard 16 kHz cutoff → rolloff just below to mask the cliff.
    # EnCodec stride=8 deconv peaks → aggressive suppression (lower threshold).
    # Very clean silence floor → more noise injection needed.
    # Rigid timing → more jitter + higher fBm correlation for natural drift.
    "suno": {
        **_BASE,
        "source":               "suno",
        "hf_rolloff_hz":        15800.0,
        "deconv_mad_threshold": 3.5,      # more aggressive — Suno peaks are strong
        "spectral_scatter":     0.018,
        "spectral_flux":        0.010,
        "timing_jitter_ms":     10.0,
        "timing_fbm_correlation":0.75,
        "v2_tempo_drift":       True,
        "tempo_drift_bpm":      1.5,
        "noise_floor_dbfs":     -72.0,    # floor is pristine → inject more
        "section_eq_db_range":  2.0,
        "room_mix":             0.015,
        "v8_harmonic_residual": True,     # ArtifactNet direct counter
    },

    # ── Udio ─────────────────────────────────────────────────────────────────
    # Hard 12 kHz cutoff → rolloff at 11.8 kHz.
    # Similar codec to Suno but different peak spacing → slightly less aggressive.
    # Slightly less clean silence floor than Suno.
    "udio": {
        **_BASE,
        "source":               "udio",
        "hf_rolloff_hz":        11800.0,
        "deconv_mad_threshold": 4.0,
        "spectral_scatter":     0.016,
        "spectral_flux":        0.009,
        "timing_jitter_ms":     9.0,
        "timing_fbm_correlation":0.72,
        "tempo_drift_bpm":      1.3,
        "noise_floor_dbfs":     -73.0,
        "section_eq_db_range":  1.8,
        "room_mix":             0.013,
        "v8_harmonic_residual": True,
    },

    # ── MusicGen (Meta EnCodec 24 kHz) ───────────────────────────────────────
    # Same 12 kHz cutoff as Udio. More timing variation than Suno/Udio.
    # Less aggressive deconv suppression needed (looser codebook).
    "musicgen": {
        **_BASE,
        "source":               "generic",
        "hf_rolloff_hz":        11800.0,
        "deconv_mad_threshold": 4.5,
        "spectral_scatter":     0.016,
        "spectral_flux":        0.009,
        "timing_jitter_ms":     8.0,
        "timing_fbm_correlation":0.65,
        "tempo_drift_bpm":      1.2,
        "noise_floor_dbfs":     -74.0,
        "section_eq_db_range":  1.5,
        "room_mix":             0.012,
        "v8_harmonic_residual": True,
    },

    # ── Stable Audio / Sonauto / DiffRhythm ──────────────────────────────────
    # No hard cutoff → don't roll off HF.
    # VAE decoder peaks at ~2756 Hz → different threshold.
    # More timing variation (diffusion) → moderate jitter.
    "stable_audio": {
        **_BASE,
        "source":               "generic",
        "hf_rolloff_hz":        20000.0,  # no hard cutoff — minimal rolloff
        "deconv_mad_threshold": 5.0,      # VAE peaks are subtler
        "spectral_scatter":     0.014,
        "spectral_flux":        0.008,
        "timing_jitter_ms":     7.0,
        "timing_fbm_correlation":0.60,
        "tempo_drift_bpm":      1.0,
        "noise_floor_dbfs":     -76.0,
        "section_eq_db_range":  1.3,
        "room_mix":             0.010,
        "v8_harmonic_residual": True,
    },

    # ── ElevenLabs ───────────────────────────────────────────────────────────
    # TTS architecture — ultra-rigid timing → maximum jitter.
    # Strong sibilance 7–10 kHz → spectral scatter in that range.
    # No hard cutoff. Ultra-clean silence floor.
    # Lower tempo drift (speech-based timing is different from music).
    "elevenlabs": {
        **_BASE,
        "source":               "elevenlabs",
        "hf_rolloff_hz":        20000.0,
        "deconv_mad_threshold": 5.0,
        "spectral_scatter":     0.022,    # target the 7–10 kHz sibilance peaks
        "spectral_flux":        0.012,
        "timing_jitter_ms":     6.0,      # less jitter — speech timing is complex
        "timing_fbm_correlation":0.80,    # high correlation = natural speech drift
        "v2_tempo_drift":       False,    # tempo drift doesn't apply to TTS
        "tempo_drift_bpm":      0.5,
        "noise_floor_dbfs":     -68.0,    # extremely clean → inject more noise
        "section_eq_db_range":  1.0,
        "room_mix":             0.018,    # more room to mask TTS dryness
        "v8_harmonic_residual": True,
    },

    # ── Riffusion ────────────────────────────────────────────────────────────
    # Spectrogram diffusion: hard 11 kHz cutoff.
    # Different artifact profile from EnCodec generators.
    "riffusion": {
        **_BASE,
        "source":               "generic",
        "hf_rolloff_hz":        10800.0,
        "deconv_mad_threshold": 4.0,
        "spectral_scatter":     0.015,
        "spectral_flux":        0.008,
        "timing_jitter_ms":     8.0,
        "timing_fbm_correlation":0.55,   # diffusion timing is less quantized
        "tempo_drift_bpm":      1.0,
        "noise_floor_dbfs":     -74.0,
        "section_eq_db_range":  1.5,
        "room_mix":             0.012,
        "v8_harmonic_residual": True,
    },

    # ── Generic / Unknown ────────────────────────────────────────────────────
    # Conservative defaults — broad-spectrum processing, no assumptions.
    "generic": {
        **_BASE,
        "source":               "generic",
    },
}


def get_preset(generator_id: str) -> dict[str, Any]:
    """
    Return a copy of the processing preset for the given generator ID.

    Falls back to the generator's family preset, then to 'generic'.

    Usage:
        from presets import get_preset
        kwargs = get_preset("suno_v4")
        process_audio.apply_async(kwargs={**kwargs, "job_id": job_id, "input_key": key})
    """
    from generator_db import GENERATOR_PROFILES

    # Direct match by generator_id family preset
    profile = GENERATOR_PROFILES.get(generator_id)
    if profile:
        preset_key = profile.get("preset", "generic")
        if preset_key in PRESETS:
            return dict(PRESETS[preset_key])

    # Try generator_id as a preset key directly (e.g. "suno", "udio")
    if generator_id in PRESETS:
        return dict(PRESETS[generator_id])

    return dict(PRESETS["generic"])


def list_presets() -> list[dict]:
    """Return a list of {id, display, family, preset} dicts for all generators."""
    from generator_db import GENERATOR_PROFILES
    return [
        {
            "id":      gid,
            "display": p["display"],
            "family":  p["family"],
            "preset":  p["preset"],
            "cutoff_hz": p["cutoff_hz"],
            "native_sr": p["native_sr"],
        }
        for gid, p in GENERATOR_PROFILES.items()
    ]
