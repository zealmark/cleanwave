"""
AI music generator forensic fingerprint database — 2026 edition.

Sources:
  arXiv:2604.16254  (ArtifactNet / ArtifactBench)
  arXiv:2506.19108  (Deezer / ISMIR 2025 — deconvolution peak theory)
  arXiv:2606.08663  (Probing Token Spaces — codec clustering)

Each profile describes the known forensic signature of a generator:
  native_sr          — native model output sample rate
  cutoff_hz          — expected hard spectral cutoff (native_sr / 2), None if no hard cutoff
  cutoff_tol         — ±Hz tolerance for cutoff matching
  peak_spacing_hz    — deconvolution peak spacing = native_sr / (2 × decoder_stride), None if unknown
  peak_spacing_tol   — ±Hz tolerance for peak spacing match
  sibilance          — True if strong 7–10 kHz sibilance peak expected (TTS/ElevenLabs)
  timing_cv_max      — maximum expected timing CV (tighter = more quantized)
  family             — canonical source family name returned in classify results
  preset             — CleanWave preset key to use for this generator
  notes              — brief forensic notes
"""

from __future__ import annotations

GENERATOR_PROFILES: dict[str, dict] = {

    # ── Suno ──────────────────────────────────────────────────────────────────
    # EnCodec-based, 32 kHz native → 16 kHz hard cutoff; decoder stride=8
    # Peak spacing: 32000 / (2 × 8) = 2000 Hz
    "suno_v4": {
        "display":          "Suno v4",
        "family":           "suno",
        "native_sr":        32000,
        "cutoff_hz":        16000,
        "cutoff_tol":       600,
        "peak_spacing_hz":  2000,
        "peak_spacing_tol": 250,
        "sibilance":        False,
        "timing_cv_max":    0.07,
        "preset":           "suno",
        "notes":            "Most common Suno export; cutoff at 16 kHz, very clean floor",
    },
    "suno_v3": {
        "display":          "Suno v3 / v3.5",
        "family":           "suno",
        "native_sr":        32000,
        "cutoff_hz":        16000,
        "cutoff_tol":       700,
        "peak_spacing_hz":  2000,
        "peak_spacing_tol": 300,
        "sibilance":        False,
        "timing_cv_max":    0.06,
        "preset":           "suno",
        "notes":            "Slightly lower timing CV than v4; same codec architecture",
    },

    # ── Udio ──────────────────────────────────────────────────────────────────
    # 24 kHz native → 12 kHz cutoff; own codec, stride estimated ~8
    # Peak spacing: 24000 / (2 × 8) = 1500 Hz
    "udio_v1": {
        "display":          "Udio v1 / v1.1",
        "family":           "udio",
        "native_sr":        24000,
        "cutoff_hz":        12000,
        "cutoff_tol":       500,
        "peak_spacing_hz":  1500,
        "peak_spacing_tol": 200,
        "sibilance":        False,
        "timing_cv_max":    0.08,
        "preset":           "udio",
        "notes":            "12 kHz cutoff is the key tell; peak spacing distinguishes from MusicGen",
    },

    # ── MusicGen (Meta) ───────────────────────────────────────────────────────
    # EnCodec 24 kHz → 12 kHz cutoff; stride=8 same as Udio — distinguish by timing CV
    "musicgen": {
        "display":          "MusicGen (Meta)",
        "family":           "musicgen",
        "native_sr":        24000,
        "cutoff_hz":        12000,
        "cutoff_tol":       600,
        "peak_spacing_hz":  1500,
        "peak_spacing_tol": 300,
        "sibilance":        False,
        "timing_cv_max":    0.11,   # slightly looser timing than Udio
        "preset":           "musicgen",
        "notes":            "Same cutoff as Udio; higher timing CV and noisier floor distinguishes it",
    },

    # ── Stable Audio (Stability AI) ───────────────────────────────────────────
    # Latent diffusion, 44.1 kHz native; VAE decoder stride≈8 → peaks at ~2756 Hz
    # No hard cutoff (full bandwidth)
    "stable_audio": {
        "display":          "Stable Audio",
        "family":           "stable_audio",
        "native_sr":        44100,
        "cutoff_hz":        None,
        "cutoff_tol":       0,
        "peak_spacing_hz":  2756,   # 44100 / (2 × 8) ≈ 2756
        "peak_spacing_tol": 400,
        "sibilance":        False,
        "timing_cv_max":    0.13,
        "preset":           "stable_audio",
        "notes":            "No hard cutoff; VAE decoder peaks distinguish from human audio",
    },

    # ── ElevenLabs ───────────────────────────────────────────────────────────
    # TTS / music; 44.1 kHz, very clean silence, strong sibilance 7–10 kHz
    "elevenlabs": {
        "display":          "ElevenLabs",
        "family":           "elevenlabs",
        "native_sr":        44100,
        "cutoff_hz":        None,
        "cutoff_tol":       0,
        "peak_spacing_hz":  None,
        "peak_spacing_tol": 0,
        "sibilance":        True,
        "timing_cv_max":    0.04,   # very rigid timing (TTS)
        "preset":           "elevenlabs",
        "notes":            "Sibilance peak + ultra-rigid timing + pristine silence floor",
    },

    # ── Riffusion ────────────────────────────────────────────────────────────
    # Spectrogram diffusion, 22.05 kHz → 11 kHz cutoff; stride~8
    "riffusion": {
        "display":          "Riffusion",
        "family":           "riffusion",
        "native_sr":        22050,
        "cutoff_hz":        11025,
        "cutoff_tol":       400,
        "peak_spacing_hz":  1378,   # 22050 / (2 × 8) ≈ 1378
        "peak_spacing_tol": 200,
        "sibilance":        False,
        "timing_cv_max":    0.16,   # diffusion = less quantized timing
        "preset":           "riffusion",
        "notes":            "Lowest cutoff of common generators; spectrogram diffusion artifacts",
    },

    # ── Sonauto ──────────────────────────────────────────────────────────────
    "sonauto": {
        "display":          "Sonauto",
        "family":           "sonauto",
        "native_sr":        44100,
        "cutoff_hz":        None,
        "cutoff_tol":       0,
        "peak_spacing_hz":  None,
        "peak_spacing_tol": 0,
        "sibilance":        False,
        "timing_cv_max":    0.10,
        "preset":           "stable_audio",
        "notes":            "Full bandwidth; fingerprint similar to Stable Audio family",
    },

    # ── Mureka ───────────────────────────────────────────────────────────────
    "mureka": {
        "display":          "Mureka",
        "family":           "mureka",
        "native_sr":        44100,
        "cutoff_hz":        None,
        "cutoff_tol":       0,
        "peak_spacing_hz":  None,
        "peak_spacing_tol": 0,
        "sibilance":        False,
        "timing_cv_max":    0.09,
        "preset":           "generic",
        "notes":            "Chinese generator; full bandwidth, codec fingerprint unclear as of 2026",
    },

    # ── DiffRhythm ───────────────────────────────────────────────────────────
    "diffrhythm": {
        "display":          "DiffRhythm",
        "family":           "diffrhythm",
        "native_sr":        44100,
        "cutoff_hz":        None,
        "cutoff_tol":       0,
        "peak_spacing_hz":  2756,
        "peak_spacing_tol": 400,
        "sibilance":        False,
        "timing_cv_max":    0.06,   # rhythm-focused: tight timing
        "preset":           "generic",
        "notes":            "44.1 kHz; rhythm-quantized → very low timing CV",
    },

    # ── Yue (YuE) ────────────────────────────────────────────────────────────
    "yue": {
        "display":          "Yue (YuE)",
        "family":           "yue",
        "native_sr":        24000,
        "cutoff_hz":        12000,
        "cutoff_tol":       600,
        "peak_spacing_hz":  1500,
        "peak_spacing_tol": 300,
        "sibilance":        False,
        "timing_cv_max":    0.09,
        "preset":           "udio",
        "notes":            "24 kHz codec; shares cutoff with Udio/MusicGen family",
    },

    # ── Seed Music (ByteDance) ────────────────────────────────────────────────
    "seed_music": {
        "display":          "Seed Music (ByteDance)",
        "family":           "seed_music",
        "native_sr":        24000,
        "cutoff_hz":        12000,
        "cutoff_tol":       600,
        "peak_spacing_hz":  1500,
        "peak_spacing_tol": 300,
        "sibilance":        False,
        "timing_cv_max":    0.08,
        "preset":           "udio",
        "notes":            "ByteDance; 24 kHz codec similar to MusicGen/Udio family",
    },
}

# Generators grouped by their hard-cutoff frequency (for fast pre-filtering)
_BY_CUTOFF: dict[int, list[str]] = {}
for _gid, _gp in GENERATOR_PROFILES.items():
    if _gp["cutoff_hz"] is not None:
        _BY_CUTOFF.setdefault(_gp["cutoff_hz"], []).append(_gid)

# Metadata keywords → family names (for _check_metadata fast path)
META_KEYWORDS: dict[str, str] = {
    "suno":         "suno",
    "suno.ai":      "suno",
    "udio":         "udio",
    "udio.com":     "udio",
    "elevenlabs":   "elevenlabs",
    "eleven labs":  "elevenlabs",
    "elevenlabs.io":"elevenlabs",
    "musicgen":     "musicgen",
    "stable audio": "stable_audio",
    "stableaudio":  "stable_audio",
    "riffusion":    "riffusion",
    "sonauto":      "sonauto",
    "mureka":       "mureka",
    "diffrhythm":   "diffrhythm",
    "yue":          "yue",
    "seed music":   "seed_music",
    "aiva":         "generic",
    "soundraw":     "generic",
}

# Family → best representative generator_id (for metadata-based fast path)
FAMILY_REPRESENTATIVE: dict[str, str] = {
    "suno":         "suno_v4",
    "udio":         "udio_v1",
    "musicgen":     "musicgen",
    "stable_audio": "stable_audio",
    "elevenlabs":   "elevenlabs",
    "riffusion":    "riffusion",
    "sonauto":      "sonauto",
    "mureka":       "mureka",
    "diffrhythm":   "diffrhythm",
    "yue":          "yue",
    "seed_music":   "seed_music",
    "generic":      "generic",
}
