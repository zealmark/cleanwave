"""
Source-specific processing profiles.

Each profile tunes the MMM preserving_sanitize() flags and adds
a pedalboard EQ chain targeting the known artifact frequencies
for that particular AI generator.

Reference findings:
  Suno   — metallic sheen at 4.5–7 kHz, over-quantised stereo width
  Udio   — similar sheen 4–6 kHz, phase smear in high-mids
  ElevenLabs — sibilance 7–10 kHz, noise floor hiss in speech gaps
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class EQBand:
    freq: float        # centre frequency Hz
    gain_db: float     # negative = cut
    q: float           # bandwidth (higher = narrower)


@dataclass
class SourceProfile:
    name: str
    description: str

    # MMM preserving_sanitize() flags
    paranoid: bool = True
    phase_noise: bool = True
    phase_swirl: bool = True
    masked_hf_phase: bool = True
    micro_eq_flutter: bool = False
    hf_decorrelate: bool = True
    gated_resample_nudge: bool = True
    adaptive_transient: bool = True

    # Additional pedalboard EQ cuts applied after MMM
    eq_bands: List[EQBand] = field(default_factory=list)

    # Noise gate threshold (dB) — tighter for speech, looser for music
    gate_threshold_db: float = -45.0

    # Spectral median filter kernel size (bins) — smooths over-quantised bins
    spectral_median_kernel: int = 3

    # Native sample rate of the generator (Hz). Suno=32000 → hard cutoff at 16 kHz.
    # Used by V1 to set correct hf_rolloff_hz and by the detector to classify source.
    native_sample_rate: int = 44100


PROFILES: dict[str, SourceProfile] = {
    "suno": SourceProfile(
        name="suno",
        description="Suno v3/v4 — metallic sheen, over-quantised stereo",
        hf_decorrelate=True,
        micro_eq_flutter=True,
        gate_threshold_db=-45.0,
        spectral_median_kernel=3,
        native_sample_rate=32000,   # hard cutoff at 16 kHz (32000/2)
        eq_bands=[
            EQBand(freq=5000, gain_db=-3.5, q=0.8),   # main sheen band
            EQBand(freq=7500, gain_db=-2.0, q=1.2),   # upper harshness
            EQBand(freq=16000, gain_db=-1.5, q=2.0),  # HF watermark shelf
        ],
    ),
    "udio": SourceProfile(
        name="udio",
        description="Udio — phase smear, 4–6 kHz presence artifacts",
        hf_decorrelate=True,
        micro_eq_flutter=False,
        gate_threshold_db=-40.0,
        spectral_median_kernel=3,
        native_sample_rate=24000,   # hard cutoff at 12 kHz (24000/2)
        eq_bands=[
            EQBand(freq=4500, gain_db=-2.5, q=0.9),
            EQBand(freq=6000, gain_db=-2.0, q=1.0),
            EQBand(freq=15000, gain_db=-1.0, q=2.0),
        ],
    ),
    "elevenlabs": SourceProfile(
        name="elevenlabs",
        description="ElevenLabs TTS — sibilance peaks, gap noise floor hiss",
        hf_decorrelate=False,   # vocals — keep stereo intact
        micro_eq_flutter=False,
        gate_threshold_db=-50.0,  # tight gate kills gap hiss
        spectral_median_kernel=5,  # more smoothing for speech formants
        eq_bands=[
            EQBand(freq=7500, gain_db=-4.0, q=2.0),   # sibilance
            EQBand(freq=9500, gain_db=-2.5, q=1.5),   # upper sibilance
            EQBand(freq=12000, gain_db=-1.5, q=2.0),  # air harshness
        ],
    ),
    "generic": SourceProfile(
        name="generic",
        description="Unknown AI source — conservative defaults",
        paranoid=False,
        gate_threshold_db=-42.0,
        spectral_median_kernel=3,
        eq_bands=[
            EQBand(freq=5500, gain_db=-2.0, q=1.0),
            EQBand(freq=8000, gain_db=-1.5, q=1.5),
        ],
    ),
}


def get_profile(source: str) -> SourceProfile:
    return PROFILES.get(source.lower(), PROFILES["generic"])
