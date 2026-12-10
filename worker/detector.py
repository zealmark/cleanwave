"""
Local AI audio detector.

Scores a track against six forensic signals derived from published research
(ISMIR 2025, ArtifactNet 2026, ACRCloud methodology) to estimate:
  - Overall AI probability (0.0–1.0)
  - Most likely generator (suno / udio / elevenlabs / generic / unknown)

No external API calls. Analysis runs in < 2 seconds on a typical track.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter


# ── Signal weights (must sum to 1.0) ────────────────────────────────────────
_WEIGHTS = {
    "deconv_peaks":    0.25,
    "hard_cutoff":     0.20,
    "timing_cv":       0.20,
    "phase_uniformity":0.15,
    "noise_floor":     0.10,
    "metadata":        0.10,
}

from generator_db import GENERATOR_PROFILES, META_KEYWORDS, FAMILY_REPRESENTATIVE

# Flat list of metadata keywords for fast tag scanning
_META_KEYWORDS = list(META_KEYWORDS.keys())


# ── Stem-specific signal weight profiles ────────────────────────────────────
# Each stem has a different forensic surface — weight the signals accordingly.
_STEM_WEIGHTS: dict[str, dict[str, float]] = {
    "drums": {
        "deconv_peaks":     0.20,
        "hard_cutoff":      0.05,
        "timing_cv":        0.45,   # drums: rigid timing is the key tell
        "phase_uniformity": 0.15,
        "noise_floor":      0.10,
        "metadata":         0.05,
    },
    "vocals": {
        "deconv_peaks":     0.20,
        "hard_cutoff":      0.15,
        "timing_cv":        0.25,   # breath-group timing matters for vocals
        "phase_uniformity": 0.25,   # RVQ phase artifacts clearer on isolated vocals
        "noise_floor":      0.10,
        "metadata":         0.05,
    },
    "bass": {
        "deconv_peaks":     0.40,   # bass range is where deconv peaks concentrate
        "hard_cutoff":      0.20,
        "timing_cv":        0.20,
        "phase_uniformity": 0.10,
        "noise_floor":      0.05,
        "metadata":         0.05,
    },
    "guitar": {
        "deconv_peaks":     0.25,
        "hard_cutoff":      0.15,
        "timing_cv":        0.20,
        "phase_uniformity": 0.20,
        "noise_floor":      0.15,
        "metadata":         0.05,
    },
    "piano": {
        "deconv_peaks":     0.25,
        "hard_cutoff":      0.15,
        "timing_cv":        0.20,
        "phase_uniformity": 0.20,
        "noise_floor":      0.15,
        "metadata":         0.05,
    },
    "other": {
        "deconv_peaks":     0.25,
        "hard_cutoff":      0.20,
        "timing_cv":        0.15,
        "phase_uniformity": 0.20,
        "noise_floor":      0.15,
        "metadata":         0.05,
    },
}


# ── Public API ───────────────────────────────────────────────────────────────

def analyze(audio_path: Path) -> dict:
    """
    Analyze an audio file and return AI detection scores and source classification.

    Returns:
        {
            "ai_score": float,            # 0.0–1.0
            "ai_label": str,              # "Not AI" | "Likely AI" | "AI Detected"
            "source": str,                # "suno" | "udio" | "elevenlabs" | "unknown"
            "source_confidence": float,
            "signals": { ... },
            "verdict": str,
        }
    """
    audio_path = Path(audio_path)

    # Load audio — mono, max 60s (enough for all signals)
    try:
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        audio_mono = audio.mean(axis=1)
        max_samples = sr * 60
        if len(audio_mono) > max_samples:
            audio_mono = audio_mono[:max_samples]
    except Exception as exc:
        return _error_result(f"Could not load audio: {exc}")

    # ── Compute each signal ──────────────────────────────────────────────────
    deconv_score  = _score_deconv_peaks(audio_mono, sr)
    cutoff_hz     = _detect_hard_cutoff(audio_mono, sr)
    cutoff_score  = _score_hard_cutoff(cutoff_hz, sr)
    timing_score  = _score_timing_cv(audio_mono, sr)
    phase_score   = _score_phase_uniformity(audio_mono, sr)
    floor_score   = _score_noise_floor(audio_mono, sr)
    meta_flagged  = _check_metadata(audio_path)
    meta_score    = 1.0 if meta_flagged else 0.0

    # ── Weighted AI score ────────────────────────────────────────────────────
    ai_score = (
        deconv_score  * _WEIGHTS["deconv_peaks"]    +
        cutoff_score  * _WEIGHTS["hard_cutoff"]      +
        timing_score  * _WEIGHTS["timing_cv"]        +
        phase_score   * _WEIGHTS["phase_uniformity"] +
        floor_score   * _WEIGHTS["noise_floor"]      +
        meta_score    * _WEIGHTS["metadata"]
    )
    ai_score = float(np.clip(ai_score, 0.0, 1.0))

    # ── Source classification ────────────────────────────────────────────────
    source, source_confidence, generator_id = _classify_source(
        cutoff_hz, audio_mono, sr, meta_flagged, audio_path
    )

    # ── Provenance (explicit markers outrank heuristics) ─────────────────────
    from provenance import analyze_provenance
    provenance = analyze_provenance(audio_path)
    if provenance["verdict"] in ("ai_declared", "watermark_found"):
        ai_score = max(ai_score, 0.95)
    hint = provenance.get("generator_hint")
    if hint and hint in FAMILY_REPRESENTATIVE:
        generator_id = FAMILY_REPRESENTATIVE[hint]
        source = hint
        source_confidence = 0.95 if provenance["verdict"] != "metadata_hint" else max(source_confidence, 0.85)

    # ── Label ────────────────────────────────────────────────────────────────
    if ai_score < 0.35:
        ai_label = "Not AI"
    elif ai_score < 0.65:
        ai_label = "Likely AI"
    else:
        ai_label = "AI Detected"

    verdict = _build_verdict(ai_label, source, generator_id, source_confidence, cutoff_hz, meta_flagged)

    # Preset recommendation from generator_db
    gen_profile = GENERATOR_PROFILES.get(generator_id, {})
    preset = gen_profile.get("preset", "generic")

    return {
        "ai_score":          round(ai_score, 3),
        "ai_label":          ai_label,
        "source":            source,
        "generator":         generator_id,
        "generator_display": gen_profile.get("display", generator_id.replace("_", " ").title()),
        "source_confidence": round(source_confidence, 3),
        "recommended_preset": preset,
        "provenance":        provenance,
        "signals": {
            "deconv_peaks":     round(deconv_score, 3),
            "hard_cutoff_hz":   int(cutoff_hz) if cutoff_hz is not None else None,
            "timing_cv":        round(timing_score, 3),
            "phase_uniformity": round(phase_score, 3),
            "noise_floor_clean":round(floor_score, 3),
            "metadata_flagged": meta_flagged,
        },
        "verdict": verdict,
    }


def analyze_stem(audio: np.ndarray, sr: int, stem_type: str) -> dict:
    """
    Analyze a single stem (already loaded as float32 array) with stem-specific weights.

    Args:
        audio:     Float32 stereo or mono ndarray.
        sr:        Sample rate.
        stem_type: One of drums / vocals / bass / guitar / piano / other.

    Returns same schema as analyze() but without source classification.
    """
    weights = _STEM_WEIGHTS.get(stem_type, _WEIGHTS)
    audio_mono = audio.mean(axis=1) if audio.ndim > 1 else audio

    # Use first 60s max
    audio_mono = audio_mono[: sr * 60]

    deconv_score = _score_deconv_peaks(audio_mono, sr)
    cutoff_hz    = _detect_hard_cutoff(audio_mono, sr)
    cutoff_score = _score_hard_cutoff(cutoff_hz, sr)
    timing_score = _score_timing_cv(audio_mono, sr)
    phase_score  = _score_phase_uniformity(audio_mono, sr)
    floor_score  = _score_noise_floor(audio_mono, sr)

    ai_score = float(np.clip(
        deconv_score  * weights["deconv_peaks"]    +
        cutoff_score  * weights["hard_cutoff"]     +
        timing_score  * weights["timing_cv"]       +
        phase_score   * weights["phase_uniformity"]+
        floor_score   * weights["noise_floor"],
        0.0, 1.0,
    ))

    if ai_score < 0.35:
        ai_label = "Not AI"
    elif ai_score < 0.65:
        ai_label = "Likely AI"
    else:
        ai_label = "AI Detected"

    return {
        "stem":      stem_type,
        "ai_score":  round(ai_score, 3),
        "ai_label":  ai_label,
        "signals": {
            "deconv_peaks":      round(deconv_score, 3),
            "hard_cutoff_hz":    int(cutoff_hz) if cutoff_hz is not None else None,
            "timing_cv":         round(timing_score, 3),
            "phase_uniformity":  round(phase_score, 3),
            "noise_floor_clean": round(floor_score, 3),
        },
    }


def analyze_stems_from_dir(stems_dir: Path) -> dict:
    """
    Load every *.wav in stems_dir and run analyze_stem on each.

    Returns:
        {
            "stems": {stem_name: {ai_score, ai_label, signals}, …},
            "mix_score": float,   # weighted average across stems
            "worst_stem": str,    # stem with highest AI score
        }
    """
    stems_dir = Path(stems_dir)
    results: dict[str, dict] = {}

    # Stem importance weights for mix_score (drums + vocals most detectable)
    _STEM_IMPORTANCE = {
        "drums": 0.30, "vocals": 0.25, "bass": 0.20,
        "guitar": 0.10, "piano": 0.10, "other": 0.05,
    }

    for wav in sorted(stems_dir.glob("*.wav")):
        stem_name = wav.stem
        try:
            audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            results[stem_name] = analyze_stem(audio, sr, stem_name)
        except Exception as exc:
            results[stem_name] = {"stem": stem_name, "ai_score": 0.0,
                                   "ai_label": "Error", "error": str(exc), "signals": {}}

    if not results:
        return {"stems": {}, "mix_score": 0.0, "worst_stem": None}

    # Weighted mix score
    total_w = 0.0
    mix_score = 0.0
    for name, r in results.items():
        w = _STEM_IMPORTANCE.get(name, 0.05)
        mix_score += r["ai_score"] * w
        total_w   += w
    if total_w > 0:
        mix_score /= total_w

    worst_stem = max(results, key=lambda n: results[n]["ai_score"])

    return {
        "stems":      results,
        "mix_score":  round(float(mix_score), 3),
        "worst_stem": worst_stem,
    }


# ── Signal scorers ───────────────────────────────────────────────────────────

def _score_deconv_peaks(audio: np.ndarray, sr: int) -> float:
    """
    Score based on narrow periodic spectral peaks from deconvolution layers.
    ISMIR 2025: these peaks are detectable at >99% accuracy.
    Returns 0.0 (no peaks) to 1.0 (many anomalous peaks).
    """
    n_fft, hop = 2048, 512
    D = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    profile = np.mean(np.abs(D), axis=1)

    local_med = median_filter(profile, size=96, mode="reflect")
    residual  = profile - local_med
    mad       = np.median(np.abs(residual - np.median(residual))) + 1e-9

    # Count bins > 4.5 × MAD (same threshold as processing)
    anomalous = np.sum(residual > 4.5 * mad)
    n_bins    = len(profile)

    # Normalise: 0 anomalous bins → 0.0; > 5% of bins anomalous → 1.0
    return float(np.clip(anomalous / (n_bins * 0.05), 0.0, 1.0))


def _detect_hard_cutoff(audio: np.ndarray, sr: int) -> Optional[float]:
    """
    Find the frequency of a hard spectral energy cutoff (AI generator artifact).
    Returns the cutoff frequency in Hz, or None if no hard cutoff found.
    """
    n_fft = 4096
    D = librosa.stft(audio, n_fft=n_fft, hop_length=1024)
    energy = np.mean(np.abs(D) ** 2, axis=1)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Smooth energy curve
    energy_sm = median_filter(energy, size=8, mode="reflect")
    energy_db  = 10 * np.log10(energy_sm + 1e-12)

    # Look for a drop > 15 dB within a 200 Hz sliding window
    # Only search from 8 kHz upwards (no false positives from bass rolloff)
    start_bin = np.searchsorted(freqs, 8000)
    max_bin   = np.searchsorted(freqs, sr / 2 - 500)

    best_hz   = None
    best_drop = 0.0

    for i in range(start_bin, max_bin - 4):
        # Compare mean of 4 bins below vs 4 bins above
        below = np.mean(energy_db[max(0, i-4):i])
        above = np.mean(energy_db[i:i+4])
        drop  = below - above
        if drop > 15.0 and drop > best_drop:
            best_drop = drop
            best_hz   = float(freqs[i])

    return best_hz


def _score_hard_cutoff(cutoff_hz: Optional[float], sr: int) -> float:
    """
    A hard cutoff anywhere in the spectrum is a strong AI indicator.
    Returns 0.0–1.0 based on drop severity (already detected or not).
    """
    if cutoff_hz is None:
        return 0.0
    # Any hard cutoff above 8 kHz is suspicious; weight by frequency
    # (lower cutoffs are more aggressive AI artifact → higher score)
    if cutoff_hz < 13000:
        return 0.95
    elif cutoff_hz < 16500:
        return 0.85
    else:
        return 0.6


def _score_timing_cv(audio: np.ndarray, sr: int) -> float:
    """
    Score based on inter-onset interval coefficient of variation.
    AI generators quantise timing precisely: CV < 0.05 → machine-perfect.
    Returns 0.0 (human-like) to 1.0 (machine-perfect).
    """
    try:
        onset_frames = librosa.onset.onset_detect(y=audio, sr=sr, hop_length=512, backtrack=True)
        if len(onset_frames) < 4:
            return 0.0   # not enough onsets to judge

        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)
        intervals   = np.diff(onset_times)
        if len(intervals) < 3:
            return 0.0

        cv = float(np.std(intervals) / (np.mean(intervals) + 1e-9))

        # CV < 0.05 = machine perfect (score 1.0), CV > 0.25 = human (score 0.0)
        score = 1.0 - np.clip((cv - 0.05) / 0.20, 0.0, 1.0)
        return float(score)
    except Exception:
        return 0.0


def _score_phase_uniformity(audio: np.ndarray, sr: int) -> float:
    """
    RVQ codecs produce more uniform phase distribution across STFT bins.
    Measure circular variance of phase — lower variance = more AI-like.
    Returns 0.0 (random/human phase) to 1.0 (suspiciously uniform phase).
    """
    n_fft, hop = 2048, 512
    D     = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    phase = np.angle(D)

    # Circular variance per frequency bin, averaged
    sin_mean = np.mean(np.sin(phase), axis=1)
    cos_mean = np.mean(np.cos(phase), axis=1)
    r        = np.sqrt(sin_mean ** 2 + cos_mean ** 2)   # mean resultant length
    # r close to 1 → very uniform; r close to 0 → random
    mean_r = float(np.mean(r))

    # Uniform random phase → r ≈ 0; AI codec phase → r slightly elevated
    # Scale: mean_r > 0.3 is suspicious (human recordings hover around 0.1–0.2)
    score = np.clip((mean_r - 0.15) / 0.20, 0.0, 1.0)
    return float(score)


def _score_noise_floor(audio: np.ndarray, sr: int) -> float:
    """
    AI audio has unnaturally clean silence gaps (no ambient noise).
    Returns 0.0 (noisy/natural floor) to 1.0 (unnaturally clean).
    """
    frame_size = int(0.02 * sr)   # 20 ms frames
    hop        = frame_size // 2

    if len(audio) < frame_size * 4:
        return 0.0

    frames = librosa.util.frame(audio, frame_length=frame_size, hop_length=hop)
    rms_per_frame = np.sqrt(np.mean(frames ** 2, axis=0))

    # Silence frames: RMS < -55 dBFS
    silence_threshold = 10 ** (-55 / 20)
    silence_frames    = rms_per_frame[rms_per_frame < silence_threshold]

    if len(silence_frames) < 3:
        return 0.0   # not enough silence to judge

    # How clean are the silence gaps?
    mean_silence_rms = float(np.mean(silence_frames))
    # Extremely clean < -80 dBFS → score 1.0; noisy > -50 dBFS → score 0.0
    threshold_clean = 10 ** (-80 / 20)
    threshold_noisy = 10 ** (-50 / 20)
    score = 1.0 - np.clip(
        (mean_silence_rms - threshold_clean) / (threshold_noisy - threshold_clean),
        0.0, 1.0
    )
    return float(score)


def _check_metadata(audio_path: Path) -> bool:
    """
    Check file metadata (ID3, RIFF INFO, Vorbis, XMP) for AI generator strings.
    """
    try:
        import mutagen
        tags = mutagen.File(str(audio_path))
        if tags is None:
            return False
        tag_str = " ".join(str(v) for v in tags.values()).lower()
        # Also check tag keys
        tag_str += " " + " ".join(str(k) for k in tags.keys()).lower()
        return any(kw in tag_str for kw in _META_KEYWORDS)
    except Exception:
        return False


# ── Deconvolution peak spacing detector ─────────────────────────────────────

def _detect_peak_spacing(audio: np.ndarray, sr: int) -> Optional[float]:
    """
    Estimate dominant periodic peak spacing in the spectral magnitude profile.

    Deconvolution layers create peaks at k × (native_sr / 2 / stride) Hz intervals.
    The autocorrelation of the time-averaged spectral profile reveals this periodicity.
    Returns the measured spacing in Hz, or None if no significant periodicity found.

    Based on: arXiv:2506.19108 (Deezer / ISMIR 2025).
    """
    n_fft, hop = 2048, 512
    D = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    profile = np.mean(np.abs(D), axis=1)   # time-averaged spectral profile

    # Focus on 200 Hz – 10 kHz (avoids DC transients and above-cutoff silence)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    lo = max(1, np.searchsorted(freqs, 200))
    hi = np.searchsorted(freqs, 10000)
    crop = profile[lo:hi]
    if len(crop) < 20:
        return None

    # Detrend and autocorrelate
    crop = crop - np.mean(crop)
    ac = np.correlate(crop, crop, mode="full")
    ac = ac[len(ac) // 2 + 1:]   # positive lags, skip zero-lag

    if ac[0] < 1e-12:
        return None
    ac_norm = ac / ac[0]

    # Search for the first significant peak at lags 5–250 bins
    search = ac_norm[4:250]
    if len(search) == 0:
        return None

    peak_lag = int(np.argmax(search)) + 5  # +5 for the offset
    if ac_norm[peak_lag - 1] < 0.10:       # require ≥10% normalized strength
        return None

    bin_hz = (freqs[1] - freqs[0])
    return float(peak_lag * bin_hz)


# ── Source classifier — hierarchical decision tree ───────────────────────────
#
# Reliability ranking of forensic signals (highest → lowest):
#   1. Metadata tags       — near certain when present
#   2. Hard spectral cutoff — very reliable; Suno=16kHz, Udio=12kHz, Riffusion=11kHz
#   3. Deconv peak spacing  — distinguishes generators sharing the same cutoff
#   4. Sibilance (relative) — only reliable for ElevenLabs in the no-cutoff group
#   5. Timing CV            — all AI is rigid; doesn't distinguish generators well
#
# Rule: only let a lower-reliability signal affect the result within a candidate
# group that was already constrained by a higher-reliability signal.
# This prevents sibilance from overriding a clear 16kHz Suno cutoff.

# Cutoff-to-candidate-group map (built from GENERATOR_PROFILES)
_CUTOFF_GROUPS: dict[int, list[str]] = {}
for _gid, _gp in GENERATOR_PROFILES.items():
    if _gp["cutoff_hz"] is not None:
        _CUTOFF_GROUPS.setdefault(_gp["cutoff_hz"], []).append(_gid)

# Generators with no hard cutoff
_NO_CUTOFF_GENERATORS = [
    gid for gid, gp in GENERATOR_PROFILES.items() if gp["cutoff_hz"] is None
]


def _classify_source(
    cutoff_hz: Optional[float],
    audio: np.ndarray,
    sr: int,
    meta_flagged: bool,
    audio_path: Path,
) -> tuple[str, float, str]:
    """
    Return (family, confidence, generator_id) using a hierarchical decision tree.

    Level 1 — Metadata (confidence 0.95)
    Level 2 — Hard cutoff match → constrains candidate set
    Level 3 — Peak spacing within candidate set
    Level 4 — Sibilance (only for no-cutoff group)
    Level 5 — Timing CV (tie-breaker)
    """
    # ── Level 1: metadata ─────────────────────────────────────────────────────
    if meta_flagged:
        gen_id = _meta_generator(audio_path)
        if gen_id:
            p = GENERATOR_PROFILES.get(gen_id, {})
            return p.get("family", gen_id), 0.95, gen_id

    # ── Level 2: find candidate group by hard cutoff ──────────────────────────
    candidates: list[str] = []
    cutoff_confidence = 0.0

    if cutoff_hz is not None:
        # Find the closest known cutoff within any generator's tolerance
        best_cutoff_match: Optional[int] = None
        best_cutoff_diff  = float("inf")

        for known_cutoff, gen_list in _CUTOFF_GROUPS.items():
            # Use the loosest tolerance in the group
            group_tol = max(GENERATOR_PROFILES[g]["cutoff_tol"] for g in gen_list)
            diff = abs(cutoff_hz - known_cutoff)
            if diff <= group_tol and diff < best_cutoff_diff:
                best_cutoff_diff  = diff
                best_cutoff_match = known_cutoff

        if best_cutoff_match is not None:
            candidates = list(_CUTOFF_GROUPS[best_cutoff_match])
            group_tol  = max(GENERATOR_PROFILES[g]["cutoff_tol"] for g in candidates)
            # Confidence based on how precisely the cutoff matches
            cutoff_confidence = 0.75 * (1.0 - best_cutoff_diff / (group_tol + 1))

    # No matching cutoff → candidate set is the no-cutoff generators
    if not candidates:
        candidates = _NO_CUTOFF_GENERATORS

    # ── Level 3: peak spacing within candidate group ──────────────────────────
    measured_spacing = _detect_peak_spacing(audio, sr)

    best_id    = candidates[0] if len(candidates) == 1 else None
    best_score = -1.0

    for gen_id in candidates:
        prof  = GENERATOR_PROFILES[gen_id]
        score = 0.0

        if measured_spacing is not None and prof["peak_spacing_hz"] is not None:
            diff = abs(measured_spacing - prof["peak_spacing_hz"])
            tol  = prof["peak_spacing_tol"]
            if diff <= tol:
                score += 1.0 - diff / (tol + 1.0)
        elif measured_spacing is None and prof["peak_spacing_hz"] is None:
            score += 0.3   # both unknown — compatible

        if score > best_score:
            best_score = score
            best_id    = gen_id

    if best_id is None:
        best_id = candidates[0]

    # ── Level 4: sibilance (only meaningful for no-cutoff group) ─────────────
    if cutoff_hz is None and not candidates == _NO_CUTOFF_GENERATORS:
        pass  # skip
    elif cutoff_hz is None:
        sibilance = _sibilance_score(audio, sr)
        if sibilance > 0.6:
            # Strong relative sibilance peak → ElevenLabs
            return "elevenlabs", round(float(sibilance * 0.80), 3), "elevenlabs"

    # ── Build final result ────────────────────────────────────────────────────
    prof = GENERATOR_PROFILES.get(best_id, {})

    if cutoff_hz is not None:
        # Cutoff was the deciding factor — confidence anchored to cutoff quality
        spacing_boost = min(best_score, 1.0) * 0.15   # spacing refines within group
        confidence    = float(np.clip(cutoff_confidence + spacing_boost, 0.40, 0.92))
    elif best_score > 0.5:
        confidence = float(np.clip(0.40 + best_score * 0.30, 0.40, 0.75))
    else:
        # No strong signals → return unknown
        return "unknown", 0.25, "unknown"

    family = prof.get("family", best_id)
    return family, round(confidence, 3), best_id


def _meta_generator(audio_path: Path) -> Optional[str]:
    """Extract specific generator ID from metadata tags."""
    try:
        import mutagen
        tags = mutagen.File(str(audio_path))
        if tags is None:
            return None
        tag_str = " ".join(str(v) for v in tags.values()).lower()
        tag_str += " " + " ".join(str(k) for k in tags.keys()).lower()
        for kw, family in META_KEYWORDS.items():
            if kw in tag_str:
                return FAMILY_REPRESENTATIVE.get(family)
    except Exception:
        pass
    return None


def _sibilance_score(audio: np.ndarray, sr: int) -> float:
    """
    Score ElevenLabs-specific sibilance: a RELATIVE spectral peak at 7–10 kHz
    compared to flanking bands (5–7 kHz and 10–13 kHz).

    Music naturally has similar energy in all three bands (hi-hats spread energy
    broadly). ElevenLabs TTS has a narrow formant-like peak at 8–9 kHz that is
    measurably higher than its immediate neighbours.
    """
    if sr < 14000:   # can't measure this on very low-sr audio
        return 0.0
    n_fft = 2048
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    D     = librosa.stft(audio, n_fft=n_fft, hop_length=512)
    mag   = np.abs(D)

    lo_mask  = (freqs >= 5000) & (freqs <  7000)
    sib_mask = (freqs >= 7000) & (freqs <= 10000)
    hi_mask  = (freqs > 10000) & (freqs <= 13000)

    if not (lo_mask.any() and sib_mask.any() and hi_mask.any()):
        return 0.0

    lo_e  = float(np.mean(mag[lo_mask, :]))
    sib_e = float(np.mean(mag[sib_mask, :]))
    hi_e  = float(np.mean(mag[hi_mask, :]))
    flank = (lo_e + hi_e) / 2.0 + 1e-9

    # Relative excess over flanking — music scores near 0, ElevenLabs > 0.4
    relative_peak = (sib_e - flank) / flank
    return float(np.clip(relative_peak / 0.4, 0.0, 1.0))


# ── Helpers ──────────────────────────────────────────────────────────────────

def _build_verdict(
    ai_label: str,
    source: str,
    generator_id: str,
    confidence: float,
    cutoff_hz: Optional[float],
    meta_flagged: bool,
) -> str:
    parts = [ai_label]
    prof = GENERATOR_PROFILES.get(generator_id, {})
    display = prof.get("display") or source.replace("_", " ").title()
    if generator_id not in ("unknown", "generic"):
        parts.append(f"— likely {display} ({int(confidence * 100)}% confidence)")
    elif source == "generic":
        parts.append("— AI source unidentified")
    if cutoff_hz:
        parts.append(f"— hard cutoff at {int(cutoff_hz)} Hz")
    if meta_flagged:
        parts.append("— AI metadata detected")
    return " ".join(parts)


def _error_result(msg: str) -> dict:
    return {
        "ai_score":           0.0,
        "ai_label":           "Error",
        "source":             "unknown",
        "generator":          "unknown",
        "generator_display":  "Unknown",
        "source_confidence":  0.0,
        "recommended_preset": "generic",
        "signals": {
            "deconv_peaks":      0.0,
            "hard_cutoff_hz":    None,
            "timing_cv":         0.0,
            "phase_uniformity":  0.0,
            "noise_floor_clean": 0.0,
            "metadata_flagged":  False,
        },
        "verdict": msg,
    }
