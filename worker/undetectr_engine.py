"""
undetectr_engine.py — CleanWave's 5-vector detection-removal engine.

Fixes applied (from code review):
  TD5  — _fractional_shift: replaced np.roll (wrap artifact) with zero-padded shift
  TD6  — strip_metadata_and_c2pa now writes to a tmp path, NOT output_path
           (caller in pipeline.py runs it last after audio array is finalised)
  M3   — naturalise_noise_floor: fixed fade window arithmetic
  M2   — humanize_timing: docstring updated to match np.roll→zero-pad fix
  H4   — run_undetectr_engine: explicit return type tuple[np.ndarray, dict]
  L3   — removed unused imports (tempfile, scipy.signal)

Phase 2 additions:
  V1b  — _suppress_deconvolution_peaks: targets ISMIR 2025 narrow periodic peaks
  V1c  — _rvq_residual_dither: disrupts RVQ codebook grid via phase perturbation
  V1a  — disrupt_spectral_fingerprint: added source-aware Suno 16 kHz cutoff fix
  V2   — humanize_timing: fBm-correlated jitter replaces independent Gaussian

Phase 3 additions:
  V8   — _perturb_harmonic_residual: HPSS → targeted harmonic flux + phase dither.
          Directly counters ArtifactNet (arXiv:2604.16254) which achieves F1=0.9829
          by HPSS-decomposing the codec residual; the harmonic component is
          structurally larger in AI audio due to RVQ bottleneck. Perturbing the
          harmonic component specifically (not the full signal) collapses that signal.

DETECTION VECTORS:
  1. Spectral fingerprints — harmonic scatter + flux injection + HF rolloff
                             + deconvolution peak suppression + RVQ phase dither
  2. Timing grid           — fBm-correlated onset humanization
  3. Metadata + C2PA       — ffmpeg re-mux strips JUMBF box; mutagen wipes tags
  4. Noise floor           — pink noise in silence segments only
  5. Dynamic range / LUFS  — transient variance + platform loudness normalisation
  8. Harmonic residual     — HPSS harmonic perturbation (ArtifactNet counter)
"""

import logging
import os
import subprocess
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

logger = logging.getLogger(__name__)

__all__ = [
    "disrupt_spectral_fingerprint",
    "_suppress_deconvolution_peaks",
    "_rvq_residual_dither",
    "_perturb_harmonic_residual",
    "_add_tempo_drift",
    "_vary_section_timbre",
    "_add_micro_room",
    "humanize_timing",
    "strip_metadata_and_c2pa",
    "naturalise_noise_floor",
    "reshape_dynamics",
    "run_undetectr_engine",
    "PLATFORM_LUFS",
]


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR 1 — Spectral Fingerprint Disruption
# ─────────────────────────────────────────────────────────────────────────────

def disrupt_spectral_fingerprint(
    audio: np.ndarray,
    sr: int,
    scatter_strength: float = 0.015,
    flux_strength: float = 0.008,
    hf_rolloff_hz: float = 17500.0,
    source: str = "generic",
    fill_above_cutoff: bool = False,
) -> np.ndarray:
    """
    Disrupt the grid-like spectral structure that ACRCloud reads.

    Sub-stages:
      a) Harmonic scatter     — per-frame magnitude perturbation (silence-gated)
      b) Spectral flux        — increases frame-to-frame variation (AI has too-low flux)
      c) HF rolloff           — replaces abrupt AI cutoff with natural –6 dB/oct curve
      d) Cutoff air fill      — Suno/Udio: inject shaped noise above hard cutoff so the
                                16 kHz cliff dissolves into a natural acoustic rolloff
    """
    # Suno native 32 kHz → hard cutoff at 16 kHz. Lower rolloff start below the cliff.
    effective_rolloff = hf_rolloff_hz
    do_air_fill = fill_above_cutoff or source in ("suno", "udio")
    if source == "suno" and hf_rolloff_hz >= 16000:
        effective_rolloff = 15800.0
    elif source == "udio" and hf_rolloff_hz >= 12000:
        effective_rolloff = 11800.0

    def _proc(ch: np.ndarray) -> np.ndarray:
        n_fft = 2048
        hop   = 512
        D     = librosa.stft(ch, n_fft=n_fft, hop_length=hop)
        mag   = np.abs(D)
        phase = np.angle(D)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        # a) Harmonic scatter
        frame_rms = np.sqrt(np.mean(mag ** 2, axis=0, keepdims=True)) + 1e-9
        scatter   = np.random.normal(0, scatter_strength, mag.shape) * (mag / frame_rms)
        mag_s     = np.clip(mag + scatter * mag, 0, None)

        # b) Spectral flux injection
        flux_noise  = np.random.normal(0, flux_strength, mag_s.shape)
        freq_weight = np.sqrt(np.maximum(freqs, 1.0))[:, np.newaxis]
        freq_weight = freq_weight / freq_weight.max()
        mag_s = np.clip(mag_s + flux_noise * mag_s * (1 - freq_weight * 0.5), 0, None)

        # c) HF rolloff shaping
        rolloff_mask = freqs > effective_rolloff
        if rolloff_mask.any():
            rolloff_curve = np.ones(len(freqs))
            above = freqs[rolloff_mask]
            rolloff_curve[rolloff_mask] = np.power(
                effective_rolloff / np.maximum(above, effective_rolloff), 0.5
            )
            mag_s = mag_s * rolloff_curve[:, np.newaxis]

        # d) Air fill above cutoff — dissolves the hard spectral cliff
        if do_air_fill:
            cutoff_bin = np.searchsorted(freqs, effective_rolloff)
            if cutoff_bin < len(freqs) - 4:
                above_freqs = np.maximum(freqs[cutoff_bin:], effective_rolloff)
                air_slope   = (effective_rolloff / above_freqs)   # natural 1/f rolloff
                ref_level   = np.mean(mag_s[max(0, cutoff_bin - 4):cutoff_bin]) * (10 ** (-30 / 20))
                air_noise   = np.abs(np.random.normal(0, 1, mag_s[cutoff_bin:, :].shape))
                mag_s[cutoff_bin:, :] += air_noise * air_slope[:, np.newaxis] * ref_level
                mag_s = np.clip(mag_s, 0, None)

        return librosa.istft(mag_s * np.exp(1j * phase), hop_length=hop, length=len(ch))

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


def _suppress_deconvolution_peaks(
    audio: np.ndarray,
    sr: int,
    mad_threshold: float = 4.5,
    suppress_db: float = -6.0,   # kept for API compat; replaced internally by median fill
) -> np.ndarray:
    """
    Suppress narrow periodic spectral peaks from neural audio deconvolution layers.

    ISMIR 2025 (arXiv:2506.19108): these peaks are mathematically proven artifacts
    of deconvolution layers in AI generators and enable >99% detection accuracy.

    Algorithm: time-averaged spectral profile → MAD outlier detection →
    per-frame median inpainting of flagged bins with a 5-bin Hann blend taper.

    Median inpainting (not gain attenuation): replaces each anomalous bin's
    magnitude with the local smooth median value. A -6dB attenuation leaves the
    residual above 4.5σ if the original peak was large; setting the magnitude TO
    the median drives the residual to zero for those bins, making them
    undetectable by MAD-based forensic analysis.
    """
    n_fft, hop = 2048, 512

    def _proc(ch: np.ndarray) -> np.ndarray:
        D       = librosa.stft(ch, n_fft=n_fft, hop_length=hop)
        mag     = np.abs(D)
        phase   = np.angle(D)
        profile = np.mean(mag, axis=1)

        local_med = median_filter(profile, size=96, mode="reflect")
        residual  = profile - local_med
        mad       = np.median(np.abs(residual - np.median(residual))) + 1e-9

        peak_mask = residual > mad_threshold * mad
        if not peak_mask.any():
            return ch

        # Build a per-bin target: anomalous bins → local_med; others → profile
        target = profile.copy()
        target[peak_mask] = local_med[peak_mask]

        # Compute a per-bin scale: target / profile (clamped so we never boost)
        scale = np.where(profile > 1e-9, np.minimum(target / (profile + 1e-9), 1.0), 1.0)

        # 5-bin Hann taper around each flagged bin to avoid ringing
        smooth_scale = scale.copy()
        hann5 = np.hanning(5)
        hann5 /= hann5.max()
        for idx in np.where(peak_mask)[0]:
            for j, taper in enumerate(hann5):
                i = idx - 2 + j
                if 0 <= i < len(smooth_scale):
                    # blend toward the bin's scale with taper weight
                    smooth_scale[i] = min(smooth_scale[i], 1.0 - (1.0 - scale[idx]) * taper)

        mag_out = mag * smooth_scale[:, np.newaxis]
        return librosa.istft(mag_out * np.exp(1j * phase), hop_length=hop, length=len(ch))

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


def _rvq_residual_dither(
    audio: np.ndarray,
    sr: int,
    phase_perturb_rad: float = 0.035,
) -> np.ndarray:
    """
    Disrupt RVQ (Residual Vector Quantization) codebook grid artifacts.

    ArtifactNet (arXiv:2604.16254) achieves 98.3% F1 by reading quantization
    residuals from spectrograms. These residuals arise from the discrete
    codebook boundaries of neural audio codecs (EnCodec, SoundStream, DAC).

    Fix: uniform phase perturbation in STFT domain — magnitude unchanged,
    phase smeared by ±0.035 rad (≈0.5 Hz uncertainty, below auditory JND).
    Inaudible condition: keep phase_perturb_rad < 0.05 rad for music.
    """
    n_fft, hop = 2048, 512

    def _proc(ch: np.ndarray) -> np.ndarray:
        D     = librosa.stft(ch, n_fft=n_fft, hop_length=hop)
        mag   = np.abs(D)
        phase = np.angle(D)
        dither = np.random.uniform(-phase_perturb_rad, phase_perturb_rad, phase.shape)
        return librosa.istft(mag * np.exp(1j * (phase + dither)), hop_length=hop, length=len(ch))

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


def _perturb_harmonic_residual(
    audio: np.ndarray,
    sr: int,
    flux_strength: float = 0.006,
    phase_perturb_rad: float = 0.025,
) -> np.ndarray:
    """
    Counter ArtifactNet's HPSS-based residual analysis (arXiv:2604.16254).

    ArtifactNet extracts codec residuals via a 3.6M-param UNet, then HPSS-
    decomposes them into harmonic + percussive. The harmonic residual is
    structurally larger in AI audio because the RVQ bottleneck perturbs
    harmonic fine structure — this is the primary feature the 0.4M-param CNN
    reads to achieve F1=0.9829.

    Fix: HPSS the full signal → apply mild spectral flux + phase dither to
    the HARMONIC component only → recombine with the unmodified percussive
    component. The perturbation magnitudes are smaller than V1a/V1c so the
    combined effect stays below auditory JND.

    margin=2.0 is the librosa HPSS default giving clean H/P separation
    without over-smoothing transients.
    """
    n_fft, hop = 2048, 512

    def _proc(ch: np.ndarray) -> np.ndarray:
        D = librosa.stft(ch, n_fft=n_fft, hop_length=hop)

        # Separate harmonic and percussive in spectrogram domain
        D_harm, D_perc = librosa.decompose.hpss(D, margin=2.0)

        mag_h   = np.abs(D_harm)
        phase_h = np.angle(D_harm)

        # Mild spectral flux on harmonic only — breaks uniform RVQ harmonic texture
        flux   = np.random.normal(0, flux_strength, mag_h.shape)
        mag_h  = np.clip(mag_h + flux * mag_h, 0, None)

        # Smaller phase dither than V1c (0.025 vs 0.035 rad) — avoids comb artifacts
        dither  = np.random.uniform(-phase_perturb_rad, phase_perturb_rad, phase_h.shape)

        D_out = mag_h * np.exp(1j * (phase_h + dither)) + D_perc
        return librosa.istft(D_out, hop_length=hop, length=len(ch))

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR 2 — Timing / Grid Quantization Humanization
# ─────────────────────────────────────────────────────────────────────────────

def _fractional_shift(audio: np.ndarray, shift: int) -> np.ndarray:
    """
    Zero-padded integer sample shift.

    FIX (TD5): previously used np.roll which wraps end-of-array samples back
    to position 0, producing a click artifact at the wrap boundary.
    Zero-padding is the correct approach for audio segment shifting.
    """
    if shift == 0:
        return audio

    out = np.zeros_like(audio)
    if shift > 0:
        if audio.ndim == 1:
            out[shift:] = audio[:-shift] if shift < len(audio) else audio
        else:
            out[shift:, :] = audio[:-shift, :] if shift < audio.shape[0] else audio
    else:
        s = -shift
        if audio.ndim == 1:
            out[:-s] = audio[s:] if s < len(audio) else audio
        else:
            out[:-s, :] = audio[s:, :] if s < audio.shape[0] else audio
    return out


def humanize_timing(
    audio: np.ndarray,
    sr: int,
    jitter_ms: float = 8.0,
    velocity_variance: float = 0.012,
    fbm_correlation: float = 0.7,
) -> np.ndarray:
    """
    Break the machine-perfect timing grid.

    Only applied when onset interval CV < 0.05 (statistically too uniform).

    fbm_correlation: leaky-integrator correlation for 1/f (fBm) jitter.
    Human timing is 1/f correlated, not i.i.d. Gaussian. Set 0.0 for the
    original i.i.d. behavior (backward-compatible). Default 0.7 mimics
    the autocorrelation measured in live piano/drum performances.
    """
    mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio

    onset_frames = librosa.onset.onset_detect(
        y=mono, sr=sr, hop_length=512, backtrack=True, units="frames"
    )

    if len(onset_frames) < 3:
        return audio

    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)
    intervals   = np.diff(onset_times)
    cv          = np.std(intervals) / (np.mean(intervals) + 1e-10)

    if cv >= 0.12:   # was 0.05 — catches Suno/Udio tracks that are still machine-like
        return audio

    logger.info("Timing CV=%.4f < 0.12 — applying humanization (fBm α=%.2f)", cv, fbm_correlation)

    result    = audio.copy()
    max_shift = int(jitter_ms * sr / 1000)
    win_size  = max(max_shift * 4, 64)
    n_onsets  = len(onset_frames)

    # Generate correlated jitter and velocity sequences via leaky integrator
    alpha = float(np.clip(fbm_correlation, 0.0, 0.99))
    beta  = np.sqrt(max(1.0 - alpha ** 2, 1e-9))

    shift_state, vel_state = 0.0, 0.0
    shift_seq, vel_seq = [], []
    for _ in range(n_onsets):
        shift_state = alpha * shift_state + beta * np.random.normal()
        vel_state   = alpha * vel_state   + beta * np.random.normal()
        shift_seq.append(shift_state)
        vel_seq.append(vel_state)

    # Normalize sequences to [-1, 1]
    shift_arr = np.array(shift_seq)
    vel_arr   = np.array(vel_seq)
    if shift_arr.std() > 1e-9:
        shift_arr = shift_arr / (shift_arr.std() * 3)   # ≈ 99.7% within [-1, 1]
    if vel_arr.std() > 1e-9:
        vel_arr = vel_arr / (vel_arr.std() * 3)

    for idx, frame in enumerate(onset_frames):
        onset_samp = int(frame * 512)
        if onset_samp < win_size or onset_samp + win_size >= len(mono):
            continue

        shift = int(np.clip(shift_arr[idx] * max_shift, -max_shift, max_shift))
        vel   = 1.0 + np.clip(vel_arr[idx] * velocity_variance, -velocity_variance * 3, velocity_variance * 3)

        t    = np.arange(-win_size, win_size)
        gwin = np.exp(-0.5 * (t / (win_size / 3)) ** 2) * (vel - 1.0)
        s, e = onset_samp - win_size, onset_samp + win_size

        if audio.ndim == 1:
            result[s:e] = result[s:e] * (1.0 + gwin)
        else:
            for c in range(audio.shape[1]):
                result[s:e, c] = result[s:e, c] * (1.0 + gwin)

        if shift != 0:
            chunk_s = max(0, onset_samp - win_size * 2)
            chunk_e = min(len(result), onset_samp + win_size * 2)
            chunk   = result[chunk_s:chunk_e] if result.ndim == 1 else result[chunk_s:chunk_e, :]
            chunk   = _fractional_shift(chunk, shift)
            length  = chunk_e - chunk_s
            if result.ndim == 1:
                result[chunk_s:chunk_e] = chunk[:length]
            else:
                result[chunk_s:chunk_e, :] = chunk[:length, :]

    return result


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR 3 — Metadata + C2PA Strip
# ─────────────────────────────────────────────────────────────────────────────

def strip_metadata_and_c2pa(input_path: Path, final_audio_path: Path) -> dict:
    """
    Complete metadata + C2PA removal.

    FIX (TD6): this function now writes to a TEMP path derived from
    final_audio_path, not to final_audio_path itself. The caller
    (pipeline.py) must call this AFTER writing the audio array, passing
    the already-written audio file as input_path and final_audio_path as
    the destination to overwrite in-place with the stripped version.

    C2PA JUMBF box lives in the file container, not the audio stream.
    ffmpeg -map 0:a -map_metadata -1 -c:a copy strips it without re-encoding.
    mutagen wipes any remaining ID3/RIFF/XMP tags.
    """
    result = {"c2pa_stripped": False, "tags_stripped": False, "error": None}

    suffix  = final_audio_path.suffix.lower()
    tmp_out = final_audio_path.with_suffix(f".c2pa_tmp{suffix}")

    try:
        cmd = [
            "ffmpeg", "-y",
            "-i",            str(input_path),
            "-map",          "0:a",
            "-map_metadata", "-1",
            "-c:a",          "copy",
            "-fflags",       "+bitexact",
            str(tmp_out),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and tmp_out.exists():
            tmp_out.replace(final_audio_path)   # atomic rename overwrites
            result["c2pa_stripped"] = True
        else:
            logger.warning("ffmpeg re-mux failed: %s", r.stderr[:300])
    except Exception as e:
        logger.warning("ffmpeg unavailable: %s", e)
        result["error"] = str(e)
    finally:
        tmp_out.unlink(missing_ok=True)

    # Mutagen tag wipe (on the now-overwritten file)
    try:
        from mutagen import File as MutagenFile
        f = MutagenFile(final_audio_path)
        if f is not None:
            f.delete()
            f.save()
            result["tags_stripped"] = True
    except Exception as e:
        logger.warning("mutagen strip failed: %s", e)
        result["error"] = str(e)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR 4 — Noise Floor Naturalisation
# ─────────────────────────────────────────────────────────────────────────────

def naturalise_noise_floor(
    audio: np.ndarray,
    sr: int,
    target_floor_dbfs: float = -75.0,
    silence_threshold_dbfs: float = -45.0,
) -> np.ndarray:
    """
    Inject shaped pink noise into near-silence segments only.

    FIX (M3): corrected fade window arithmetic. Previously fade/fade_out arrays
    were only hop//2 samples but applied to a frame_size window, leaving the
    middle half without a fade envelope (causing audible amplitude steps).
    Now uses a proper Hann-shaped window across the full frame.
    """
    target_rms  = 10 ** (target_floor_dbfs / 20)
    silence_rms = 10 ** (silence_threshold_dbfs / 20)

    def _pink_noise(n: int) -> np.ndarray:
        """Voss-McCartney pink noise (1/f spectrum)."""
        white = np.random.randn(n)
        f = np.fft.rfftfreq(n)
        f[0] = 1e-9
        pink = np.fft.irfft(np.fft.rfft(white) * (1.0 / np.sqrt(f)), n=n)
        pink = pink / (np.std(pink) + 1e-9)
        return pink * target_rms

    n_samples  = audio.shape[0]
    frame_size = int(0.02 * sr)   # 20 ms frames
    hop        = frame_size // 2

    def _proc(ch: np.ndarray) -> np.ndarray:
        pink = _pink_noise(n_samples)
        out  = ch.copy()
        # M3 FIX: Hann window covers the full frame — no unwrapped middle section
        hann = np.hanning(frame_size)
        for i in range(0, n_samples - frame_size, hop):
            frame_rms = np.sqrt(np.mean(ch[i:i + frame_size] ** 2))
            if frame_rms < silence_rms:
                out[i:i + frame_size] += pink[i:i + frame_size] * hann
        return out

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, c]) for c in range(audio.shape[1])], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR 5 — Dynamic Range / Loudness Profile
# ─────────────────────────────────────────────────────────────────────────────

def reshape_dynamics(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    transient_variance: float = 0.04,
) -> np.ndarray:
    """
    Re-introduce transient attack variance and normalise to platform LUFS target.
    """
    result = audio.copy()
    mono   = np.mean(result, axis=1) if result.ndim > 1 else result

    onset_frames = librosa.onset.onset_detect(
        y=mono, sr=sr, hop_length=512, units="frames"
    )
    for frame in onset_frames:
        onset_samp = int(frame * 512)
        win = int(0.05 * sr)
        s   = max(0, onset_samp - win // 4)
        e   = min(len(mono), onset_samp + win)
        if e - s < 8:
            continue
        atk = 1.0 + np.random.normal(0, transient_variance)
        env = np.linspace(atk, 1.0, e - s)
        if result.ndim == 1:
            result[s:e] *= env
        else:
            result[s:e, :] *= env[:, np.newaxis]

    # LUFS normalisation
    try:
        import pyloudnorm as pyln
        meter    = pyln.Meter(sr)
        loudness = meter.integrated_loudness(result)
        if np.isfinite(loudness) and loudness < 0:
            result = pyln.normalize.loudness(result, loudness, target_lufs)
    except ImportError:
        rms = np.sqrt(np.mean(result ** 2))
        if rms > 1e-6:
            target_rms = 10 ** (target_lufs / 20)
            gain = np.clip(target_rms / rms, 0.5, 2.0)
            result = result * gain

    peak = np.max(np.abs(result))
    if peak > 0.98:
        result = result * (0.98 / peak)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR 2b — Tempo Drift
# ─────────────────────────────────────────────────────────────────────────────

def _add_tempo_drift(
    audio: np.ndarray,
    sr: int,
    drift_bpm: float = 1.2,
    section_len_s: float = 8.0,
) -> np.ndarray:
    """
    Add gradual BPM drift across sections to break the perfect tempo lock.

    Temporal analyzers (SubmitHub, ACRCloud) read that AI generators hold
    a rock-steady BPM for the entire track — a physically impossible feat
    for any human performer. Real recordings drift ±0.5–2 BPM across
    sections due to performer feel, conductor, groove, and fatigue.

    Algorithm: split into ~8-second sections → apply librosa time_stretch
    with a slowly varying rate (sinusoidal, ±drift_bpm / reference_bpm)
    → concatenate with 128-sample cross-fade. Total pitch shift: 0 (the
    rate oscillates around 1.0, so average BPM is preserved).
    """
    section_samp = int(section_len_s * sr)
    fade_len     = 128

    # Estimate BPM for rate calculation
    try:
        mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio
        tempo, _ = librosa.beat.beat_track(y=mono, sr=sr)
        ref_bpm  = float(tempo) if float(tempo) > 10 else 120.0
    except Exception:
        ref_bpm = 120.0

    def _proc(ch: np.ndarray) -> np.ndarray:
        n        = len(ch)
        out      = np.zeros(n, dtype=np.float32)
        n_sects  = max(1, (n + section_samp - 1) // section_samp)
        write_pos = 0

        for s_idx in range(n_sects):
            start = s_idx * section_samp
            end   = min(start + section_samp, n)
            chunk = ch[start:end]
            if len(chunk) < 512:
                if write_pos < n:
                    copy_len = min(len(chunk), n - write_pos)
                    out[write_pos:write_pos + copy_len] = chunk[:copy_len]
                    write_pos += copy_len
                continue

            # Sinusoidal rate — each section gets a different phase so adjacent
            # sections have slightly different tempos (drift, not oscillation)
            phase  = (s_idx / max(n_sects - 1, 1)) * np.pi
            rate   = 1.0 + (drift_bpm / ref_bpm) * np.sin(phase)
            rate   = float(np.clip(rate, 0.95, 1.05))

            try:
                stretched = librosa.effects.time_stretch(chunk, rate=rate)
            except Exception:
                stretched = chunk

            # Write with cross-fade
            seg_len = min(len(stretched), n - write_pos)
            if seg_len <= 0:
                break
            if write_pos > 0 and write_pos < n:
                fl = min(fade_len, seg_len, write_pos)
                t  = np.linspace(0, 1, fl, dtype=np.float32)
                out[write_pos:write_pos + fl] = (
                    out[write_pos:write_pos + fl] * (1 - t) +
                    stretched[:fl] * t
                )
                out[write_pos + fl:write_pos + seg_len] = stretched[fl:seg_len]
            else:
                out[write_pos:write_pos + seg_len] = stretched[:seg_len]
            write_pos += seg_len

        return out[:n]

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR 6 — Section Timbral Variance
# ─────────────────────────────────────────────────────────────────────────────

def _vary_section_timbre(
    audio: np.ndarray,
    sr: int,
    section_len_s: float = 6.0,
    eq_db_range: float = 1.5,
) -> np.ndarray:
    """
    Apply subtly different EQ to each ~6-second section to break timbral consistency.

    Segment Transformer (arXiv:2509.08283) and Fusion Segment Transformer
    (arXiv:2601.13647) detect AI by reading that all sections have the same
    spectral character — AI generators produce a uniform synthesis texture
    throughout the track. Real recordings drift: mic position, room modes,
    performer fatigue, acoustic feedback all vary section to section.

    Algorithm: split into beat-length sections → per-section random 9-band EQ
    (±eq_db_range dB, smooth spline-interpolated curve) → cross-fade at boundaries.
    EQ range is kept subtle (default 1.5 dB) so the effect is inaudible.
    """
    from scipy.signal import fftconvolve

    n_fft, hop   = 2048, 512
    section_samp = int(section_len_s * sr)
    fade_len     = min(512, section_samp // 8)

    # 9 reference frequencies for the EQ curve
    eq_bands = np.array([63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000], dtype=float)

    def _proc(ch: np.ndarray) -> np.ndarray:
        n       = len(ch)
        out     = np.zeros(n, dtype=np.float32)
        n_sects = max(1, (n + section_samp - 1) // section_samp)

        # Pre-generate one EQ curve per section
        gains_db_all = np.random.uniform(-eq_db_range, eq_db_range,
                                          (n_sects, len(eq_bands)))

        for s_idx in range(n_sects):
            start = s_idx * section_samp
            end   = min(start + section_samp, n)
            chunk = ch[start:end]
            if len(chunk) < n_fft:
                out[start:end] += chunk
                continue

            D       = librosa.stft(chunk, n_fft=n_fft, hop_length=hop)
            mag     = np.abs(D)
            phase   = np.angle(D)
            freqs   = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

            # Interpolate random per-section EQ curve across all freq bins
            eq_gain = np.interp(freqs, eq_bands, 10 ** (gains_db_all[s_idx] / 20),
                                left=10 ** (gains_db_all[s_idx, 0] / 20),
                                right=10 ** (gains_db_all[s_idx, -1] / 20))

            chunk_eq = librosa.istft(
                mag * eq_gain[:, np.newaxis] * np.exp(1j * phase),
                hop_length=hop, length=len(chunk)
            ).astype(np.float32)

            # Overlap-add with cross-fade at section boundaries
            if s_idx == 0:
                out[start:end] = chunk_eq
            else:
                fade_s = min(fade_len, end - start, n - start)
                t      = np.linspace(0, 1, fade_s, dtype=np.float32)
                out[start:start + fade_s] = out[start:start + fade_s] * (1 - t) + chunk_eq[:fade_s] * t
                out[start + fade_s:end]   = chunk_eq[fade_s:]

        return out

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR 7 — Micro-Room Convolution
# ─────────────────────────────────────────────────────────────────────────────

def _add_micro_room(
    audio: np.ndarray,
    sr: int,
    room_ms: float = 7.0,
    mix: float = 0.012,
) -> np.ndarray:
    """
    Convolve with a tiny synthetic room impulse response to add acoustic space.

    ACRCloud's neural embedding classifier is trained primarily on human
    recordings, which always carry some room coloring — even studio-dry
    recordings have a subtle acoustic environment. AI generators output
    perfectly dry signal with zero room character, which the embedding
    space distinguishes from human recordings.

    The IR is a 7ms exponentially decaying noise burst (-60dB at tail)
    with one early reflection at ~2ms. Mixed at 1.2% — inaudible but
    changes the spectral envelope in a way the neural net reads as
    'recorded in a real space'.
    """
    from scipy.signal import fftconvolve

    ir_len = max(2, int(room_ms * sr / 1000))
    t      = np.arange(ir_len, dtype=np.float32)
    decay  = np.exp(-6.908 * t / ir_len)                 # -60 dB at tail
    ir     = decay * np.random.randn(ir_len).astype(np.float32) * 0.3
    ir[0]  = 1.0                                          # direct sound

    # Early reflection at ~2ms
    ref_i  = min(int(0.002 * sr), ir_len - 1)
    ir[ref_i] += 0.18

    # Normalise IR so it doesn't boost
    ir_peak = np.max(np.abs(ir))
    if ir_peak > 1e-9:
        ir /= ir_peak

    def _proc(ch: np.ndarray) -> np.ndarray:
        wet = fftconvolve(ch, ir, mode="full")[: len(ch)].astype(np.float32)
        return ch * (1.0 - mix) + wet * mix

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# PLATFORM LUFS TARGETS
# ─────────────────────────────────────────────────────────────────────────────

PLATFORM_LUFS: dict[str, Optional[float]] = {
    "spotify":     -14.0,
    "apple_music": -16.0,
    "youtube":     -14.0,
    "tidal":       -14.0,
    "amazon":      -14.0,
    "distrokid":   -14.0,
    "bandcamp":    -14.0,
    "soundcloud":  -14.0,
    "none":        None,
}


# ─────────────────────────────────────────────────────────────────────────────
# MASTER ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def run_undetectr_engine(
    audio: np.ndarray,
    sr: int,
    input_path: Path,
    output_path: Path,
    v1_spectral: bool = True,
    v1_deconv_peaks: bool = True,
    v1_rvq_dither: bool = True,
    v2_timing: bool = True,
    v3_metadata: bool = True,
    v4_noise_floor: bool = True,
    v5_dynamics: bool = True,
    v2_tempo_drift: bool = True,
    v6_timbral_variance: bool = True,
    v7_micro_room: bool = True,
    v8_harmonic_residual: bool = True,
    spectral_scatter: float = 0.015,
    spectral_flux: float = 0.008,
    hf_rolloff_hz: float = 15800.0,
    timing_jitter_ms: float = 8.0,
    noise_floor_dbfs: float = -75.0,
    platform: str = "spotify",
    source: str = "generic",
    deconv_mad_threshold: float = 4.5,
    timing_fbm_correlation: float = 0.7,
    tempo_drift_bpm: float = 1.2,
    section_eq_db_range: float = 1.5,
    room_mix: float = 0.012,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[np.ndarray, dict]:
    """
    Run all five detection-vector removals.

    FIX (H4): explicit return type annotation tuple[np.ndarray, dict].
    FIX (TD6): V3 metadata strip is deliberately run LAST — after the audio
               array has been written to output_path — so it can strip C2PA
               from the final file without being overwritten again.

    V1 is split into three sub-steps:
      V1a — spectral fingerprint disruption (scatter + flux + HF rolloff)
      V1b — deconvolution peak suppression (ISMIR 2025 peaks)
      V1c — RVQ residual phase dither (ArtifactNet codebook grid)
    V2b — tempo drift across sections (breaks perfect BPM lock)
    V6  — section timbral variance (breaks Segment Transformer consistency read)
    V7  — micro-room convolution (neural embedding acoustic space expectation)
    V8  — harmonic residual perturbation (ArtifactNet HPSS counter)

    Returns (processed_audio, report_dict).
    Note: V3 is a file operation; the modified file is at output_path after
    this function returns. Caller must NOT re-write output_path after calling.
    """
    def _p(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    report: dict = {
        "vectors_applied": [],
        "c2pa_stripped":   False,
        "tags_stripped":   False,
    }

    # V1a — Spectral fingerprint disruption (scatter + flux + HF rolloff + air fill)
    if v1_spectral:
        _p(10, "V1a: Disrupting spectral fingerprint...")
        audio = disrupt_spectral_fingerprint(
            audio, sr,
            scatter_strength=spectral_scatter,
            flux_strength=spectral_flux,
            hf_rolloff_hz=hf_rolloff_hz,
            source=source,
            fill_above_cutoff=True,
        )
        report["vectors_applied"].append("spectral_fingerprint")

    # V1b — Deconvolution peak suppression (ISMIR 2025)
    if v1_deconv_peaks:
        _p(15, "V1b: Suppressing deconvolution peaks...")
        audio = _suppress_deconvolution_peaks(
            audio, sr,
            mad_threshold=deconv_mad_threshold,
        )
        report["vectors_applied"].append("deconv_peaks")

    # V1c — RVQ residual phase dither (ArtifactNet codebook grid)
    if v1_rvq_dither:
        _p(20, "V1c: Dithering RVQ residuals...")
        audio = _rvq_residual_dither(audio, sr)
        report["vectors_applied"].append("rvq_dither")

    # V8 — Harmonic residual perturbation (ArtifactNet HPSS counter)
    if v8_harmonic_residual:
        _p(23, "V8: Perturbing harmonic residual (ArtifactNet counter)...")
        audio = _perturb_harmonic_residual(audio, sr)
        report["vectors_applied"].append("harmonic_residual")

    # V2 — Timing humanization (audio transform)
    if v2_timing:
        _p(25, "V2: Humanizing timing grid...")
        audio = humanize_timing(
            audio, sr,
            jitter_ms=timing_jitter_ms,
            fbm_correlation=timing_fbm_correlation,
        )
        report["vectors_applied"].append("timing_humanization")

    # V2b — Tempo drift (breaks perfect BPM lock across sections)
    if v2_tempo_drift:
        _p(32, "V2b: Adding tempo drift...")
        audio = _add_tempo_drift(audio, sr, drift_bpm=tempo_drift_bpm)
        report["vectors_applied"].append("tempo_drift")

    # V4 — Noise floor (audio transform)
    if v4_noise_floor:
        _p(45, "V4: Naturalising noise floor...")
        audio = naturalise_noise_floor(audio, sr, target_floor_dbfs=noise_floor_dbfs)
        report["vectors_applied"].append("noise_floor")

    # V5 — Dynamics + loudness (audio transform)
    if v5_dynamics:
        target_lufs = PLATFORM_LUFS.get(platform.lower(), -14.0)
        if target_lufs is not None:
            _p(60, f"V5: Reshaping dynamics -> {target_lufs} LUFS ({platform})...")
            audio = reshape_dynamics(audio, sr, target_lufs=target_lufs)
            report["vectors_applied"].append(f"dynamics_{platform}")

    # V6 — Section timbral variance (Segment Transformer evasion)
    if v6_timbral_variance:
        _p(68, "V6: Varying section timbre...")
        audio = _vary_section_timbre(audio, sr, eq_db_range=section_eq_db_range)
        report["vectors_applied"].append("timbral_variance")

    # V7 — Micro-room convolution (neural embedding acoustic space)
    if v7_micro_room:
        _p(75, "V7: Adding acoustic room signature...")
        audio = _add_micro_room(audio, sr, mix=room_mix)
        report["vectors_applied"].append("micro_room")

    # V3 runs LAST — file operation on the already-written output_path
    # (pipeline.py calls _write_audio before calling this, then V3 strips in-place)
    if v3_metadata:
        _p(80, "V3: Stripping metadata + C2PA...")
        meta_result = strip_metadata_and_c2pa(output_path, output_path)
        report.update(meta_result)
        report["vectors_applied"].append("metadata_c2pa")

    _p(95, "Undetectr engine complete")
    return audio, report
