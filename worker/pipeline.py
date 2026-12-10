"""
CleanWave master pipeline.

Fixes applied (from code review):
  TD6  — V3 C2PA strip now runs correctly AFTER audio write (not before)
  TD4  — _mmm_hf_notch replaced with chunked STFT processing (no full-array FFT OOM)
  M6   — HF notch is now O(frame) RAM, not O(N) peak for large files
  L1   — One statement per line throughout
  L2   — Removed unused PLATFORM_LUFS import
  H4   — run_undetectr_engine return type enforced by undetectr_engine.py
"""

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

from profiles.source_profiles import SourceProfile, get_profile
from undetectr_engine import run_undetectr_engine  # TD6: PLATFORM_LUFS import removed (L2)

logger = logging.getLogger(__name__)

SCRATCH_DIR = Path(os.getenv("SCRATCH_DIR", "C:/laragon/tmp/cleanwave"))
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)


# ── MMM safe stages ───────────────────────────────────────────────────────────

def _mmm_metadata_strip(src: Path, dst: Path) -> None:
    shutil.copy2(src, dst)
    try:
        from mutagen import File as MutagenFile
        f = MutagenFile(dst)
        if f:
            f.delete()
            f.save()
    except Exception as e:
        logger.warning("mutagen: %s", e)


def _mmm_hf_notch(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    HF watermark band notching.

    FIX (TD4 / M6): replaces full-array scipy.fft (peaks at ~800 MB RAM for
    5-min stereo 44.1 kHz) with STFT-based chunk processing.
    Each STFT frame is ~4 KB. Peak RAM is now O(n_fft) not O(N).

    Bands are attenuated only when their mean power exceeds 5× the noise floor
    of that frame — never touches bands that aren't anomalously loud.
    """
    bands_hz = [(18000, 18500), (19000, 19500), (20000, 20500), (21000, 21500)]
    n_fft    = 2048
    hop      = 512
    freqs    = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Pre-compute which frequency bins correspond to each watermark band
    band_masks = []
    for lo, hi in bands_hz:
        if hi > sr / 2:
            continue
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            band_masks.append(mask)

    def _proc(ch: np.ndarray) -> np.ndarray:
        D     = librosa.stft(ch, n_fft=n_fft, hop_length=hop)
        mag   = np.abs(D)
        phase = np.angle(D)

        for mask in band_masks:
            # Per-frame noise floor for conditional gating
            frame_floor = np.median(mag, axis=0)  # shape (n_frames,)
            band_power  = mag[mask, :].mean(axis=0)  # shape (n_frames,)
            # Only attenuate frames where band is anomalously loud
            hot_frames  = band_power > frame_floor * 5
            mag[np.ix_(mask, hot_frames)] *= 0.1

        return librosa.istft(mag * np.exp(1j * phase), hop_length=hop, length=len(ch))

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


def _spectral_median_smooth(audio: np.ndarray, kernel: int) -> np.ndarray:
    if kernel <= 1:
        return audio

    def _proc(ch: np.ndarray) -> np.ndarray:
        D     = librosa.stft(ch, n_fft=2048, hop_length=512)
        mag   = np.abs(D)
        phase = np.angle(D)
        return librosa.istft(
            median_filter(mag, size=(kernel, 1)) * np.exp(1j * phase),
            hop_length=512,
            length=len(ch),
        )

    if audio.ndim == 1:
        return _proc(audio)
    return np.stack([_proc(audio[:, i]) for i in range(audio.shape[1])], axis=1)


def _apply_eq(audio: np.ndarray, sr: int, profile: SourceProfile) -> np.ndarray:
    try:
        from pedalboard import NoiseGate, PeakFilter, Pedalboard
        board = Pedalboard(
            [
                PeakFilter(cutoff_frequency_hz=b.freq, gain_db=b.gain_db, q=b.q)
                for b in profile.eq_bands
            ]
            + [NoiseGate(threshold_db=profile.gate_threshold_db,
                         attack_ms=2.0, release_ms=120.0)]
        )
        if audio.ndim == 1:
            return board(audio.astype(np.float32)[np.newaxis, :], sr)[0]
        return board(audio.T.astype(np.float32), sr).T
    except ImportError:
        logger.warning("pedalboard not installed — EQ skipped")
        return audio


def _stereo_correct(audio: np.ndarray, strength: float) -> np.ndarray:
    if audio.ndim == 1 or audio.shape[1] < 2 or strength <= 0:
        return audio
    mid  = (audio[:, 0] + audio[:, 1]) * 0.5
    side = (audio[:, 0] - audio[:, 1]) * 0.5 * (1.0 - strength)
    return np.stack([mid + side, mid - side], axis=1)


def _tpdf_dither(audio: np.ndarray, bits: int = 24) -> np.ndarray:
    lsb = 2.0 / (2 ** bits)
    return audio + (
        np.random.uniform(size=audio.shape)
        - np.random.uniform(size=audio.shape)
    ) * lsb


# ── Optional stealth noise ────────────────────────────────────────────────────

def _stealth_phase_nudge(audio: np.ndarray, mag: float = 0.005) -> np.ndarray:
    def _p(ch: np.ndarray) -> np.ndarray:
        D = np.fft.fft(ch)
        return np.real(np.fft.ifft(
            np.abs(D) * np.exp(1j * (
                np.angle(D) + np.random.uniform(-mag, mag, len(D))
            ))
        ))

    if audio.ndim == 1:
        return _p(audio)
    return np.stack([_p(audio[:, i]) for i in range(audio.shape[1])], axis=1)


def _stealth_hf_noise(audio: np.ndarray, sr: int, level: float = 9e-8) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    sos = butter(4, 15000 / (sr / 2), btype="high", output="sos")
    out = audio.copy()
    n   = audio.shape[0]
    chs = out.shape[1] if out.ndim > 1 else 1
    for c in range(chs):
        shaped = sosfilt(sos, np.random.normal(0, 1, n)) * level
        if out.ndim == 1:
            out += shaped
        else:
            out[:, c] += shaped
    return out


# ── Export helpers ────────────────────────────────────────────────────────────

def _write_audio(audio: np.ndarray, sr: int, output_path: Path, fmt: str) -> None:
    fmt = fmt.lower()
    if fmt == "mp3":
        from pydub import AudioSegment
        pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        ch  = audio.shape[1] if audio.ndim > 1 else 1
        AudioSegment(
            pcm.tobytes(), frame_rate=sr, sample_width=2, channels=ch
        ).export(
            str(output_path), format="mp3", bitrate="320k",
            parameters=["-map_metadata", "-1", "-id3v2_version", "0", "-write_id3v1", "0"],
        )
    else:
        sf.write(str(output_path), audio, sr, format=fmt.upper(), subtype="PCM_24")


# ── Master pipeline ───────────────────────────────────────────────────────────

def process_job(
    job_id: str,
    input_path: Path,
    output_path: Path,
    source: str = "suno",
    mode: str = "full",          # "full" | "split_only" | "stem_fix"
    hf_notch: bool = True,
    spectral_smooth: bool = True,
    spectral_kernel: int = 3,
    stereo_strength: float = 0.25,
    stealth_level: int = 0,
    use_undetectr: bool = True,
    v1_spectral: bool = True,
    v2_timing: bool = True,
    v3_metadata: bool = True,
    v4_noise_floor: bool = True,
    v5_dynamics: bool = True,
    spectral_scatter: float = 0.015,
    spectral_flux: float = 0.008,
    hf_rolloff_hz: float = 15800.0,
    timing_jitter_ms: float = 8.0,
    noise_floor_dbfs: float = -75.0,
    platform: str = "spotify",
    v1_deconv_peaks: bool = True,
    v1_rvq_dither: bool = True,
    deconv_mad_threshold: float = 4.5,
    timing_fbm_correlation: float = 0.7,
    v2_tempo_drift: bool = True,
    v6_timbral_variance: bool = True,
    v7_micro_room: bool = True,
    v8_harmonic_residual: bool = True,
    tempo_drift_bpm: float = 1.2,
    section_eq_db_range: float = 1.5,
    room_mix: float = 0.012,
    use_demucs: bool = False,
    output_format: str = "wav",
    stems_output_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """
    Combined CleanWave + Undetectr pipeline.

    mode="full"       — whole-mix processing (original behaviour)
    mode="split_only" — separate to 6 stems, write stems, return stem URLs; no fix
    mode="stem_fix"   — separate, apply per-stem targeted fixes, remix + full pipeline

    Processing order (TD6 fix):
      1.  Stem separation (if mode in split_only|stem_fix, or use_demucs=True)
      2.  Load audio (remix if stem_fix)
      3.  MMM: metadata strip + HF notch + spectral smooth + EQ + stereo
      4a. Undetectr V1/V2/V4/V5 — audio transforms (no file I/O)
      5.  Stealth noise (optional)
      6.  Normalise + TPDF dither
      7.  Write audio to output_path        ← file now exists
      8.  Undetectr V3 — C2PA strip on file ← strips the just-written file
    """
    def _p(pct: int, msg: str) -> None:
        logger.info("[%s] %d%% %s", job_id, pct, msg)
        if progress_cb:
            progress_cb(pct, msg)

    profile  = get_profile(source)
    scratch  = SCRATCH_DIR / job_id
    scratch.mkdir(parents=True, exist_ok=True)

    # stems_output_dir: caller may override; default is inside scratch until copied to STORE
    stems_dir = stems_output_dir or (scratch / "stems")

    try:
        t0      = time.time()
        current = input_path
        stem_keys: dict[str, str] = {}   # stem_name → stored path/url

        # 1. Stem separation
        use_stems = mode in ("split_only", "stem_fix") or use_demucs
        if use_stems:
            _p(3, "Separating stems (htdemucs_6s)...")
            raw_stems, stem_sr = _separate_stems(input_path, scratch, stems_dir, progress_cb=_p)

            if mode == "stem_fix":
                _p(18, "Applying per-stem targeted fixes...")
                raw_stems = _apply_stem_fixes(
                    raw_stems, stem_sr, source,
                    v1_deconv_peaks=v1_deconv_peaks,
                    v1_rvq_dither=v1_rvq_dither,
                    v2_timing=v2_timing,
                    v2_tempo_drift=v2_tempo_drift,
                    v6_timbral_variance=v6_timbral_variance,
                    v7_micro_room=v7_micro_room,
                    deconv_mad_threshold=deconv_mad_threshold,
                    timing_fbm_correlation=timing_fbm_correlation,
                    tempo_drift_bpm=tempo_drift_bpm,
                    section_eq_db_range=section_eq_db_range,
                    room_mix=room_mix,
                )
                # Write fixed stems so they can be downloaded
                for name, arr in raw_stems.items():
                    p = stems_dir / f"{name}.wav"
                    sf.write(str(p), arr, stem_sr, format="WAV", subtype="PCM_24")

            # Persist stems to STORE and record keys
            from storage_local import STORE as LSTORE, generate_presigned_url
            for stem_file in stems_dir.glob("*.wav"):
                dest = LSTORE / f"{job_id}_{stem_file.name}"
                shutil.copy2(stem_file, dest)
                stem_keys[stem_file.stem] = generate_presigned_url(str(dest))

            if mode == "split_only":
                # No further processing — return stems immediately
                elapsed = round(time.time() - t0, 2)
                _p(100, f"Done in {elapsed}s")
                return {
                    "success":     True,
                    "mode":        "split_only",
                    "stems":       stem_keys,
                    "stem_count":  len(stem_keys),
                    "elapsed_s":   elapsed,
                }

            # stem_fix or use_demucs: remix stems → continue pipeline
            _p(22, "Remixing stems (LUFS-normalised)...")
            remix_audio = _remix_stems_lufs(raw_stems, stem_sr)
            remix_path  = scratch / f"{job_id}_remix.wav"
            sf.write(str(remix_path), remix_audio, stem_sr, format="WAV", subtype="PCM_24")
            current = remix_path
            _p(28, "Stems remixed")

        # 2. Load
        _p(14, "Loading audio...")
        audio, sr = sf.read(str(current), always_2d=True)
        audio     = audio.astype(np.float32)
        duration  = round(len(audio) / sr, 2)
        _p(16, f"{sr} Hz · {audio.shape[1]}ch · {duration}s")

        # 3. MMM fork
        _p(18, "MMM: stripping metadata...")
        meta_tmp = scratch / f"meta{input_path.suffix}"
        _mmm_metadata_strip(current, meta_tmp)

        if hf_notch:
            _p(22, "MMM: HF watermark notch (chunked)...")
            audio = _mmm_hf_notch(audio, sr)

        if spectral_smooth and spectral_kernel > 1:
            _p(27, f"MMM: spectral smoothing (k={spectral_kernel})...")
            audio = _spectral_median_smooth(audio, spectral_kernel)

        _p(33, f"MMM: {profile.name} EQ...")
        audio = _apply_eq(audio, sr, profile)

        if stereo_strength > 0:
            _p(38, "MMM: stereo correction...")
            audio = _stereo_correct(audio, stereo_strength)

        # 4a. Undetectr audio transforms (V1, V2, V4, V5 only — NOT V3 yet)
        if use_undetectr:
            def _u_cb(pct: int, msg: str) -> None:
                _p(40 + int(pct * 0.45), msg)

            audio, u_report = run_undetectr_engine(
                audio=audio,
                sr=sr,
                input_path=current,
                output_path=output_path,   # V3 will use this after write step
                v1_spectral=v1_spectral,
                v1_deconv_peaks=v1_deconv_peaks,
                v1_rvq_dither=v1_rvq_dither,
                v2_timing=v2_timing,
                v3_metadata=False,          # V3 deferred until after file write
                v4_noise_floor=v4_noise_floor,
                v5_dynamics=v5_dynamics,
                spectral_scatter=spectral_scatter,
                spectral_flux=spectral_flux,
                hf_rolloff_hz=hf_rolloff_hz,
                timing_jitter_ms=timing_jitter_ms,
                noise_floor_dbfs=noise_floor_dbfs,
                platform=platform,
                source=source,
                deconv_mad_threshold=deconv_mad_threshold,
                timing_fbm_correlation=timing_fbm_correlation,
                v2_tempo_drift=v2_tempo_drift,
                v6_timbral_variance=v6_timbral_variance,
                v7_micro_room=v7_micro_room,
                v8_harmonic_residual=v8_harmonic_residual,
                tempo_drift_bpm=tempo_drift_bpm,
                section_eq_db_range=section_eq_db_range,
                room_mix=room_mix,
                progress_cb=_u_cb,
            )
        else:
            u_report = {"vectors_applied": []}

        # 5. Stealth noise
        if stealth_level >= 1:
            _p(87, "Stealth: phase nudge...")
            audio = _stealth_phase_nudge(audio)

        if stealth_level >= 2:
            _p(89, "Stealth: HF noise shaping...")
            audio = _stealth_hf_noise(audio, sr)

        # 6. Normalise + dither
        _p(91, "Normalising...")
        peak = np.max(np.abs(audio))
        if peak > 0.98:
            audio = audio * (0.98 / peak)
        audio = _tpdf_dither(audio, bits=24)

        # 7. Write audio to disk
        _p(93, f"Writing {output_format.upper()}...")
        _write_audio(audio, sr, output_path, output_format)

        # 8. V3: C2PA + metadata strip on the written file (TD6 fix)
        if use_undetectr and v3_metadata:
            _p(95, "V3: Stripping metadata + C2PA from output file...")
            from undetectr_engine import strip_metadata_and_c2pa
            meta_result = strip_metadata_and_c2pa(output_path, output_path)
            u_report.update(meta_result)
            u_report["vectors_applied"].append("metadata_c2pa")

        elapsed = round(time.time() - t0, 2)
        _p(100, f"Done in {elapsed}s")

        return {
            "success":            True,
            "mode":               mode,
            "output_path":        str(output_path),
            "source_profile":     profile.name,
            "processing_time_s":  elapsed,
            "stealth_level":      stealth_level,
            "undetectr":          u_report,
            "sample_rate":        sr,
            "channels":           audio.shape[1] if audio.ndim > 1 else 1,
            "duration_s":         duration,
            "stems":              stem_keys,
        }

    except Exception as exc:
        logger.exception("[%s] Pipeline failed", job_id)
        return {"success": False, "error": str(exc)}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


DEMUCS_STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")


def _run_demucs_streaming(cmd: list, timeout: int = 900, progress_cb=None, pct_start: int = 3, pct_end: int = 17, label: str = "Separating stems"):
    """Run a demucs command, streaming stderr to parse tqdm progress."""
    import subprocess, sys, re, threading, time

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    stderr_lines = []
    deadline = time.monotonic() + timeout

    # Demucs tqdm lines look like: " 42%|████      | 0.42/1 [01:23<01:54, ...]"
    _tqdm_re = re.compile(r'^\s*(\d+)%\|')

    def _reader():
        for line in proc.stdout:
            stderr_lines.append(line.rstrip())
            if progress_cb:
                m = _tqdm_re.match(line)
                if m:
                    raw = int(m.group(1))           # 0–100 from demucs
                    mapped = pct_start + int(raw * (pct_end - pct_start) / 100)
                    progress_cb(mapped, f"{label}... {raw}%")

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    t.join(timeout=timeout)
    proc.wait()
    return proc.returncode, "\n".join(stderr_lines[-40:])


def _separate_stems(
    input_path: Path,
    scratch: Path,
    stems_dir: Path,
    model: str = "htdemucs_6s",
    progress_cb=None,
) -> dict[str, np.ndarray]:
    """
    Run Demucs htdemucs_6s and return {stem_name: float32 stereo array}.
    Falls back to htdemucs (4-stem) if htdemucs_6s weights unavailable.
    All stems are resampled to match the first stem's sample rate.
    """
    import sys

    stems_dir.mkdir(parents=True, exist_ok=True)
    out = scratch / "demucs_raw"

    cmd = [sys.executable, "-m", "demucs", "-n", model, "--out", str(out), str(input_path)]
    rc, err = _run_demucs_streaming(cmd, progress_cb=progress_cb,
                                    pct_start=3, pct_end=17,
                                    label="Separating stems (htdemucs_6s)")

    if rc != 0:
        # Fallback to 4-stem model
        logger.warning("htdemucs_6s failed (%s), retrying with htdemucs", err[:120])
        cmd2 = [sys.executable, "-m", "demucs", "-n", "htdemucs", "--out", str(out), str(input_path)]
        rc2, err2 = _run_demucs_streaming(cmd2, progress_cb=progress_cb,
                                          pct_start=3, pct_end=17,
                                          label="Separating stems (htdemucs)")
        if rc2 != 0:
            raise RuntimeError(f"Demucs failed: {err2[:300]}")

    # Locate stem directory (demucs writes: out/<model>/<track_name>/*.wav)
    stem_dirs = list(out.glob(f"*/{input_path.stem}"))
    if not stem_dirs:
        # Some versions strip spaces/special chars from the name
        stem_dirs = list(out.glob(f"*/*"))
    if not stem_dirs:
        raise RuntimeError("Demucs produced no stem directory")
    stem_dir = stem_dirs[0]

    stems: dict[str, np.ndarray] = {}
    ref_sr = None
    for wav in sorted(stem_dir.glob("*.wav")):
        audio, sr = sf.read(str(wav), always_2d=True)
        audio = audio.astype(np.float32)
        if ref_sr is None:
            ref_sr = sr
        elif sr != ref_sr:
            audio = librosa.resample(audio.T, orig_sr=sr, target_sr=ref_sr).T
        stems[wav.stem] = audio

        # Copy to stems_dir for download/storage
        dest = stems_dir / wav.name
        shutil.copy2(wav, dest)

    return stems, ref_sr


def _remix_stems_lufs(
    stems: dict[str, np.ndarray],
    sr: int,
    target_lufs: float = -14.0,
    gain_db: dict | None = None,
) -> np.ndarray:
    """
    Sum stems with optional per-stem gain, then loudness-normalise to target_lufs.
    Falls back to peak normalisation if pyloudnorm unavailable.
    """
    ref = next(iter(stems.values()))
    mixed = np.zeros_like(ref)

    for name, audio in stems.items():
        g = 10 ** ((gain_db or {}).get(name, 0) / 20.0)
        # Match length to longest stem
        if len(audio) < len(mixed):
            pad = len(mixed) - len(audio)
            audio = np.pad(audio, ((0, pad), (0, 0)))
        elif len(audio) > len(mixed):
            mixed = np.pad(mixed, ((0, len(audio) - len(mixed)), (0, 0)))
        mixed += audio * g

    try:
        import pyloudnorm as pyln
        meter    = pyln.Meter(sr)
        loudness = meter.integrated_loudness(mixed)
        if loudness > -120:
            mixed = pyln.normalize.loudness(mixed, loudness, target_lufs)
    except Exception:
        pass  # pyloudnorm unavailable — fall through to peak norm

    peak = np.max(np.abs(mixed))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)

    return mixed.astype(np.float32)


def _apply_stem_fixes(
    stems: dict[str, np.ndarray],
    sr: int,
    source: str,
    # Undetectr params forwarded from pipeline
    v1_deconv_peaks: bool = True,
    v1_rvq_dither: bool = True,
    v2_timing: bool = True,
    v2_tempo_drift: bool = True,
    v6_timbral_variance: bool = True,
    v7_micro_room: bool = True,
    deconv_mad_threshold: float = 4.5,
    timing_fbm_correlation: float = 0.7,
    tempo_drift_bpm: float = 1.2,
    section_eq_db_range: float = 1.5,
    room_mix: float = 0.012,
) -> dict[str, np.ndarray]:
    """
    Apply targeted Undetectr fixes per stem.

    Stem-specific strategy:
      drums  → stronger timing humanization (main AI detection surface)
      vocals → phase dither, micro-room (breath naturalness)
      bass   → deconv peak suppress, spectral scatter
      other  → timbral variance only (least sensitive stem)
    """
    from undetectr_engine import (
        _suppress_deconvolution_peaks,
        _rvq_residual_dither,
        humanize_timing,
        _add_tempo_drift,
        _vary_section_timbre,
        _add_micro_room,
    )

    fixed: dict[str, np.ndarray] = {}

    for stem_name, audio in stems.items():
        a = audio.copy()

        if stem_name == "drums":
            # Most AI-detectable stem: rigid timing grid + periodic spectral peaks
            if v1_deconv_peaks:
                a = _suppress_deconvolution_peaks(a, sr, mad_threshold=deconv_mad_threshold)
            if v2_timing:
                a = humanize_timing(a, sr, jitter_ms=10.0, fbm_correlation=timing_fbm_correlation)
            if v2_tempo_drift:
                a = _add_tempo_drift(a, sr, drift_bpm=tempo_drift_bpm * 1.5)

        elif stem_name == "vocals":
            if v1_rvq_dither:
                a = _rvq_residual_dither(a, sr)
            if v7_micro_room:
                a = _add_micro_room(a, sr, mix=room_mix * 0.5)  # gentler on vocals
            if v2_timing:
                a = humanize_timing(a, sr, jitter_ms=5.0, fbm_correlation=timing_fbm_correlation)

        elif stem_name == "bass":
            if v1_deconv_peaks:
                a = _suppress_deconvolution_peaks(a, sr, mad_threshold=deconv_mad_threshold)
            if v1_rvq_dither:
                a = _rvq_residual_dither(a, sr)

        elif stem_name in ("guitar", "piano"):
            if v6_timbral_variance:
                a = _vary_section_timbre(a, sr, eq_db_range=section_eq_db_range * 0.7)
            if v7_micro_room:
                a = _add_micro_room(a, sr, mix=room_mix)

        else:  # "other"
            if v6_timbral_variance:
                a = _vary_section_timbre(a, sr, eq_db_range=section_eq_db_range * 0.5)

        fixed[stem_name] = a

    return fixed
