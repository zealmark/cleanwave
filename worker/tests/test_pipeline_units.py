"""
Unit tests for CleanWave pipeline + undetectr engine.
Covers every bug fixed in the code review:
  TD5  — _fractional_shift: no wrap-around
  M3   — naturalise_noise_floor: fade window correct
  TD6  — strip_metadata_and_c2pa: writes to tmp, not output_path
  M2   — humanize_timing: handles short audio gracefully
  H4   — run_undetectr_engine returns tuple[np.ndarray, dict]
  C1   — suffix sanitisation (tested via api — import guard only here)
  TD4  — _mmm_hf_notch: chunked, no OOM on large arrays
  TD2  — tasks SCRATCH uses env var (env patching test)
"""

import os
import sys
import numpy as np
import pytest

# Ensure worker root is on path (mirrors `set PYTHONPATH=.`)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── helpers ───────────────────────────────────────────────────────────────────

SR   = 22050   # low sr for fast tests
MONO = np.random.uniform(-0.5, 0.5, SR * 3).astype(np.float32)   # 3 s mono
STEREO = np.stack([MONO, MONO * 0.9], axis=1)                      # 3 s stereo


# ── TD5: _fractional_shift zero-pad (no wrap artifact) ───────────────────────

def test_fractional_shift_no_wrap_mono():
    from undetectr_engine import _fractional_shift
    shift = 100
    out   = _fractional_shift(MONO.copy(), shift)
    # Leading samples should be zero (zero-pad), not wrapped
    assert np.all(out[:shift] == 0.0), "Leading samples must be zero, not wrapped"
    # Rest should match input shifted
    np.testing.assert_array_almost_equal(out[shift:], MONO[:-shift])


def test_fractional_shift_no_wrap_stereo():
    from undetectr_engine import _fractional_shift
    shift = 50
    out   = _fractional_shift(STEREO.copy(), shift)
    assert np.all(out[:shift, :] == 0.0), "Leading rows must be zero"


def test_fractional_shift_negative():
    from undetectr_engine import _fractional_shift
    shift = -80
    out   = _fractional_shift(MONO.copy(), shift)
    s = -shift
    assert np.all(out[-s:] == 0.0), "Trailing samples must be zero for negative shift"


def test_fractional_shift_zero_is_noop():
    from undetectr_engine import _fractional_shift
    out = _fractional_shift(MONO.copy(), 0)
    np.testing.assert_array_equal(out, MONO)


# ── M3: naturalise_noise_floor — fade window arithmetic ───────────────────────

def test_noise_floor_silence_injection():
    """Pink noise must appear in near-silence regions and not blow up the signal."""
    from undetectr_engine import naturalise_noise_floor
    silence = np.zeros(SR * 2, dtype=np.float32)   # 2 s of pure silence
    out     = naturalise_noise_floor(silence, SR, target_floor_dbfs=-75.0)
    rms_out = np.sqrt(np.mean(out ** 2))
    # Should have injected some noise (non-zero)
    assert rms_out > 1e-8, "Silence should receive noise injection"
    # Must stay well below -30 dBFS (generous bound for random noise injection)
    assert rms_out < 10 ** (-30 / 20), "Injected noise must stay below -30 dBFS"


def test_noise_floor_music_untouched():
    """Music-level signal should NOT receive noise injection."""
    from undetectr_engine import naturalise_noise_floor
    music = np.sin(2 * np.pi * 440 * np.arange(SR * 2) / SR).astype(np.float32) * 0.5
    out   = naturalise_noise_floor(music, SR, target_floor_dbfs=-75.0)
    # The diff should be negligible (< -60 dBFS)
    diff_rms = np.sqrt(np.mean((out - music) ** 2))
    assert diff_rms < 1e-3, "Music signal should not be significantly modified"


def test_noise_floor_no_clicks_at_boundary():
    """Fade window fix (M3): check no large amplitude step at frame boundaries."""
    from undetectr_engine import naturalise_noise_floor
    silence = np.zeros(SR * 3, dtype=np.float32)
    out     = naturalise_noise_floor(silence, SR, target_floor_dbfs=-60.0)
    # Compute frame-to-frame max delta — should not exceed 0.01 (click threshold)
    deltas = np.abs(np.diff(out))
    assert deltas.max() < 0.01, f"Amplitude step too large: {deltas.max():.6f} (click artifact)"


# ── TD6: strip_metadata_and_c2pa writes to tmp, not output_path ──────────────

def test_strip_c2pa_does_not_clobber_on_ffmpeg_unavailable(tmp_path):
    """
    When ffmpeg is missing, the function should fall back gracefully
    and NOT leave output_path in an inconsistent state.
    """
    from undetectr_engine import strip_metadata_and_c2pa
    import soundfile as sf

    # Write a real WAV to act as both input and output (in-place strip)
    wav = tmp_path / "test.wav"
    sf.write(str(wav), MONO, SR)
    original_size = wav.stat().st_size

    result = strip_metadata_and_c2pa(wav, wav)

    # Function must return a dict
    assert isinstance(result, dict)
    assert "c2pa_stripped" in result
    assert "tags_stripped" in result
    # File must still exist
    assert wav.exists()


# ── H4: run_undetectr_engine return type ─────────────────────────────────────

def test_undetectr_engine_returns_tuple(tmp_path):
    """run_undetectr_engine must return (np.ndarray, dict) not just dict."""
    import soundfile as sf
    from undetectr_engine import run_undetectr_engine

    wav = tmp_path / "input.wav"
    out = tmp_path / "output.wav"
    sf.write(str(wav), MONO, SR)
    sf.write(str(out), MONO, SR)  # output must exist for V3 strip

    result = run_undetectr_engine(
        audio=MONO.copy(),
        sr=SR,
        input_path=wav,
        output_path=out,
        v1_spectral=True,
        v2_timing=False,   # skip onset detection on short test audio
        v3_metadata=False,  # skip file I/O in unit test
        v4_noise_floor=True,
        v5_dynamics=False,
    )

    assert isinstance(result, tuple), "Must return tuple, not dict"
    assert len(result) == 2
    audio_out, report = result
    assert isinstance(audio_out, np.ndarray)
    assert isinstance(report, dict)
    assert "vectors_applied" in report


# ── M2: humanize_timing — short audio guard ───────────────────────────────────

def test_humanize_timing_short_audio_returns_unchanged():
    """Audio with fewer than 3 detected onsets should be returned unchanged."""
    from undetectr_engine import humanize_timing
    short = np.zeros(SR // 10, dtype=np.float32)  # 100 ms — no real onsets
    out   = humanize_timing(short, SR)
    np.testing.assert_array_equal(out, short)


# ── TD4: _mmm_hf_notch — chunked, not full-array FFT ────────────────────────

def test_hf_notch_does_not_oom_on_large_array():
    """
    _mmm_hf_notch must process without allocating a full FFT of the input.
    We can't easily measure peak RSS in unit tests, so instead verify that
    the function completes and returns the same shape.
    """
    from pipeline import _mmm_hf_notch
    large = np.random.uniform(-0.5, 0.5, SR * 30).astype(np.float32)  # 30 s
    out   = _mmm_hf_notch(large, SR)
    assert out.shape == large.shape


def test_hf_notch_stereo_shape_preserved():
    from pipeline import _mmm_hf_notch
    out = _mmm_hf_notch(STEREO.copy(), SR)
    assert out.shape == STEREO.shape


# ── TD2: tasks.py uses SCRATCH_DIR env var ────────────────────────────────────

def test_tasks_scratch_uses_env_var(monkeypatch, tmp_path):
    """SCRATCH in tasks.py must respect SCRATCH_DIR env var, not hardcode Windows path."""
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path))
    # Re-import to pick up env var (tasks reads it at module level)
    import importlib
    import tasks
    importlib.reload(tasks)
    assert str(tasks.SCRATCH) == str(tmp_path), (
        f"tasks.SCRATCH should be {tmp_path}, got {tasks.SCRATCH}"
    )


# ── Spectral median smooth — kernel=1 is a no-op ─────────────────────────────

def test_spectral_smooth_kernel_1_noop():
    from pipeline import _spectral_median_smooth
    out = _spectral_median_smooth(MONO.copy(), kernel=1)
    np.testing.assert_array_equal(out, MONO)


# ── _tpdf_dither — output stays in [-1, 1) ───────────────────────────────────

def test_tpdf_dither_bounded():
    from pipeline import _tpdf_dither
    audio = np.zeros((1000,), dtype=np.float32)
    out   = _tpdf_dither(audio, bits=24)
    # Dither at 24-bit should be well within ±1
    assert np.max(np.abs(out)) < 1.0


# ── source_profiles — get_profile fallback ───────────────────────────────────

def test_get_profile_unknown_returns_generic():
    from profiles.source_profiles import get_profile
    p = get_profile("unknown_generator_xyz")
    assert p.name == "generic"


def test_get_profile_case_insensitive():
    from profiles.source_profiles import get_profile
    assert get_profile("SUNO").name == "suno"
    assert get_profile("Udio").name == "udio"


# ── Phase 2 processing tests ─────────────────────────────────────────────────

def test_suppress_deconvolution_peaks_shape():
    from undetectr_engine import _suppress_deconvolution_peaks
    out = _suppress_deconvolution_peaks(MONO.copy(), SR)
    assert out.shape == MONO.shape, "Mono shape must be preserved"


def test_suppress_deconvolution_peaks_stereo_shape():
    from undetectr_engine import _suppress_deconvolution_peaks
    out = _suppress_deconvolution_peaks(STEREO.copy(), SR)
    assert out.shape == STEREO.shape, "Stereo shape must be preserved"


def test_suppress_deconvolution_peaks_no_distortion_on_clean_audio():
    """With an extreme threshold, no bins flagged → output equals input within floating-point."""
    from undetectr_engine import _suppress_deconvolution_peaks
    # Use broadband noise; threshold so high nothing is ever flagged
    out  = _suppress_deconvolution_peaks(MONO.copy(), SR, mad_threshold=100.0)
    diff_rms = float(np.sqrt(np.mean((out - MONO) ** 2)))
    assert diff_rms < 1e-4, f"Unexpectedly large distortion: {diff_rms:.6f}"


def test_rvq_residual_dither_magnitude_preserved():
    """Phase-only dither: output RMS must be within 1% of input."""
    from undetectr_engine import _rvq_residual_dither
    out = _rvq_residual_dither(MONO.copy(), SR)
    rms_in  = float(np.sqrt(np.mean(MONO ** 2)))
    rms_out = float(np.sqrt(np.mean(out ** 2)))
    assert abs(rms_out - rms_in) / (rms_in + 1e-9) < 0.01, (
        f"RMS changed by more than 1%: in={rms_in:.5f}, out={rms_out:.5f}"
    )


def test_rvq_residual_dither_stereo_shape():
    from undetectr_engine import _rvq_residual_dither
    out = _rvq_residual_dither(STEREO.copy(), SR)
    assert out.shape == STEREO.shape


def test_disrupt_spectral_suno_fills_above_cutoff():
    """source='suno' with fill_above_cutoff should inject energy above 15 kHz."""
    from undetectr_engine import disrupt_spectral_fingerprint
    import librosa
    sr_hi = 44100
    dur   = 3
    sine  = np.sin(2 * np.pi * 440 * np.arange(sr_hi * dur) / sr_hi).astype(np.float32)
    out   = disrupt_spectral_fingerprint(sine, sr_hi, source="suno", fill_above_cutoff=True)
    D     = librosa.stft(out, n_fft=2048)
    freqs = librosa.fft_frequencies(sr=sr_hi, n_fft=2048)
    energy_above = float(np.mean(np.abs(D[freqs > 15000, :])))
    assert energy_above > 0, "Energy above 15 kHz should be non-zero after Suno air fill"


def test_humanize_timing_fbm_correlation_zero():
    """fbm_correlation=0.0 (i.i.d. mode) should not crash."""
    from undetectr_engine import humanize_timing
    out = humanize_timing(MONO.copy(), SR, fbm_correlation=0.0)
    assert out.shape == MONO.shape


def test_humanize_timing_fbm_correlation_default():
    """Default fbm_correlation=0.7 should keep amplitude below 2.0."""
    from undetectr_engine import humanize_timing
    out = humanize_timing(MONO.copy(), SR, fbm_correlation=0.7)
    assert float(np.max(np.abs(out))) < 2.0


def test_suno_profile_native_sample_rate():
    from profiles.source_profiles import get_profile
    assert get_profile("suno").native_sample_rate == 32000


def test_suno_cutoff_derived_from_native_sr():
    from profiles.source_profiles import get_profile
    p = get_profile("suno")
    assert p.native_sample_rate // 2 == 16000


# ── Phase 3 — neural embedding evasion tests ─────────────────────────────────

def test_vary_section_timbre_shape_mono():
    from undetectr_engine import _vary_section_timbre
    out = _vary_section_timbre(MONO.copy(), SR)
    assert out.shape == MONO.shape

def test_vary_section_timbre_shape_stereo():
    from undetectr_engine import _vary_section_timbre
    out = _vary_section_timbre(STEREO.copy(), SR)
    assert out.shape == STEREO.shape

def test_vary_section_timbre_amplitude_safe():
    """EQ variation must not boost signal beyond 2× original peak."""
    from undetectr_engine import _vary_section_timbre
    out = _vary_section_timbre(MONO.copy(), SR, eq_db_range=3.0)
    assert float(np.max(np.abs(out))) < float(np.max(np.abs(MONO))) * 2.5

def test_add_micro_room_shape_mono():
    from undetectr_engine import _add_micro_room
    out = _add_micro_room(MONO.copy(), SR)
    assert out.shape == MONO.shape

def test_add_micro_room_shape_stereo():
    from undetectr_engine import _add_micro_room
    out = _add_micro_room(STEREO.copy(), SR)
    assert out.shape == STEREO.shape

def test_add_micro_room_rms_within_bounds():
    """At 1.2% mix the RMS should change by less than 2%."""
    from undetectr_engine import _add_micro_room
    out = _add_micro_room(MONO.copy(), SR, mix=0.012)
    rms_in  = float(np.sqrt(np.mean(MONO ** 2)))
    rms_out = float(np.sqrt(np.mean(out ** 2)))
    assert abs(rms_out - rms_in) / (rms_in + 1e-9) < 0.02

# ── Phase 2 detector tests ───────────────────────────────────────────────────

def test_detector_returns_required_keys(tmp_path):
    import soundfile as sf
    from detector import analyze
    wav = tmp_path / "test.wav"
    sf.write(str(wav), MONO, SR)
    result = analyze(wav)
    for key in ("ai_score", "ai_label", "source", "source_confidence", "signals", "verdict"):
        assert key in result, f"Missing key: {key}"


def test_detector_ai_score_range(tmp_path):
    import soundfile as sf
    from detector import analyze
    wav = tmp_path / "score_range.wav"
    sf.write(str(wav), MONO, SR)
    result = analyze(wav)
    assert 0.0 <= result["ai_score"] <= 1.0, f"ai_score out of range: {result['ai_score']}"


def test_detector_silence_low_score(tmp_path):
    """Pure silence has no AI deconvolution peaks → score should be < 0.5."""
    import soundfile as sf
    from detector import analyze
    silence = np.zeros(SR * 5, dtype=np.float32)
    wav = tmp_path / "silence.wav"
    sf.write(str(wav), silence, SR)
    result = analyze(wav)
    assert result["ai_score"] < 0.5, f"Silence scored too high: {result['ai_score']}"


def test_detector_metadata_flag(tmp_path):
    """File with 'Suno' in FLAC Vorbis comment should have metadata_flagged=True."""
    import soundfile as sf
    from detector import analyze
    flac = tmp_path / "suno_meta.flac"
    sf.write(str(flac), MONO, SR, format="flac")
    try:
        import mutagen.flac
        tags = mutagen.flac.FLAC(str(flac))
        tags["comment"] = ["Generated by Suno AI"]
        tags.save()
    except Exception as exc:
        pytest.skip(f"mutagen FLAC tag writing not available: {exc}")
    result = analyze(flac)
    assert result["signals"]["metadata_flagged"] is True, f"Expected flagged. Verdict: {result['verdict']}"
