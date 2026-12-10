"""
Celery task definitions for CleanWave.

Fixes applied (from code review):
  TD2  — Removed hardcoded C:/laragon path; uses SCRATCH_DIR env var
  TD11 — Storage import moved to lazy factory; safe at test/bootstrap time
  H5   — Module-level conditional import eliminated
  L1   — One statement per line throughout
  Celery retry — raises MaxRetriesExceededError on final failure
"""

import logging
import os
import sys
from pathlib import Path

# Ensure the worker directory is on sys.path regardless of where Celery is launched from
_WORKER_DIR = str(Path(__file__).parent)
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)

from celery import Celery
from celery.exceptions import MaxRetriesExceededError
from celery.utils.log import get_task_logger

from pipeline import process_job

logger = get_task_logger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
SCRATCH   = Path(os.getenv("SCRATCH_DIR", "C:/laragon/tmp/cleanwave"))
SCRATCH.mkdir(parents=True, exist_ok=True)

celery_app = Celery("cleanwave", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
)


# ── TD11: lazy storage factory — safe for testing/mocking ─────────────────────
def _storage():
    """Return the appropriate storage module at call-time, not import-time."""
    backend = os.getenv("STORAGE_BACKEND", "local")
    if backend == "local":
        import storage_local as s
    else:
        import storage as s
    return s


@celery_app.task(bind=True, name="cleanwave.process_audio", max_retries=1)
def process_audio(
    self,
    job_id: str,
    input_key: str,
    mode: str = "full",
    # MMM settings
    source: str = "suno",
    hf_notch: bool = True,
    spectral_smooth: bool = True,
    spectral_kernel: int = 3,
    stereo_strength: float = 0.25,
    stealth_level: int = 0,
    # Undetectr settings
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
    # Other
    use_demucs: bool = False,
    output_format: str = "wav",
):
    store = _storage()
    store.set_job_status(job_id, "processing", 5, "Starting...")

    # TD2: use SCRATCH_DIR env var, not hardcoded path
    local_output = SCRATCH / f"{job_id}_out.{output_format}"

    try:
        local_input = store.download_input(input_key, job_id)

        def _cb(pct: int, msg: str):
            scaled = 8 + int(pct * 0.88)
            store.update_progress(job_id, scaled, msg)
            self.update_state(
                state="PROGRESS",
                meta={"percent": scaled, "message": msg},
            )

        result = process_job(
            job_id=job_id,
            input_path=local_input,
            output_path=local_output,
            source=source,
            mode=mode,
            hf_notch=hf_notch,
            spectral_smooth=spectral_smooth,
            spectral_kernel=spectral_kernel,
            stereo_strength=stereo_strength,
            stealth_level=stealth_level,
            use_undetectr=use_undetectr,
            v1_spectral=v1_spectral,
            v2_timing=v2_timing,
            v3_metadata=v3_metadata,
            v4_noise_floor=v4_noise_floor,
            v5_dynamics=v5_dynamics,
            spectral_scatter=spectral_scatter,
            spectral_flux=spectral_flux,
            hf_rolloff_hz=hf_rolloff_hz,
            timing_jitter_ms=timing_jitter_ms,
            noise_floor_dbfs=noise_floor_dbfs,
            platform=platform,
            v1_deconv_peaks=v1_deconv_peaks,
            v1_rvq_dither=v1_rvq_dither,
            deconv_mad_threshold=deconv_mad_threshold,
            timing_fbm_correlation=timing_fbm_correlation,
            v2_tempo_drift=v2_tempo_drift,
            v6_timbral_variance=v6_timbral_variance,
            v7_micro_room=v7_micro_room,
            v8_harmonic_residual=v8_harmonic_residual,
            tempo_drift_bpm=tempo_drift_bpm,
            section_eq_db_range=section_eq_db_range,
            room_mix=room_mix,
            use_demucs=use_demucs,
            output_format=output_format,
            progress_cb=_cb,
        )

        if not result["success"]:
            raise RuntimeError(result.get("error", "Pipeline returned failure"))

        extra: dict = {"stats": result}

        if result.get("mode") == "split_only":
            # No mixed output file — stems are already stored
            extra["stems"] = result.get("stems", {})
        else:
            output_key = store.upload_output(local_output, job_id)
            local_output.unlink(missing_ok=True)
            extra["output_key"] = output_key
            if result.get("stems"):
                extra["stems"] = result["stems"]

        local_input.unlink(missing_ok=True)

        store.set_job_status(job_id, "done", 100, "Complete", extra=extra)
        return {"job_id": job_id, **extra}

    except Exception as exc:
        logger.exception("Job %s failed: %s", job_id, exc)
        store.set_job_status(job_id, "error", 0, "Processing failed — check server logs")
        local_output.unlink(missing_ok=True)  # clean up partial output

        if self.request.retries == 0:
            raise self.retry(exc=exc, countdown=5)
        # L1: raise typed exception on final failure
        raise MaxRetriesExceededError(f"Job {job_id} failed after retries: {exc}") from exc
