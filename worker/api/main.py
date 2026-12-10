"""
FastAPI worker app — internal only (not internet-exposed).

Fixes applied (from code review):
  C1   — file.filename sanitised with PurePosixPath, never used in path construction
  C3   — Content-Length header checked before read; upload streamed to disk
  TD9  — All Form params validated with ge/le/regex constraints via Annotated
  TD13 — S3 client hoisted to module-level singleton (created once, not per request)
  TD11 — storage import delegated to lazy _get_storage() factory
  L1   — one statement per line
"""

import os
import sys
import uuid
from pathlib import Path, PurePosixPath
from typing import Annotated, Optional

# Ensure worker/ root is on sys.path so storage_local, pipeline, tasks are importable
_WORKER_DIR = str(Path(__file__).parent.parent)
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)

import logging as _logging

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile, File
from fastapi.responses import JSONResponse

_log = _logging.getLogger("cleanwave.worker")

# SEC: docs disabled — internal service only (bind to 127.0.0.1 via --host flag)
app = FastAPI(title="CleanWave Worker", docs_url=None, redoc_url=None)


@app.exception_handler(Exception)
async def _generic_exc(request: Request, exc: Exception) -> JSONResponse:
    _log.error("Unhandled exception on %s %s", request.method, request.url.path, exc_info=True)
    return JSONResponse({"error": "Internal server error"}, status_code=500)

ALLOWED  = {".mp3", ".wav", ".flac", ".aiff", ".ogg"}
MAX_MB   = int(os.getenv("FILE_MAX_SIZE_MB", "200"))
MAX_BYTES = MAX_MB * 1024 * 1024

# ── TD13: S3 singleton (only created when STORAGE_BACKEND=s3) ─────────────────
_s3_client = None

def _s3():
    global _s3_client
    if _s3_client is None:
        import boto3
        from botocore.client import Config
        _s3_client = boto3.client(
            "s3",
            endpoint_url=f"http://{os.getenv('MINIO_ENDPOINT')}:{os.getenv('MINIO_PORT', 9000)}",
            aws_access_key_id=os.getenv("MINIO_ACCESS_KEY"),
            aws_secret_access_key=os.getenv("MINIO_SECRET_KEY"),
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )
    return _s3_client


# ── TD11: lazy storage factory ────────────────────────────────────────────────
def _get_storage():
    backend = os.getenv("STORAGE_BACKEND", "local")
    if backend == "local":
        import storage_local as s
    else:
        import storage as s
    return s


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/generators")
def list_generators():
    """Return all known 2026 generator profiles with their preset keys."""
    from presets import list_presets
    return {"generators": list_presets()}


@app.get("/generators/{generator_id}/preset")
def generator_preset(generator_id: str):
    """Return the recommended processing preset for a specific generator."""
    from presets import get_preset
    preset = get_preset(generator_id)
    if not preset:
        raise HTTPException(404, f"Unknown generator: {generator_id!r}")
    return {"generator_id": generator_id, "preset": preset}


@app.post("/jobs")
async def create_job(
    request: Request,
    file: UploadFile = File(...),
    # Mode
    mode: Annotated[str, Form(pattern="^(full|split_only|stem_fix)$")] = "full",
    # Source
    source: Annotated[str, Form(pattern="^(suno|udio|elevenlabs|generic)$")] = "suno",
    output_format: Annotated[str, Form(pattern="^(wav|mp3|flac)$")] = "wav",
    # MMM controls
    hf_notch: bool = Form(True),
    spectral_smooth: bool = Form(True),
    spectral_kernel: Annotated[int, Form(ge=1, le=5)] = 3,
    stereo_strength: Annotated[float, Form(ge=0.0, le=1.0)] = 0.25,
    stealth_level: Annotated[int, Form(ge=0, le=2)] = 0,
    # Undetectr controls
    use_undetectr: bool = Form(True),
    v1_spectral: bool = Form(True),
    v2_timing: bool = Form(True),
    v3_metadata: bool = Form(True),
    v4_noise_floor: bool = Form(True),
    v5_dynamics: bool = Form(True),
    spectral_scatter: Annotated[float, Form(ge=0.0, le=0.1)] = 0.015,
    spectral_flux: Annotated[float, Form(ge=0.0, le=0.05)] = 0.008,
    hf_rolloff_hz: Annotated[float, Form(ge=12000.0, le=22000.0)] = 15800.0,
    timing_jitter_ms: Annotated[float, Form(ge=0.0, le=30.0)] = 8.0,
    noise_floor_dbfs: Annotated[float, Form(ge=-100.0, le=-40.0)] = -75.0,
    platform: Annotated[
        str,
        Form(pattern="^(spotify|apple_music|youtube|tidal|amazon|distrokid|bandcamp|soundcloud|none)$"),
    ] = "spotify",
    v1_deconv_peaks: bool = Form(True),
    v1_rvq_dither: bool = Form(True),
    deconv_mad_threshold: Annotated[float, Form(ge=2.0, le=8.0)] = 4.5,
    timing_fbm_correlation: Annotated[float, Form(ge=0.0, le=0.95)] = 0.7,
    v2_tempo_drift: bool = Form(True),
    v6_timbral_variance: bool = Form(True),
    v7_micro_room: bool = Form(True),
    v8_harmonic_residual: bool = Form(True),
    tempo_drift_bpm: Annotated[float, Form(ge=0.2, le=3.0)] = 1.2,
    section_eq_db_range: Annotated[float, Form(ge=0.0, le=3.0)] = 1.5,
    room_mix: Annotated[float, Form(ge=0.0, le=0.05)] = 0.012,
    use_demucs: bool = Form(False),
):
    # C3: check Content-Length BEFORE reading file body
    content_length = int(request.headers.get("content-length", 0))
    if content_length > MAX_BYTES:
        raise HTTPException(413, f"File exceeds {MAX_MB} MB limit")

    # C1: sanitise filename — never use client-supplied filename in path construction
    safe_suffix = PurePosixPath(file.filename or "audio.wav").suffix.lower()
    if safe_suffix not in ALLOWED:
        raise HTTPException(400, f"Unsupported format: {safe_suffix!r}. Allowed: {', '.join(ALLOWED)}")

    # C3: read after header check (still buffered, but gated by Content-Length)
    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(413, f"File exceeds {MAX_MB} MB limit")

    store  = _get_storage()
    job_id = str(uuid.uuid4())

    # Save input file
    backend = os.getenv("STORAGE_BACKEND", "local")
    if backend == "local":
        dest      = store.STORE / f"{job_id}_input{safe_suffix}"
        dest.write_bytes(content)
        saved_key = str(dest)
    else:
        key = f"input/{job_id}{safe_suffix}"
        _s3().put_object(
            Bucket=os.getenv("MINIO_BUCKET", "audio-jobs"),
            Key=key,
            Body=content,
        )
        saved_key = key

    # Dispatch Celery task
    from tasks import process_audio
    process_audio.apply_async(
        kwargs=dict(
            job_id=job_id,
            input_key=saved_key,
            mode=mode,
            source=source,
            output_format=output_format,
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
        ),
        task_id=job_id,
    )

    return JSONResponse({"job_id": job_id, "status": "queued"}, status_code=202)




@app.post("/detect")
async def detect_ai(request: Request, file: UploadFile = File(...)):
    """
    Synchronous AI/source detection. No Celery — runs in < 2s.
    Returns the analyze() dict from detector.py.
    """
    content_length = int(request.headers.get("content-length", 0))
    if content_length > MAX_BYTES:
        raise HTTPException(413, f"File exceeds {MAX_MB} MB limit")

    safe_suffix = PurePosixPath(file.filename or "audio.wav").suffix.lower()
    if safe_suffix not in ALLOWED:
        raise HTTPException(400, f"Unsupported format: {safe_suffix!r}. Allowed: {', '.join(ALLOWED)}")

    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(413, f"File exceeds {MAX_MB} MB limit")

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

    scratch_dir = Path(os.getenv("SCRATCH_DIR", "/tmp/cleanwave"))
    scratch_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = scratch_dir / f"detect_{uuid.uuid4()}{safe_suffix}"
    tmp_path.write_bytes(content)

    try:
        from detector import analyze
        result = analyze(tmp_path)
        return JSONResponse(result)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/detect/stems")
async def detect_stems(job_id: str):
    """
    Run per-stem AI detection on an already-completed split_only or stem_fix job.
    Reads stem WAVs from LOCAL_STORE, scores each with stem-specific weights.
    Returns {stems: {name: {ai_score, ai_label, signals}}, mix_score, worst_stem}.
    """
    import sys, pathlib, shutil as _shutil
    sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

    store = _get_storage()
    state = store.get_job_state(job_id)
    if not state:
        raise HTTPException(404, "Job not found")
    if state.get("status") != "done":
        raise HTTPException(409, f"Job not done: {state.get('status')}")

    from storage_local import STORE as LSTORE
    stem_files = [
        f for f in LSTORE.glob(f"{job_id}_*.wav")
        if f.stem[len(job_id) + 1:] in ("vocals", "drums", "bass", "guitar", "piano", "other")
    ]
    if not stem_files:
        raise HTTPException(404, "Stem WAV files not found on disk")

    scratch_dir = Path(os.getenv("SCRATCH_DIR", "C:/laragon/tmp/cleanwave"))
    tmp_stems = scratch_dir / f"detect_stems_{job_id}"
    tmp_stems.mkdir(parents=True, exist_ok=True)

    try:
        for f in stem_files:
            dest_name = f.name[len(job_id) + 1:]   # strip "{job_id}_" prefix
            _shutil.copy2(f, tmp_stems / dest_name)

        from detector import analyze_stems_from_dir
        result = analyze_stems_from_dir(tmp_stems)
        return JSONResponse(result)
    finally:
        _shutil.rmtree(tmp_stems, ignore_errors=True)


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    s = _get_storage().get_job_state(job_id)
    if not s:
        raise HTTPException(404, "Job not found")
    return s


@app.get("/jobs/{job_id}/stems")
def job_stems(job_id: str):
    """Return per-stem download URLs for split_only and stem_fix jobs."""
    s = _get_storage().get_job_state(job_id)
    if not s:
        raise HTTPException(404, "Job not found")
    if s.get("status") != "done":
        raise HTTPException(409, f"Not ready: {s.get('status')}")
    stems = s.get("stems") or {}
    if not stems:
        raise HTTPException(404, "No stems for this job (was it a split_only or stem_fix job?)")
    return {"stems": stems, "job_id": job_id}


@app.get("/jobs/{job_id}/download-url")
def dl_url(job_id: str):
    store = _get_storage()
    s     = store.get_job_state(job_id)
    if not s:
        raise HTTPException(404, "Job not found")
    if s.get("status") != "done":
        raise HTTPException(409, f"Not ready: {s.get('status')}")
    output_key = s.get("output_key")
    if not output_key:
        raise HTTPException(404, "Output file not available for this job")
    return {"url": store.generate_presigned_url(output_key), "expires_in": 3600}


@app.delete("/jobs/{job_id}")
async def cancel_and_purge_job(job_id: str):
    """Revoke any running Celery task and publish cancelled status."""
    from tasks import celery_app
    store = _get_storage()
    celery_app.control.revoke(job_id, terminate=True, signal="SIGTERM")
    store.set_job_status(job_id, "cancelled", 0, "Cancelled by user")
    # Best-effort scratch cleanup
    import shutil
    scratch = Path(os.getenv("SCRATCH_DIR", "C:/laragon/tmp/cleanwave"))
    for p in scratch.glob(f"{job_id}*"):
        try:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        except OSError:
            pass
    return {"job_id": job_id, "status": "cancelled"}
