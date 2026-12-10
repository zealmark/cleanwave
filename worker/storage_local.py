"""
Local-disk storage backend for Laragon / Windows dev.
Set STORAGE_BACKEND=local in .env to use this instead of MinIO.

Fixes applied (from code review):
  TD12 — Redis connection wrapped in lazy singleton with startup ping + friendly error
  M7   — No crash on Redis-down at import time
"""

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

STORE   = Path(os.getenv("LOCAL_STORE",  "C:/laragon/www/cleanwave-files"))
SCRATCH = Path(os.getenv("SCRATCH_DIR",  "C:/laragon/tmp/cleanwave"))
STORE.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

JOB_TTL = 60 * 60 * int(os.getenv("FILE_TTL_HOURS", "24"))

# ── TD12: lazy Redis singleton — does not crash at import if Redis is down ────
_redis_client = None


def _redis():
    """Return a Redis client, connecting lazily with a friendly error on failure."""
    global _redis_client
    if _redis_client is not None:
        return _redis_client

    import redis as _r_lib
    url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    try:
        client = _r_lib.from_url(url, socket_connect_timeout=3)
        client.ping()   # verify connection immediately
        _redis_client = client
        logger.info("Redis connected: %s", url)
        return _redis_client
    except Exception as exc:
        raise RuntimeError(
            f"Cannot connect to Redis at {url}. "
            "Make sure Redis is running (Laragon menu → Start Redis) "
            f"before starting CleanWave workers.\n\nOriginal error: {exc}"
        ) from exc


def download_input(input_key: str, job_id: str) -> Path:
    """In local mode, input_key IS the full disk path saved at upload time."""
    resolved = Path(input_key).resolve()
    allowed_roots = (STORE.resolve(), SCRATCH.resolve())
    if not any(str(resolved).startswith(str(root)) for root in allowed_roots):
        raise ValueError(f"input_key is outside allowed storage directories")
    return resolved


def upload_output(local_path: Path, job_id: str) -> str:
    dest = STORE / f"{job_id}_output{local_path.suffix}"
    shutil.copy2(local_path, dest)
    return str(dest)


def generate_presigned_url(output_key: str, expires: int = 3600) -> str:
    """Serve via Laragon nginx /files/ alias."""
    filename = Path(output_key).name
    base = os.getenv("FILES_BASE_URL", "http://cleanwave.test/files")
    return f"{base}/{filename}"


def delete_job_files(job_id: str) -> None:
    for f in STORE.glob(f"{job_id}*"):
        f.unlink(missing_ok=True)
    for f in SCRATCH.glob(f"{job_id}*"):
        f.unlink(missing_ok=True)


def set_job_status(
    job_id: str,
    status: str,
    percent: int,
    message: str,
    extra: Optional[dict] = None,
) -> None:
    payload = {
        "job_id":  job_id,
        "status":  status,
        "percent": percent,
        "message": message,
        **(extra or {}),
    }
    serialised = json.dumps(payload)
    r = _redis()
    r.setex(f"job:{job_id}", JOB_TTL, serialised)
    r.publish(f"job-updates:{job_id}", serialised)


def update_progress(job_id: str, percent: int, message: str) -> None:
    r = _redis()
    raw = r.get(f"job:{job_id}")
    if raw:
        state = json.loads(raw)
        state["percent"] = percent
        state["message"] = message
        serialised = json.dumps(state)
        r.setex(f"job:{job_id}", JOB_TTL, serialised)
        r.publish(f"job-updates:{job_id}", serialised)


def get_job_state(job_id: str) -> Optional[dict]:
    raw = _redis().get(f"job:{job_id}")
    return json.loads(raw) if raw else None
