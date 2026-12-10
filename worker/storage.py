"""
MinIO / S3 storage backend for production deployment.
Set STORAGE_BACKEND=s3 in .env to use instead of storage_local.

Fixes applied:
  TD13 — S3 client is a module-level singleton (created once, not per request)
  TD12 — Redis client is lazy with ping check and friendly error message
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

import boto3
from botocore.client import Config

logger = logging.getLogger(__name__)

BUCKET  = os.getenv("MINIO_BUCKET", "audio-jobs")
JOB_TTL = 60 * 60 * int(os.getenv("FILE_TTL_HOURS", "24"))

# ── TD13: S3 singleton ────────────────────────────────────────────────────────
_s3_client = None

def _s3():
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client(
            "s3",
            endpoint_url=(
                f"http://{os.getenv('MINIO_ENDPOINT', 'minio')}"
                f":{os.getenv('MINIO_PORT', 9000)}"
            ),
            aws_access_key_id=os.getenv("MINIO_ACCESS_KEY", "cleanwave"),
            aws_secret_access_key=os.getenv("MINIO_SECRET_KEY", "cleanwave_secret"),
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )
    return _s3_client


# ── TD12: lazy Redis singleton ────────────────────────────────────────────────
_redis_client = None

def _redis():
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    import redis as _r_lib
    url = os.getenv("REDIS_URL", "redis://redis:6379/0")
    try:
        client = _r_lib.from_url(url, socket_connect_timeout=3)
        client.ping()
        _redis_client = client
        logger.info("Redis connected: %s", url)
        return _redis_client
    except Exception as exc:
        raise RuntimeError(
            f"Cannot connect to Redis at {url}. "
            f"Original error: {exc}"
        ) from exc


def download_input(input_key: str, job_id: str) -> Path:
    local = Path(f"/tmp/cleanwave/{job_id}_input{Path(input_key).suffix}")
    local.parent.mkdir(parents=True, exist_ok=True)
    _s3().download_file(BUCKET, input_key, str(local))
    return local


def upload_output(local_path: Path, job_id: str) -> str:
    key = f"output/{job_id}{local_path.suffix}"
    _s3().upload_file(str(local_path), BUCKET, key)
    return key


def generate_presigned_url(output_key: str, expires: int = 3600) -> str:
    return _s3().generate_presigned_url(
        "get_object",
        Params={"Bucket": BUCKET, "Key": output_key},
        ExpiresIn=expires,
    )


def delete_job_files(job_id: str) -> None:
    paginator = _s3().get_paginator("list_objects_v2")
    for prefix in (f"input/{job_id}", f"output/{job_id}"):
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                _s3().delete_object(Bucket=BUCKET, Key=obj["Key"])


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
