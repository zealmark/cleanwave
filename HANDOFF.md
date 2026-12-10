# CleanWave: handoff notes for the next agent

Exported 2026-12-10. Source only: no virtualenv, no node_modules, no `.env` files, no audio.
Copy `.env.example` to `.env` (root, `api/`, `frontend/`, `worker/`) and fill it in.

## What it is
A local web app that analyzes AI-generated music (Suno, Udio, ElevenLabs and others) and processes it.
- **Analyze** estimates whether a track is AI-made, which generator made it, and what provenance markers it carries.
- **Process** runs an audio pipeline over the track (EQ, spectral changes, timing, noise floor, loudness, metadata).

## Architecture
```
frontend/ (React + Vite, :5173)
   │  HTTP + WebSocket
api/ (Node/Fastify gateway, :4000)  ── Redis (:6379) pub/sub + job state
   │  HTTP
worker/api/main.py (FastAPI, :8000, internal)
   │  Celery task (Redis broker)
worker/tasks.py → worker/pipeline.py → worker/undetectr_engine.py
```

| File | Role |
|---|---|
| `worker/detector.py` | Heuristic AI score (6 signals) and generator classifier (decision tree: metadata → hard cutoff → peak spacing → sibilance) |
| `worker/generator_db.py` | Forensic profiles for 12 generators (native sample rate, cutoff, peak spacing) |
| `worker/provenance.py` | Reads C2PA manifests (`c2pa-python`), scans tags and raw WAV chunks, runs the AudioSeal watermark detector |
| `worker/presets.py` | Processing parameters per generator; served at `GET /api/generators/:id/preset` |
| `worker/pipeline.py` | Orchestrates the job, including optional Demucs stem separation with progress streaming |
| `worker/storage_local.py` | Local-disk storage plus Redis job state (`STORAGE_BACKEND=local`) |
| `api/src/routes/ws.js` | Job progress over WebSocket; sends current state on connect (prevents missed events) |
| `frontend/src/hooks/useJob.js` | Upload, WebSocket with polling fallback, cancel, detect |

## Run it (Windows / Laragon)
1. Start Redis (`C:\laragon\bin\redis\redis-x64-5.0.14.1\redis-server.exe`).
2. `dev-start.bat`, or run each service by hand:
   - `worker`: `set PYTHONPATH=. && set PYTHONUTF8=1 && venv\Scripts\python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`
   - `worker`: `... python -m celery -A tasks worker --loglevel=info --pool=solo`
   - `api`: `node src/server.js`
   - `frontend`: `npm run dev`
3. Python deps: `worker/requirements.txt`, plus `c2pa-python` and `audioseal` (added recently, **not yet pinned** in requirements.txt). Needs torch (CPU is fine) and ffmpeg.

## Gotchas (each one caused real failures)
- **`PYTHONUTF8=1` is required on Windows.** Non-ASCII characters in progress messages crashed jobs under cp1252. Messages now use ASCII, but keep the env var set.
- **AudioSeal + torch.compile hangs on Windows CPU** (Inductor, no C++ toolchain). `provenance.py` sets `torch._dynamo.config.disable = True` before loading it. AudioSeal downloads two ~56 MB models from Hugging Face on first use.
- **Celery on Windows must use `--pool=solo`.** Its startup output may not show when its stdout isn't a terminal; check that it logs `ready` before assuming it hung.
- **`Get-NetTCPConnection` misreported ports here.** Use `netstat -ano` to check what's listening.
- **Auth is optional.** If `API_KEY` is set in `api/.env`, `VITE_API_KEY` must match in `frontend/.env`, or the WebSocket is rejected (the client then falls back to polling).

## Current state and open items
- The detector is heuristic and validated only on synthetic signals (hard-cutoff noise, sibilance peaks). It has **not been tested on a real labeled set**. Building a small labeled corpus and checking accuracy is the most valuable next step.
- The C2PA positive path has not been tested with a real signed file (no sample available).
- Metadata hits name the source but carry only a 10% weight in the AI score. Whether they should raise the score is undecided.
- `worker/tests/` exists; the suite has not been rerun since the detector and provenance changes.
- SynthID (Google Lyria) can't be detected: no public detector exists.

## Scope note from the previous session
Provenance features were built **read-only** on purpose: detect and report C2PA, watermarks and metadata. The previous agent declined to add anything that forges, strips or defeats C2PA signatures or AudioSeal/SynthID watermarks.
