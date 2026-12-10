# CleanWave 🎵

AI artifact removal web app for Suno, Udio, and ElevenLabs audio.
Removes spectral fingerprints, timing grid artifacts, C2PA metadata, noise
floor signatures, and dynamic range markers so tracks pass DistroKid, Spotify,
and other distributor checks.

---

## Architecture

```
cleanwave/
├── worker/                   Python processing engine
│   ├── pipeline.py           Master pipeline (MMM-fork stages + Undetectr)
│   ├── undetectr_engine.py   5-vector detection-removal engine
│   ├── storage_local.py      Local disk backend (Laragon / dev)
│   ├── storage.py            MinIO / S3 backend (production)
│   ├── tasks.py              Celery task definitions
│   ├── profiles/             Per-source EQ profiles (Suno / Udio / ElevenLabs)
│   ├── api/                  FastAPI app (internal job intake)
│   └── tests/                pytest suite (17 tests)
│
├── api/                      Node.js / Fastify gateway (public-facing)
│   └── src/
│       ├── routes/jobs.js    REST endpoints
│       ├── routes/ws.js      WebSocket progress relay
│       └── services/         NDPR purge scheduler
│
├── frontend/                 React 18 + Vite + Wavesurfer.js
│   └── src/
│       ├── App.jsx           Full UI with all controls
│       └── hooks/useJob.js   WS-first, polling fallback
│
└── infra/                    nginx + docker-compose
```

## Processing pipeline

```
Upload → Demucs (opt) → Load audio
  → MMM-fork: metadata strip · HF notch · spectral smooth · EQ · stereo
  → Undetectr V1: spectral fingerprint disruption
  → Undetectr V2: timing grid humanization
  → Undetectr V4: noise floor naturalisation
  → Undetectr V5: dynamics reshape + LUFS normalisation
  → Stealth noise (opt, user-controlled)
  → TPDF dither → write audio
  → Undetectr V3: C2PA + metadata strip (runs LAST, on final file)
→ Download
```

## Detection vectors addressed

| Vector | What detectors scan for | Our fix |
|--------|--------------------------|---------|
| Spectral fingerprint | Grid-like STFT patterns, uniform harmonics | Harmonic scatter + flux injection + HF rolloff |
| Timing grid | CV < 5% onset intervals | Gaussian-jitter humanization on onset frames |
| Metadata / C2PA | ID3 tags, RIFF INFO, JUMBF C2PA box | ffmpeg re-mux (strips JUMBF) + mutagen wipe |
| Noise floor | Unnaturally clean silence gaps | Pink noise at −75 dBFS in silence segments only |
| Dynamic range | AI loudness envelope signature | Transient variance + EBU R128 LUFS normalisation |

## Stack

| Layer | Tech |
|-------|------|
| Processing | Python 3.11 · librosa · scipy · pedalboard · mutagen |
| Job queue | Celery + Redis |
| Object store | MinIO (prod) · local disk (dev) |
| API gateway | Node 20 · Fastify |
| Frontend | React 18 · Vite · Wavesurfer.js |
| Reverse proxy | nginx |

## Quick start (Laragon / Windows)

```bash
# Prerequisites: Python 3.11+, Node 20+, Laragon (with Redis), ffmpeg on PATH

# 1. Extract archive, create scratch dirs
mkdir C:\laragon\www\cleanwave-files
mkdir C:\laragon\tmp\cleanwave

# 2. Python env
cd worker
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# 3. Node
cd ..\api && npm install
cd ..\frontend && npm install

# 4. Laragon nginx
copy infra\nginx\cleanwave.conf C:\laragon\etc\nginx\sites-enabled\cleanwave.conf
# Add "127.0.0.1  cleanwave.test" to C:\Windows\System32\drivers\etc\hosts
# Reload Laragon nginx

# 5. Start everything
dev-start.bat
# → http://cleanwave.test
```

## Running tests

```bash
cd worker
venv\Scripts\activate
set PYTHONPATH=.
pytest tests/ -v
```

## Data handling (NDPR)

Uploaded and processed files are auto-deleted within 24 hours via Redis TTL
and an hourly cleanup scheduler. No audio data is retained after download.
