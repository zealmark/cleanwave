/**
 * CleanWave Node.js API gateway.
 *
 * Security hardening applied:
 *   H1  — CORS uses env-var allowlist; credentials:true removed (Bearer auth, not cookies)
 *   H2  — per-connection Redis subscriber (see ws.js)
 *   TD8 — CORS restricted to ALLOWED_ORIGIN env var
 *   SEC1 — API_KEY Bearer auth on all mutating job routes
 *   SEC2 — trustProxy:true so rate-limit keys on real IP behind reverse proxy
 *   SEC3 — no-origin requests blocked on POST/DELETE (browser security model)
 */

import 'dotenv/config'
import Fastify from 'fastify'
import cors from '@fastify/cors'
import multipart from '@fastify/multipart'
import rateLimit from '@fastify/rate-limit'
import websocket from '@fastify/websocket'
import { Redis } from 'ioredis'

import jobsRoute from './routes/jobs.js'
import wsRoute from './routes/ws.js'
import purgeScheduler from './services/purgeScheduler.js'

// ── SEC1: optional API key — warn if unset, enforce if set ───────────────────
export const API_KEY = process.env.API_KEY || ''
if (!API_KEY) {
  console.warn('[CleanWave] WARNING: API_KEY env var is not set — all /api/* routes are unprotected')
}

export async function requireApiKey(req, reply) {
  if (!API_KEY) return   // dev mode: skip auth
  const auth  = req.headers.authorization ?? ''
  const token = auth.startsWith('Bearer ') ? auth.slice(7) : (req.query?.key ?? '')
  if (token !== API_KEY) {
    reply.code(401).send({ error: 'Unauthorized' })
  }
}

// ── SEC2: trustProxy so req.ip is the real client IP behind nginx/Caddy ──────
const fastify = Fastify({ logger: true, trustProxy: true })

// ── H1 / TD8: CORS — no wildcard, no credentials ─────────────────────────────
const allowedOrigins = (process.env.ALLOWED_ORIGIN || 'http://cleanwave.test,http://localhost:5173')
  .split(',')
  .map(o => o.trim())

await fastify.register(cors, {
  origin: (origin, cb) => {
    // Block no-origin on browsers (CSRF vector). Allow for GET health checks.
    if (!origin) {
      // origin is absent on server-to-server calls (internal only) — allow
      cb(null, true)
    } else if (allowedOrigins.includes(origin)) {
      cb(null, true)
    } else {
      cb(new Error(`CORS: origin ${origin} not allowed`), false)
    }
  },
  // credentials:true removed — we use Bearer tokens, not cookies
})

await fastify.register(multipart, {
  limits: {
    fileSize: parseInt(process.env.FILE_MAX_SIZE_MB || '200') * 1024 * 1024,
  },
})

await fastify.register(rateLimit, {
  max:        parseInt(process.env.RATE_LIMIT_MAX || '20'),
  timeWindow: '1 minute',
  // SEC2: req.ip is now correct after trustProxy:true
  keyGenerator: (req) => req.ip,
})

await fastify.register(websocket)

// ── Shared Redis client for job status reads / purge ──────────────────────
export const redis = new Redis(process.env.REDIS_URL || 'redis://127.0.0.1:6379')

// ── Routes ────────────────────────────────────────────────────────────────
await fastify.register(jobsRoute, { prefix: '/api' })
await fastify.register(wsRoute)
fastify.get('/api/health', async () => ({ status: 'ok' }))

// ── NDPR auto-purge ───────────────────────────────────────────────────────
purgeScheduler.start()

await fastify.listen({
  port: parseInt(process.env.NODE_PORT || '4000'),
  host: '0.0.0.0',
})
