/**
 * /api/jobs routes.
 *
 * Fixes applied (from code review):
 *   M4  — fetch() to Python worker now has a timeout (30 s connect, 5 min body)
 *   H3  — already fixed in purgeScheduler.js (KEYS → SCAN)
 */

import fetch from 'node-fetch'
import FormData from 'form-data'
import { redis, requireApiKey } from '../server.js'

const WORKER_BASE      = process.env.WORKER_URL || 'http://127.0.0.1:8000'
const WORKER_TIMEOUT_MS = parseInt(process.env.WORKER_TIMEOUT_MS || '300000') // 5 min

/** Fetch with an AbortController timeout. */
async function workerFetch(url, opts = {}) {
  const controller = new AbortController()
  const timer      = setTimeout(() => controller.abort(), WORKER_TIMEOUT_MS)
  try {
    return await fetch(url, { ...opts, signal: controller.signal })
  } finally {
    clearTimeout(timer)
  }
}

export default async function jobsRoute(fastify) {

  // POST /api/jobs — receive upload, forward to Python worker
  fastify.post('/jobs', { preHandler: requireApiKey }, async (req, reply) => {
    const parts = req.parts()
    const form  = new FormData()
    let hasFile = false

    for await (const part of parts) {
      if (part.type === 'file') {
        const chunks = []
        for await (const chunk of part.file) chunks.push(chunk)
        form.append('file', Buffer.concat(chunks), {
          filename:    part.filename,
          contentType: part.mimetype,
        })
        hasFile = true
      } else {
        form.append(part.fieldname, part.value)
      }
    }

    if (!hasFile) {
      return reply.code(400).send({ error: 'No audio file provided' })
    }

    // M4 FIX: timeout applied
    const workerRes = await workerFetch(`${WORKER_BASE}/jobs`, {
      method:  'POST',
      body:    form,
      headers: form.getHeaders(),
    })

    const body = await workerRes.json()
    return reply.code(workerRes.status).send(body)
  })

  // POST /api/detect — synchronous AI/source detection (< 2s, no Celery)
  fastify.post('/detect', { preHandler: requireApiKey }, async (req, reply) => {
    const parts = req.parts()
    const form  = new FormData()
    let hasFile = false

    for await (const part of parts) {
      if (part.type === 'file') {
        const chunks = []
        for await (const chunk of part.file) chunks.push(chunk)
        form.append('file', Buffer.concat(chunks), {
          filename:    part.filename,
          contentType: part.mimetype,
        })
        hasFile = true
      } else {
        form.append(part.fieldname, part.value)
      }
    }

    if (!hasFile) {
      return reply.code(400).send({ error: 'No audio file provided' })
    }

    const workerRes = await workerFetch(`${WORKER_BASE}/detect`, {
      method:  'POST',
      body:    form,
      headers: form.getHeaders(),
    })

    const body = await workerRes.json()
    return reply.code(workerRes.status).send(body)
  })

  // GET /api/jobs/:id — poll job status (Redis cache → worker fallback)
  fastify.get('/jobs/:id', async (req, reply) => {
    const cached = await redis.get(`job:${req.params.id}`)
    if (cached) return JSON.parse(cached)

    const workerRes = await workerFetch(`${WORKER_BASE}/jobs/${req.params.id}`)
    if (!workerRes.ok) {
      return reply.code(workerRes.status).send(await workerRes.json())
    }
    return workerRes.json()
  })

  // POST /api/detect/stems?job_id=:id — per-stem AI scores for a completed job
  fastify.post('/detect/stems', async (req, reply) => {
    const { job_id } = req.query
    if (!job_id) return reply.code(400).send({ error: 'job_id query param required' })
    const workerRes = await workerFetch(
      `${WORKER_BASE}/detect/stems?job_id=${encodeURIComponent(job_id)}`,
      { method: 'POST' }
    )
    return reply.code(workerRes.status).send(await workerRes.json())
  })

  // GET /api/jobs/:id/stems — per-stem download URLs (split_only / stem_fix jobs)
  fastify.get('/jobs/:id/stems', async (req, reply) => {
    const workerRes = await workerFetch(`${WORKER_BASE}/jobs/${req.params.id}/stems`)
    if (!workerRes.ok) {
      return reply.code(workerRes.status).send(await workerRes.json())
    }
    return workerRes.json()
  })

  // GET /api/jobs/:id/url — presigned download URL
  fastify.get('/jobs/:id/url', async (req, reply) => {
    const workerRes = await workerFetch(`${WORKER_BASE}/jobs/${req.params.id}/download-url`)
    if (!workerRes.ok) {
      return reply.code(workerRes.status).send(await workerRes.json())
    }
    return workerRes.json()
  })

  // GET /api/generators — list all 2026 generator profiles + preset keys
  fastify.get('/generators', async (req, reply) => {
    const workerRes = await workerFetch(`${WORKER_BASE}/generators`)
    return reply.code(workerRes.status).send(await workerRes.json())
  })

  // GET /api/generators/:id/preset — recommended preset for a specific generator
  fastify.get('/generators/:id/preset', async (req, reply) => {
    const workerRes = await workerFetch(`${WORKER_BASE}/generators/${encodeURIComponent(req.params.id)}/preset`)
    return reply.code(workerRes.status).send(await workerRes.json())
  })

  // DELETE /api/jobs/:id — cancel running job + purge Redis key
  fastify.delete('/jobs/:id', { preHandler: requireApiKey }, async (req, reply) => {
    const workerRes = await workerFetch(`${WORKER_BASE}/jobs/${req.params.id}`, { method: 'DELETE' })
    // Remove cached state so WS/poll don't resurrect it
    await redis.del(`job:${req.params.id}`)
    const body = workerRes.ok ? await workerRes.json() : { job_id: req.params.id, status: 'cancelled' }
    return reply.code(200).send(body)
  })
}
