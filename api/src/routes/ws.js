/**
 * WebSocket route: /ws/jobs/:id
 *
 * Fixes applied (from code review):
 *   H2  — Each WebSocket connection gets its own dedicated Redis subscriber.
 *          Previously a single shared redisSub had listeners accumulate on
 *          reconnect (memory leak + duplicate messages). Now each connection
 *          owns its client, which is destroyed on close — no leak possible.
 */

import { Redis } from 'ioredis'
import { API_KEY } from '../server.js'

const REDIS_URL = process.env.REDIS_URL || 'redis://127.0.0.1:6379'

export default async function wsRoute(fastify) {
  fastify.get('/ws/jobs/:id', { websocket: true }, async (socket, req) => {
    // SEC1: auth check on WS via ?key= query param
    if (API_KEY) {
      const token = req.query?.key ?? ''
      if (token !== API_KEY) {
        socket.close(4001, 'Unauthorized')
        return
      }
    }

    const jobId   = req.params.id
    const channel = `job-updates:${jobId}`

    // H2 FIX: dedicated Redis client per WebSocket — no shared subscriber
    const sub = new Redis(REDIS_URL)

    const onMessage = (ch, message) => {
      if (ch === channel && socket.readyState === 1 /* OPEN */) {
        socket.send(message)
      }
    }

    await sub.subscribe(channel)
    sub.on('message', onMessage)

    // Send current state immediately so the UI doesn't wait for the next publish
    try {
      const get = new Redis(REDIS_URL)
      const current = await get.get(`job:${jobId}`)
      get.disconnect()
      if (current && socket.readyState === 1) socket.send(current)
    } catch (_) { /* non-fatal */ }

    const cleanup = async () => {
      sub.off('message', onMessage)
      try {
        await sub.unsubscribe(channel)
      } catch (_) { /* ignore — connection may already be closing */ }
      sub.disconnect()
    }

    socket.on('close', cleanup)
    socket.on('error', (err) => {
      fastify.log.error({ jobId, err }, 'WebSocket error')
      cleanup()
    })
  })
}
