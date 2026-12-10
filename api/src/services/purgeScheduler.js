/**
 * NDPR-compliant auto-purge scheduler.
 *
 * Fixes applied (from code review):
 *   H3 / TD7 — replaced redis.keys() (O(N) blocking) with cursor-based SCAN
 */

import fetch from 'node-fetch'
import { redis } from '../server.js'

const WORKER_BASE   = process.env.WORKER_URL || 'http://127.0.0.1:8000'
const INTERVAL_MS   = 60 * 60 * 1000  // every hour

async function runPurge() {
  try {
    // TD7 FIX: SCAN instead of KEYS — non-blocking, safe at any dataset size
    let cursor = '0'
    do {
      const [next, keys] = await redis.scan(cursor, 'MATCH', 'job:*', 'COUNT', 100)
      cursor = next

      for (const key of keys) {
        const raw = await redis.get(key)
        if (!raw) continue

        const job = JSON.parse(raw)
        if (!['done', 'error'].includes(job.status)) continue

        // Best-effort delete — don't let one failure block the rest
        await fetch(`${WORKER_BASE}/jobs/${job.job_id}`, { method: 'DELETE' })
          .catch((err) => console.warn(`[NDPR purge] delete failed for ${job.job_id}:`, err.message))
      }
    } while (cursor !== '0')

  } catch (err) {
    console.error('[NDPR purge] scan error:', err.message)
  }
}

export default {
  start() {
    setInterval(runPurge, INTERVAL_MS)
    console.log(`[NDPR purge] started — interval ${INTERVAL_MS / 3600000}h`)
  },
}
