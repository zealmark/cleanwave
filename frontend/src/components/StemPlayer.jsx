/**
 * StemPlayer — per-stem waveform player with solo/mute, AI score badge,
 * gain slider, and individual download. Used after split_only / stem_fix jobs.
 */
import { useEffect, useRef, useState, useCallback } from 'react'
import WaveSurfer from 'wavesurfer.js'

const STEM_ORDER  = ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other']
const STEM_COLORS = {
  vocals: '#6366f1', drums: '#f59e0b', bass: '#10b981',
  guitar: '#3b82f6', piano: '#ec4899', other: '#8b5cf6',
}
const STEM_EMOJI = {
  vocals: '🎤', drums: '🥁', bass: '🎸', guitar: '🎵', piano: '🎹', other: '✨',
}

function scoreColor(s) {
  if (s == null) return '#9ca3af'
  if (s < 0.35)  return '#10b981'
  if (s < 0.65)  return '#f59e0b'
  return '#ef4444'
}
function scoreLabel(s) {
  if (s == null) return '—'
  if (s < 0.35)  return 'Clean'
  if (s < 0.65)  return 'Likely AI'
  return 'AI'
}

/* ── Single stem row ─────────────────────────────────────────────────────── */
function StemRow({ name, url, score, muted, soloed, onMute, onSolo, gain, onGain }) {
  const waveRef  = useRef(null)
  const wsRef    = useRef(null)
  const [ready,  setReady]  = useState(false)
  const [playing,setPlaying]= useState(false)
  const [time,   setTime]   = useState(0)
  const [dur,    setDur]    = useState(0)

  useEffect(() => {
    if (!url || !waveRef.current) return
    const ws = WaveSurfer.create({
      container:   waveRef.current,
      waveColor:   STEM_COLORS[name] + '66',
      progressColor: STEM_COLORS[name],
      cursorColor:   STEM_COLORS[name],
      height:        48,
      normalize:     true,
      interact:      true,
      backend:       'WebAudio',
      barWidth:      2,
      barGap:        1,
      barRadius:     2,
    })
    ws.load(url)
    ws.on('ready',    () => { setReady(true); setDur(ws.getDuration()) })
    ws.on('audioprocess', t => setTime(t))
    ws.on('play',  () => setPlaying(true))
    ws.on('pause', () => setPlaying(false))
    ws.on('finish',() => setPlaying(false))
    wsRef.current = ws
    return () => ws.destroy()
  }, [url, name])

  // Sync mute / gain into WaveSurfer
  useEffect(() => {
    if (!wsRef.current) return
    const effectiveMute = muted || (soloed === false)
    wsRef.current.setMute(effectiveMute)
  }, [muted, soloed])

  useEffect(() => {
    if (!wsRef.current) return
    wsRef.current.setVolume(gain)
  }, [gain])

  const toggle = () => wsRef.current?.playPause()

  const fmt = s => {
    const m = Math.floor(s / 60), sec = Math.floor(s % 60)
    return `${m}:${sec.toString().padStart(2,'0')}`
  }

  return (
    <div className={`stem-row ${muted ? 'stem-muted' : ''}`}>
      <div className="stem-row-left">
        <span className="stem-emoji">{STEM_EMOJI[name]}</span>
        <span className="stem-name">{name}</span>
        <span
          className="stem-score-badge"
          style={{ background: scoreColor(score?.ai_score) + '22',
                   color: scoreColor(score?.ai_score),
                   border: `1px solid ${scoreColor(score?.ai_score)}44` }}
        >
          {score != null ? `${Math.round((score.ai_score ?? 0) * 100)}%` : '—'}&nbsp;
          {scoreLabel(score?.ai_score)}
        </span>
      </div>

      <div className="stem-wave" ref={waveRef} />

      <div className="stem-row-right">
        <span className="stem-time">{fmt(time)} / {fmt(dur)}</span>

        <button
          className={`stem-btn ${playing ? 'stem-btn-active' : ''}`}
          onClick={toggle}
          disabled={!ready}
          title={playing ? 'Pause' : 'Play'}
        >
          {playing ? '⏸' : '▶'}
        </button>

        <button
          className={`stem-btn ${muted ? 'stem-btn-muted' : ''}`}
          onClick={onMute}
          title={muted ? 'Unmute' : 'Mute'}
        >
          {muted ? '🔇' : '🔊'}
        </button>

        <button
          className={`stem-btn ${soloed ? 'stem-btn-solo' : ''}`}
          onClick={onSolo}
          title={soloed ? 'Unsolo' : 'Solo'}
        >S</button>

        <input
          type="range" min={0} max={1} step={0.01}
          value={gain}
          onChange={e => onGain(parseFloat(e.target.value))}
          className="stem-gain"
          title={`Gain: ${Math.round(gain * 100)}%`}
        />

        {url && (
          <a className="stem-dl" href={url} download={`${name}.wav`} title="Download stem">
            ↓
          </a>
        )}
      </div>
    </div>
  )
}


/* ── Main StemPlayer ─────────────────────────────────────────────────────── */
export default function StemPlayer({ stemUrls, stemScores, jobId }) {
  const [muted,  setMuted]  = useState({})
  const [soloed, setSoloed] = useState(null)   // stem name or null
  const [gains,  setGains]  = useState(
    Object.fromEntries(STEM_ORDER.map(n => [n, 1.0]))
  )
  const [zipping, setZipping] = useState(false)

  const stems = STEM_ORDER.filter(n => stemUrls?.[n])

  const toggleMute = useCallback(name => {
    setMuted(prev => ({ ...prev, [name]: !prev[name] }))
  }, [])

  const toggleSolo = useCallback(name => {
    setSoloed(prev => prev === name ? null : name)
  }, [])

  const setGain = useCallback((name, val) => {
    setGains(prev => ({ ...prev, [name]: val }))
  }, [])

  const downloadAll = async () => {
    setZipping(true)
    try {
      const { default: JSZip } = await import('jszip')
      const zip = new JSZip()
      await Promise.all(stems.map(async name => {
        const resp = await fetch(stemUrls[name])
        const buf  = await resp.arrayBuffer()
        zip.file(`${name}.wav`, buf)
      }))
      const blob = await zip.generateAsync({ type: 'blob' })
      const a    = document.createElement('a')
      a.href     = URL.createObjectURL(blob)
      a.download = `stems_${jobId || 'cleanwave'}.zip`
      a.click()
      URL.revokeObjectURL(a.href)
    } catch(e) {
      console.error('zip failed', e)
    }
    setZipping(false)
  }

  if (!stems.length) return null

  const mixScore = stemScores?.mix_score
  const worstStem = stemScores?.worst_stem

  return (
    <div className="stem-player">
      <div className="stem-player-hdr">
        <span className="stem-player-title">Stems</span>
        {mixScore != null && (
          <span
            className="stem-mix-score"
            style={{ color: scoreColor(mixScore) }}
          >
            Mix AI score: {Math.round(mixScore * 100)}%
            {worstStem && ` · worst: ${worstStem}`}
          </span>
        )}
        <button
          className="stem-dl-all"
          onClick={downloadAll}
          disabled={zipping}
        >
          {zipping ? 'Zipping…' : '↓ Download all stems'}
        </button>
      </div>

      <div className="stem-rows">
        {stems.map(name => (
          <StemRow
            key={name}
            name={name}
            url={stemUrls[name]}
            score={stemScores?.stems?.[name]}
            muted={!!muted[name]}
            soloed={soloed === null ? null : soloed === name}
            onMute={() => toggleMute(name)}
            onSolo={() => toggleSolo(name)}
            gain={gains[name]}
            onGain={val => setGain(name, val)}
          />
        ))}
      </div>
    </div>
  )
}
