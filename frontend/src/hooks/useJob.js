import { useState, useRef, useCallback, useEffect } from 'react'
import axios from 'axios'

const API     = import.meta.env.VITE_API_URL || 'http://localhost:4000'
const WS_URL  = import.meta.env.VITE_WS_URL  || 'ws://localhost:4000'
const API_KEY = import.meta.env.VITE_API_KEY  || ''

/** Authorization header added to every axios call when API_KEY is set. */
const _authHeaders = () => API_KEY ? { Authorization: `Bearer ${API_KEY}` } : {}

export function useJob() {
  const [jobState,    setJobState]    = useState(null)
  const [downloadUrl, setDownloadUrl] = useState(null)
  const [stemUrls,    setStemUrls]    = useState(null)   // {vocals:url, drums:url, …}
  const wsRef = useRef(null)

  const _fetchUrl = useCallback(async (jobId) => {
    try {
      const {data} = await axios.get(`${API}/api/jobs/${jobId}/url`, { headers: _authHeaders() })
      setDownloadUrl(data.url)
    } catch(e) { console.error('Failed to fetch download URL', e) }
  },[])

  const _fetchStems = useCallback(async (jobId) => {
    try {
      const {data} = await axios.get(`${API}/api/jobs/${jobId}/stems`, { headers: _authHeaders() })
      setStemUrls(data.stems || null)
    } catch(e) {
      if (e?.response?.status !== 404) console.error('Failed to fetch stems', e)
    }
  },[])

  const _onDone = useCallback(async (jobId, state) => {
    const mode = state?.stats?.mode || state?.mode || 'full'
    if (mode === 'split_only') {
      await _fetchStems(jobId)
    } else {
      await _fetchUrl(jobId)
      if (state?.stems || state?.stats?.stems) {
        setStemUrls(state?.stems || state?.stats?.stems)
      }
    }
  }, [_fetchUrl, _fetchStems])

  const _poll = useCallback((jobId) => {
    const iv=setInterval(async()=>{
      try{
        const{data}=await axios.get(`${API}/api/jobs/${jobId}`, { headers: _authHeaders() })
        setJobState(data)
        if(['done','error'].includes(data.status)){
          clearInterval(iv)
          if(data.status==='done') _onDone(jobId, data)
        }
      }catch(e){console.error('poll',e)}
    },2000)
  },[_onDone])

  const _ws = useCallback((jobId)=>{
    wsRef.current?.close()
    const wsKey = API_KEY ? `?key=${encodeURIComponent(API_KEY)}` : ''
    const w=new WebSocket(`${WS_URL.replace(/^http/,'ws')}/ws/jobs/${jobId}${wsKey}`)
    let gotMessage = false
    // Fallback: if WS connects but sends nothing for 10s, start polling too
    const silenceTimer = setTimeout(()=>{ if(!gotMessage) _poll(jobId) }, 10000)
    w.onmessage=(e)=>{
      gotMessage = true
      clearTimeout(silenceTimer)
      const d=JSON.parse(e.data); setJobState(d)
      if(d.status==='done'){w.close();_onDone(jobId, d)}
      if(d.status==='error'){w.close()}
    }
    w.onerror=()=>{ clearTimeout(silenceTimer); _poll(jobId) }
    w.onclose=(ev)=>{
      clearTimeout(silenceTimer)
      // Fall back to polling if the socket closed before we got any message
      // (covers auth rejection code 4001, network drops, etc.)
      if(!gotMessage) _poll(jobId)
    }
    w._jobId = jobId
    wsRef.current=w
  },[_onDone,_poll])

  const upload = useCallback(async(file, opts={})=>{
    setJobState({status:'uploading',percent:0,message:'Uploading…'})
    setDownloadUrl(null)
    setStemUrls(null)
    const form=new FormData()
    form.append('file', file)
    // Mode
    form.append('mode',              opts.mode            ?? 'full')
    // Source
    form.append('source',           opts.source          ?? 'suno')
    form.append('output_format',    opts.outputFormat    ?? 'wav')
    // MMM
    form.append('hf_notch',         opts.hfNotch         ?? true)
    form.append('spectral_smooth',  opts.spectralSmooth  ?? true)
    form.append('spectral_kernel',  opts.spectralKernel  ?? 3)
    form.append('stereo_strength',  opts.stereoStrength  ?? 0.25)
    form.append('stealth_level',    opts.stealthLevel    ?? 0)
    // Undetectr
    form.append('use_undetectr',    opts.useUndetectr    ?? true)
    form.append('v1_spectral',      opts.v1Spectral      ?? true)
    form.append('v2_timing',        opts.v2Timing        ?? true)
    form.append('v3_metadata',      opts.v3Metadata      ?? true)
    form.append('v4_noise_floor',   opts.v4NoiseFloor    ?? true)
    form.append('v5_dynamics',      opts.v5Dynamics      ?? true)
    form.append('spectral_scatter', opts.spectralScatter ?? 0.015)
    form.append('spectral_flux',    opts.spectralFlux    ?? 0.008)
    form.append('hf_rolloff_hz',           opts.hfRolloffHz          ?? 15800)
    form.append('timing_jitter_ms',        opts.timingJitterMs        ?? 8.0)
    form.append('noise_floor_dbfs',        opts.noiseFloorDbfs        ?? -75.0)
    form.append('platform',                opts.platform              ?? 'spotify')
    form.append('v1_deconv_peaks',         opts.v1DeconvPeaks         ?? true)
    form.append('v1_rvq_dither',           opts.v1RvqDither           ?? true)
    form.append('deconv_mad_threshold',    opts.deconvMadThreshold    ?? 4.5)
    form.append('timing_fbm_correlation',  opts.timingFbmCorrelation  ?? 0.7)
    form.append('v2_tempo_drift',          opts.v2TempoDrift          ?? true)
    form.append('v6_timbral_variance',     opts.v6TimbralVariance     ?? true)
    form.append('v7_micro_room',           opts.v7MicroRoom           ?? true)
    form.append('v8_harmonic_residual',    opts.v8HarmonicResidual    ?? true)
    form.append('tempo_drift_bpm',         opts.tempoDriftBpm         ?? 1.2)
    form.append('section_eq_db_range',     opts.sectionEqDbRange      ?? 1.5)
    form.append('room_mix',                opts.roomMix               ?? 0.012)
    // Demucs
    form.append('use_demucs',             opts.useDemucs             ?? false)

    const{data}=await axios.post(`${API}/api/jobs`,form,{ headers: _authHeaders(),
      onUploadProgress:(e)=>setJobState({
        status:'uploading',
        percent:Math.round((e.loaded/e.total)*12),
        message:'Uploading…'
      })
    })
    _ws(data.job_id)
  },[_ws])

  const cancel = useCallback(async () => {
    const jobId = wsRef.current?._jobId
    wsRef.current?.close()
    wsRef.current = null
    setJobState(s => s ? { ...s, status: 'cancelled', message: 'Cancelled' } : s)
    if (jobId) {
      try { await axios.delete(`${API}/api/jobs/${jobId}`, { headers: _authHeaders() }) }
      catch (e) { console.error('Cancel request failed', e) }
    }
  }, [])

  const detect = useCallback(async (file) => {
    const form = new FormData()
    form.append('file', file)
    const { data } = await axios.post(`${API}/api/detect`, form, { headers: _authHeaders() })
    return data
  }, [])

  useEffect(()=>()=>wsRef.current?.close(),[])
  return {upload, detect, cancel, jobState, downloadUrl, stemUrls}
}
