import { useState, useRef, useEffect, useCallback } from 'react'
import WaveSurfer from 'wavesurfer.js'
import axios from 'axios'
import { useJob } from './hooks/useJob'
import StemPlayer from './components/StemPlayer'
import './app.css'

const API = import.meta.env.VITE_API_URL || 'http://localhost:4000'

/* ── Constants ─────────────────────────────────────────────────────────── */
const SOURCES  = [{v:'suno',l:'Suno'},{v:'udio',l:'Udio'},{v:'elevenlabs',l:'ElevenLabs'},{v:'generic',l:'Other'}]
const FORMATS  = ['wav','mp3','flac']
const PLATFORMS= ['spotify','apple_music','youtube','tidal','amazon','distrokid','bandcamp','none']
const KERNELS  = [{v:1,l:'Off'},{v:3,l:'Normal'},{v:5,l:'Heavy'}]

/* ── Mini components ───────────────────────────────────────────────────── */
const Tip = ({t})=><span className="tip" title={t}>?</span>

const Tog = ({label, tip, on, set})=>(
  <div className="tog-row">
    <span className="tog-label">{label}{tip&&<Tip t={tip}/>}</span>
    <button role="switch" aria-checked={on} className={`sw ${on?'on':''}`}
            onClick={()=>set(!on)} type="button"><span className="thumb"/></button>
  </div>
)

const Sld = ({label, tip, min, max, step, val, set, fmt})=>(
  <div className="sld-row">
    <div className="sld-head">
      <span>{label}{tip&&<Tip t={tip}/>}</span>
      <span className="sld-val">{fmt?fmt(val):val}</span>
    </div>
    <input type="range" min={min} max={max} step={step} value={val}
           onChange={e=>set(Number(e.target.value))}/>
  </div>
)

const Ring = ({pct,size=80})=>{
  const r=( size-8)/2, c=2*Math.PI*r
  return(
    <svg width={size} height={size} className="ring">
      <circle cx={size/2} cy={size/2} r={r} strokeWidth={6} stroke="var(--border)" fill="none"/>
      <circle cx={size/2} cy={size/2} r={r} strokeWidth={6} stroke="var(--accent)" fill="none"
              strokeDasharray={c} strokeDashoffset={c*(1-pct/100)}
              strokeLinecap="round" transform={`rotate(-90 ${size/2} ${size/2})`}
              style={{transition:'stroke-dashoffset .4s ease'}}/>
      <text x="50%" y="50%" textAnchor="middle" dy=".35em" fontSize="13" fill="var(--text)">{pct}%</text>
    </svg>
  )
}

const Section = ({title, children, collapsible=false, defaultOpen=true})=>{
  const [open,setOpen]=useState(defaultOpen)
  return(
    <div className="section">
      <button className="section-hdr" onClick={()=>collapsible&&setOpen(o=>!o)} type="button">
        <span>{title}</span>
        {collapsible && <span className="chevron">{open?'▲':'▼'}</span>}
      </button>
      {(!collapsible||open) && <div className="section-body">{children}</div>}
    </div>
  )
}

/* ── DetectCard ─────────────────────────────────────────────────────────── */
function ScoreBar({score}){
  const pct=Math.round(score*100)
  const color=score<0.35?'var(--green)':score<0.65?'var(--yellow)':'var(--red)'
  return(
    <div className="score-bar-w">
      <div className="score-bar-bg">
        <div className="score-bar-fill" style={{width:`${pct}%`,background:color}}/>
      </div>
      <span className="score-pct" style={{color}}>{pct}%</span>
    </div>
  )
}

const PROV_COLOR={ai_declared:'var(--red)',watermark_found:'var(--red)',metadata_hint:'var(--yellow)',none:'var(--muted)'}

function ProvenanceBox({p}){
  const c=p.c2pa||{}, w=p.watermark||{}, m=p.metadata||{}
  return(
    <div className="prov-box">
      <div className="prov-head" style={{color:PROV_COLOR[p.verdict]}}>Provenance: {p.summary}</div>
      <ul className="prov-list">
        <li>C2PA: {c.status!=='ok'?c.status:c.present
          ?`${c.ai_declared?'AI declared':'present'} · ${c.claim_generator||'unknown tool'}${c.signer?` · signed by ${c.signer}`:''} · ${c.valid?'signature valid':'signature INVALID'}`
          :'none'}</li>
        <li>AudioSeal watermark: {w.status!=='ok'?w.status:w.detected?`detected (p=${w.probability})`:`not found (p=${w.probability})`}</li>
        <li>Metadata: {m.hits?.length?m.hits.map(h=>`${h.match} in ${h.field}`).join(', '):'no AI strings'}{m.encoder?` · encoder ${m.encoder}`:''}</li>
      </ul>
    </div>
  )
}

function DetectCard({before,after}){
  const [open,setOpen]=useState(false)
  const b=before,a=after
  return(
    <div className="card detect-card">
      <div className="detect-hdr">
        <span className="detect-title">AI Detection Score</span>
        {a&&<span className="detect-badge after-badge">before → after</span>}
      </div>

      {b&&<div className="detect-row">
        <div className="detect-col">
          <span className="detect-sub">{a?'Before':'Result'}</span>
          <span className="detect-label" style={{color:b.ai_score<0.35?'var(--green)':b.ai_score<0.65?'var(--yellow)':'var(--red)'}}>{b.ai_label}</span>
          <ScoreBar score={b.ai_score}/>
          <span className="detect-source">Source: {b.source} ({Math.round(b.source_confidence*100)}%)</span>
        </div>
        {a&&<div className="detect-col">
          <span className="detect-sub">After</span>
          <span className="detect-label" style={{color:a.ai_score<0.35?'var(--green)':a.ai_score<0.65?'var(--yellow)':'var(--red)'}}>{a.ai_label}</span>
          <ScoreBar score={a.ai_score}/>
          <span className="detect-source">Source: {a.source} ({Math.round(a.source_confidence*100)}%)</span>
        </div>}
      </div>}

      {b&&<p className="detect-verdict">{b.verdict}</p>}
      {b?.provenance&&<ProvenanceBox p={b.provenance}/>}

      <button className="detect-detail-btn" onClick={()=>setOpen(o=>!o)} type="button">
        {open?'Hide':'Show'} signal breakdown
      </button>
      {open&&b&&<table className="detect-tbl">
        <tbody>
          {Object.entries(b.signals).map(([k,v])=>(
            <tr key={k}>
              <td className="dtbl-k">{k.replace(/_/g,' ')}</td>
              <td className="dtbl-v">{typeof v==='boolean'?String(v):v===null?'—':typeof v==='number'?v.toFixed(3):v}</td>
              {a&&<td className="dtbl-v after">{typeof a.signals[k]==='boolean'?String(a.signals[k]):a.signals[k]===null?'—':typeof a.signals[k]==='number'?a.signals[k].toFixed(3):a.signals[k]}</td>}
            </tr>
          ))}
        </tbody>
      </table>}
    </div>
  )
}

/* ── Main ──────────────────────────────────────────────────────────────── */
export default function App() {
  const {upload, detect, cancel, jobState, downloadUrl, stemUrls} = useJob()

  /* file */
  const [file,setFile]=useState(null)
  const [drag,setDrag]=useState(false)

  /* detect */
  const [detecting,setDetecting]=useState(false)
  const [detectBefore,setDetectBefore]=useState(null)
  const [detectAfter,setDetectAfter]=useState(null)

  /* stem scores (Sprint 2) */
  const [stemScores,setStemScores]=useState(null)
  const [scoringStems,setScoringStems]=useState(false)

  /* processing mode */
  const [mode,setMode]=useState('full')   // 'full' | 'split_only' | 'stem_fix'

  /* source / format */
  const [source,setSource]=useState('suno')
  const [fmt,setFmt]=useState('wav')
  const [platform,setPlatform]=useState('spotify')

  /* MMM controls */
  const [hfNotch,setHfNotch]=useState(true)
  const [spectralSmooth,setSpectralSmooth]=useState(true)
  const [spectralKernel,setSpectralKernel]=useState(3)
  const [stereoStrength,setStereoStrength]=useState(0.25)
  const [stealthLevel,setStealthLevel]=useState(0)

  /* Undetectr engine */
  const [useUndetectr,setUseUndetectr]=useState(true)
  const [v1,setV1]=useState(true)
  const [v2,setV2]=useState(true)
  const [v3,setV3]=useState(true)
  const [v4,setV4]=useState(true)
  const [v5,setV5]=useState(true)
  /* V1 sub-steps */
  const [v1DeconvPeaks,setV1DeconvPeaks]=useState(true)
  const [v1RvqDither,setV1RvqDither]=useState(true)
  const [v2TempoDrift,setV2TempoDrift]=useState(true)
  const [v6TimbralVariance,setV6TimbralVariance]=useState(true)
  const [v7MicroRoom,setV7MicroRoom]=useState(true)
  const [tempoDriftBpm,setTempoDriftBpm]=useState(1.2)
  const [sectionEqRange,setSectionEqRange]=useState(1.5)
  const [roomMix,setRoomMix]=useState(0.012)

  /* Advanced Undetectr */
  const [scatter,setScatter]=useState(0.015)
  const [flux,setFlux]=useState(0.008)
  const [rolloff,setRolloff]=useState(15800)
  const [jitter,setJitter]=useState(8.0)
  const [noiseFloor,setNoiseFloor]=useState(-75)
  const [deconvThreshold,setDeconvThreshold]=useState(4.5)
  const [fbmCorrelation,setFbmCorrelation]=useState(0.7)

  /* Demucs */
  const [demucs,setDemucs]=useState(false)

  /* waveform */
  const wRef=useRef(null); const wsInst=useRef(null)
  const obj=useRef(null); const [play,setPlay]=useState(false); const [rdy,setRdy]=useState(false)

  const initWave=useCallback((src)=>{
    wsInst.current?.destroy(); wsInst.current=null; setRdy(false); setPlay(false)
    if(!wRef.current) return
    wsInst.current=WaveSurfer.create({
      container:wRef.current, waveColor:'#6c63ff', progressColor:'#3d35b5',
      cursorColor:'rgba(255,255,255,.3)', barWidth:2, barGap:1, height:68, normalize:true,
    })
    wsInst.current.on('ready',()=>setRdy(true))
    wsInst.current.on('play',()=>setPlay(true))
    wsInst.current.on('pause',()=>setPlay(false))
    wsInst.current.on('finish',()=>setPlay(false))
    wsInst.current.load(src)
  },[])

  useEffect(()=>{
    if(!file) return
    if(obj.current) URL.revokeObjectURL(obj.current)
    obj.current=URL.createObjectURL(file)
    initWave(obj.current)
  },[file,initWave])

  useEffect(()=>{
    if(downloadUrl){
      initWave(downloadUrl)
      // Auto-detect the cleaned output for before/after comparison
      fetch(downloadUrl).then(r=>r.blob()).then(blob=>{
        const f=new File([blob],'output.wav',{type:'audio/wav'})
        detect(f).then(r=>setDetectAfter(r)).catch(()=>{})
      }).catch(()=>{})
    }
  },[downloadUrl,initWave,detect])

  // When stems land (split_only / stem_fix), auto-run per-stem scoring
  useEffect(()=>{
    if(stemUrls && jobState?.job_id){
      scoreStems(jobState.job_id)
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[stemUrls])
  useEffect(()=>()=>{wsInst.current?.destroy();if(obj.current)URL.revokeObjectURL(obj.current)},[])

  const onDrop=e=>{e.preventDefault();setDrag(false);const f=e.dataTransfer.files[0];if(f)setFile(f)}

  const runDetect = async () => {
    if(!file) return
    setDetecting(true)
    try {
      const r = await detect(file)
      setDetectBefore(r)
      setDetectAfter(null)
    } catch(e){ console.error('detect',e) }
    finally { setDetecting(false) }
  }

  const go=()=>{
    if(!file) return
    setStemScores(null)
    upload(file,{
      mode,
      source,outputFormat:fmt,platform,
      hfNotch,spectralSmooth,spectralKernel,stereoStrength,stealthLevel,
      useUndetectr,v1Spectral:v1,v2Timing:v2,v3Metadata:v3,v4NoiseFloor:v4,v5Dynamics:v5,
      spectralScatter:scatter,spectralFlux:flux,hfRolloffHz:rolloff,
      timingJitterMs:jitter,noiseFloorDbfs:noiseFloor,
      v1DeconvPeaks,v1RvqDither,
      v2TempoDrift,v6TimbralVariance,v7MicroRoom,
      tempoDriftBpm,sectionEqDbRange:sectionEqRange,roomMix,
      deconvMadThreshold:deconvThreshold,
      timingFbmCorrelation:fbmCorrelation,
      useDemucs:demucs,
    })
  }

  const scoreStems = useCallback(async (jid) => {
    if (!jid) return
    setScoringStems(true)
    try {
      const {data} = await axios.post(`${API}/api/detect/stems?job_id=${jid}`)
      setStemScores(data)
    } catch(e){ console.error('stem score',e) }
    finally { setScoringStems(false) }
  },[])

  const busy       =jobState&&!['done','error','cancelled'].includes(jobState.status)
  const done       =jobState?.status==='done'
  const err        =jobState?.status==='error'
  const cancelled  =jobState?.status==='cancelled'
  const pct  =jobState?.percent??0
  const stCol=['var(--green)','var(--yellow)','var(--red)'][stealthLevel]

  return(
    <div className="app">
      <header>
        <div className="logo">🎵</div>
        <h1>CleanWave</h1>
        <p>AI artifact removal · Suno · Udio · ElevenLabs</p>
      </header>

      {/* ── Drop zone ───────────────────────────────────────────────── */}
      <div className={`drop ${drag?'drag':''} ${file?'has':''}`}
           onDragOver={e=>{e.preventDefault();setDrag(true)}}
           onDragLeave={()=>setDrag(false)} onDrop={onDrop}
           onClick={()=>document.getElementById('fi').click()}>
        {file
          ?<><span className="fi">🎵</span><span className="fn">{file.name}</span><span className="fs">{(file.size/1024/1024).toFixed(1)} MB</span></>
          :<><span className="di">⬆</span><span>Drop audio or <u>browse</u></span><span className="dh">MP3 · WAV · FLAC · up to 200 MB</span></>
        }
        <input id="fi" type="file" accept=".mp3,.wav,.flac,.aiff" hidden
               onChange={e=>e.target.files[0]&&setFile(e.target.files[0])}/>
      </div>

      {/* ── Detect button ───────────────────────────────────────────── */}
      {file&&<button className="detect-btn" onClick={runDetect} disabled={detecting||busy} type="button">
        {detecting?'Analyzing…':'🔍 Analyze Track'}
      </button>}

      {/* ── AI Score card ───────────────────────────────────────────── */}
      {(detectBefore||detectAfter)&&<DetectCard before={detectBefore} after={detectAfter}/>}

      {/* ── Waveform ────────────────────────────────────────────────── */}
      {file&&<div className="card wv-card">
        <div ref={wRef}/>
        {rdy&&<div className="wv-ctrl">
          <button className="pbtn" onClick={()=>wsInst.current?.playPause()}>{play?'⏸':'▶'}</button>
          <span className="wv-lbl">{done?'Cleaned output':'Original input'}</span>
        </div>}
      </div>}

      {/* ── Stem Player ─────────────────────────────────────────────── */}
      {stemUrls&&<StemPlayer
        stemUrls={stemUrls}
        stemScores={stemScores}
        jobId={jobState?.job_id}
      />}
      {scoringStems&&<p style={{textAlign:'center',fontSize:11,color:'var(--muted)',marginTop:6}}>
        Scoring stems…
      </p>}

      {/* ── Settings ────────────────────────────────────────────────── */}
      <div className="card">

        {/* Source + Format */}
        <Section title="Source & Format">
          <div className="row2">
            <label className="sel-lbl">AI Source
              <select value={source} onChange={e=>setSource(e.target.value)}>
                {SOURCES.map(s=><option key={s.v} value={s.v}>{s.l}</option>)}
              </select>
            </label>
            <label className="sel-lbl">Output Format
              <select value={fmt} onChange={e=>setFmt(e.target.value)}>
                {FORMATS.map(f=><option key={f} value={f}>{f.toUpperCase()}</option>)}
              </select>
            </label>
          </div>
          <label className="sel-lbl" style={{marginTop:'.7rem'}}>Platform Loudness Target
            <select value={platform} onChange={e=>setPlatform(e.target.value)}>
              {PLATFORMS.map(p=><option key={p} value={p}>{p==='none'?'None (skip loudness)':p.replace('_',' ').replace(/\b\w/g,c=>c.toUpperCase())}</option>)}
            </select>
          </label>
          <div style={{marginTop:'1rem'}}>
            <span className="sel-lbl" style={{display:'block',marginBottom:6}}>Processing Mode</span>
            <div className="mode-tabs">
              {[
                {v:'full',       title:'Full Fix',   desc:'AI removal on whole mix'},
                {v:'stem_fix',   title:'Stem Fix',   desc:'Per-stem targeted removal'},
                {v:'split_only', title:'Split Only', desc:'Stems only, no fix'},
              ].map(m=>(
                <button key={m.v} className={`mode-tab${mode===m.v?' active':''}`}
                        onClick={()=>setMode(m.v)} type="button">
                  <span className="mode-tab-title">{m.title}</span>
                  <span className="mode-tab-desc">{m.desc}</span>
                </button>
              ))}
            </div>
          </div>
        </Section>

        <div className="div"/>

        {/* Undetectr Engine */}
        <Section title="🛡 Undetectr Engine — 5 Detection Vectors">
          <Tog label="Enable Undetectr Engine" tip="Runs all 5 detection-vector removals. Disable to use MMM-only processing."
               on={useUndetectr} set={setUseUndetectr}/>
          {useUndetectr&&<>
            <div className="vectors">
              <div className="vec-grid">
                <div className={`vec-card ${v1?'on':''}`} onClick={()=>setV1(o=>!o)}>
                  <span className="vec-n">V1</span>
                  <span className="vec-t">Spectral<br/>Fingerprint</span>
                  <Tip t="Disrupts the grid-like frequency patterns ACRCloud reads. Harmonic scatter + spectral flux injection + HF rolloff shaping."/>
                </div>
                <div className={`vec-card ${v2?'on':''}`} onClick={()=>setV2(o=>!o)}>
                  <span className="vec-n">V2</span>
                  <span className="vec-t">Timing<br/>Grid</span>
                  <Tip t="Humanizes onset timing. AI quantizes to a perfect grid (CV<5%). Adds Gaussian-distributed micro-jitter on onset frames only."/>
                </div>
                <div className={`vec-card ${v3?'on':''}`} onClick={()=>setV3(o=>!o)}>
                  <span className="vec-n">V3</span>
                  <span className="vec-t">Metadata<br/>+ C2PA</span>
                  <Tip t="ffmpeg re-mux strips C2PA JUMBF box (survives re-encode otherwise). mutagen wipes ID3/RIFF/FLAC tags. Combined = complete container strip."/>
                </div>
                <div className={`vec-card ${v4?'on':''}`} onClick={()=>setV4(o=>!o)}>
                  <span className="vec-n">V4</span>
                  <span className="vec-t">Noise<br/>Floor</span>
                  <Tip t="AI audio has unnaturally clean silence gaps. Injects perceptually shaped pink noise at -75 dBFS into silence segments only — never into music signal."/>
                </div>
                <div className={`vec-card ${v5?'on':''}`} onClick={()=>setV5(o=>!o)}>
                  <span className="vec-n">V5</span>
                  <span className="vec-t">Dynamics<br/>+ LUFS</span>
                  <Tip t="Re-introduces transient attack variance. Normalises loudness to platform target (Spotify -14 LUFS, Apple -16, etc). Uses pyloudnorm if installed."/>
                </div>
                <div className={`vec-card ${v6TimbralVariance?'on':''}`} onClick={()=>setV6TimbralVariance(o=>!o)}>
                  <span className="vec-n">V6</span>
                  <span className="vec-t">Timbral<br/>Variance</span>
                  <Tip t="Applies subtle per-section EQ variation to break timbral consistency. ACRCloud's Segment Transformer detects AI because every section sounds identical. Inaudible at default settings."/>
                </div>
                <div className={`vec-card ${v7MicroRoom?'on':''}`} onClick={()=>setV7MicroRoom(o=>!o)}>
                  <span className="vec-n">V7</span>
                  <span className="vec-t">Room<br/>Signature</span>
                  <Tip t="Micro-convolves with a synthetic 7ms room IR at 1.2% mix. Neural embedding classifiers are trained on recordings with acoustic space — AI generators output perfectly dry signal. Completely inaudible."/>
                </div>
              </div>
            </div>

            {/* Advanced vector settings */}
            <Section title="Advanced vector settings" collapsible defaultOpen={false}>
              {v1&&<>
                <Tog label="V1b Deconvolution Peak Suppressor" tip="ISMIR 2025: suppresses narrow periodic peaks from neural deconvolution layers. >99% detectable by ACRCloud. Uses MAD outlier detection."
                     on={v1DeconvPeaks} set={setV1DeconvPeaks}/>
                <Tog label="V1c RVQ Phase Dither" tip="ArtifactNet 2026: disrupts the RVQ codebook grid via sub-JND phase perturbation (±0.035 rad). Inaudible."
                     on={v1RvqDither} set={setV1RvqDither}/>
                <Sld label="V1a Harmonic Scatter" tip="Magnitude of per-bin spectral scatter. Higher = more disruption but audible on sustained tones."
                     min={0} max={0.05} step={0.001} val={scatter} set={setScatter} fmt={v=>`${(v*100).toFixed(1)}%`}/>
                <Sld label="V1a Spectral Flux" tip="Amount of frame-to-frame spectral variation injected. AI audio has too-low flux."
                     min={0} max={0.03} step={0.001} val={flux} set={setFlux} fmt={v=>`${(v*100).toFixed(1)}%`}/>
                <Sld label="V1a HF Rolloff" tip="Start of gentle high-frequency rolloff (Hz). Suno cuts at 16 kHz — set to 15.8 kHz to dissolve the cliff."
                     min={11000} max={20000} step={100} val={rolloff} set={setRolloff} fmt={v=>`${(v/1000).toFixed(1)} kHz`}/>
                {v1DeconvPeaks&&<Sld label="V1b MAD Threshold" tip="Sensitivity of deconvolution peak detection. Lower = more bins attenuated. Default 4.5 σ catches >99% of AI peaks."
                     min={2} max={8} step={0.1} val={deconvThreshold} set={setDeconvThreshold} fmt={v=>`${v.toFixed(1)} σ`}/>}
              </>}
              {v2&&<>
                <Sld label="V2 Timing Jitter" tip="Max timing humanization jitter in milliseconds. Applied when onset CV < 12% (machine-like grid)."
                     min={0} max={20} step={0.5} val={jitter} set={setJitter} fmt={v=>`${v} ms`}/>
                <Sld label="V2 fBm Correlation" tip="1/f correlation of timing jitter. 0.0 = random. 0.7 = human-like 1/f correlation. Detectors check onset interval autocorrelation."
                     min={0} max={0.95} step={0.05} val={fbmCorrelation} set={setFbmCorrelation} fmt={v=>`${(v*100).toFixed(0)}%`}/>
                <Tog label="V2b Tempo Drift" tip="Adds ±1.2 BPM sinusoidal drift across sections. AI holds a perfect BPM for the whole track — physically impossible for humans."
                     on={v2TempoDrift} set={setV2TempoDrift}/>
                {v2TempoDrift&&<Sld label="V2b Drift Amount" tip="Peak BPM deviation per section. 1.2 BPM is inaudible but breaks temporal lock detection."
                     min={0.2} max={3.0} step={0.1} val={tempoDriftBpm} set={setTempoDriftBpm} fmt={v=>`±${v.toFixed(1)} BPM`}/>}
              </>}
              <Tog label="V6 Timbral Variance" tip="Applies subtle different EQ (±1.5 dB) per ~6-second section. Segment Transformer detects AI by reading that all sections sound identical."
                   on={v6TimbralVariance} set={setV6TimbralVariance}/>
              {v6TimbralVariance&&<Sld label="V6 EQ Range" tip="How much EQ variation per section. 1.5 dB is inaudible. 3.0 dB is subtle but noticeable."
                   min={0.2} max={3.0} step={0.1} val={sectionEqRange} set={setSectionEqRange} fmt={v=>`±${v.toFixed(1)} dB`}/>}
              <Tog label="V7 Micro Room" tip="Convolves with a 7ms synthetic room IR at 1.2% mix. Neural embedding classifiers expect recordings to have acoustic space — AI generators produce perfectly dry audio."
                   on={v7MicroRoom} set={setV7MicroRoom}/>
              {v7MicroRoom&&<Sld label="V7 Room Mix" tip="How much room convolution to apply. 1.2% is inaudible. 5% is audible in headphones."
                   min={0.002} max={0.05} step={0.001} val={roomMix} set={setRoomMix} fmt={v=>`${(v*100).toFixed(1)}%`}/>}
              {v4&&<Sld label="V4 Noise Floor Level" tip="Target RMS of injected pink noise in silence segments. -75 dBFS is inaudible. -60 dBFS is audible on headphones."
                     min={-90} max={-55} step={1} val={noiseFloor} set={setNoiseFloor} fmt={v=>`${v} dBFS`}/>}
            </Section>
          </>}
        </Section>

        <div className="div"/>

        {/* MMM Fork */}
        <Section title="🔧 MMM Fork — Spectral Cleaning" collapsible defaultOpen={true}>
          <Tog label="HF Watermark Notch" tip="Attenuates 18–22 kHz bands only when 5× above noise floor. Zero noise."
               on={hfNotch} set={setHfNotch}/>
          <Tog label="Spectral Smoothing" tip="Median filter over STFT magnitude. Flattens over-quantised bins." on={spectralSmooth} set={setSpectralSmooth}/>
          {spectralSmooth&&<div className="kern-row">
            <span className="kern-lbl">Kernel</span>
            {KERNELS.map(k=>(
              <button key={k.v} className={`kbtn ${spectralKernel===k.v?'on':''}`}
                      onClick={()=>setSpectralKernel(k.v)}>{k.l}</button>
            ))}
          </div>}
          <Tog label="Stereo Correction" tip="Reduces AI over-wide stereo by blending toward the mid channel." on={stereoStrength>0} set={v=>setStereoStrength(v?0.25:0)}/>
          {stereoStrength>0&&<Sld label="Stereo Reduction" tip="How much to narrow. 25% is subtle, 50% noticeable."
               min={0} max={1} step={0.05} val={stereoStrength} set={setStereoStrength} fmt={v=>`${Math.round(v*100)}%`}/>}
        </Section>

        <div className="div"/>

        {/* Extra options */}
        <Section title="⚙ Extra Options" collapsible defaultOpen={false}>
          <div className="stealth-hdr">
            <span>Stealth Noise Level <Tip t="Extra noise for detector evasion. Level 0 = zero noise (recommended). Level 1 = tiny phase nudge. Level 2 = HF noise >15kHz."/></span>
          </div>
          <div className="stealth-btns">
            {['Quality','Balanced','Max Stealth'].map((l,i)=>(
              <button key={i} className={`sbtn ${stealthLevel===i?'on':''}`}
                      style={stealthLevel===i?{borderColor:stealthColor(i),color:stealthColor(i)}:{}}
                      onClick={()=>setStealthLevel(i)}>{l}</button>
            ))}
          </div>
          {stealthLevel>0&&<p className="swarn" style={{color:stealthColor(stealthLevel)}}>
            {stealthLevel===1?'⚠ Tiny phase nudge — near-inaudible':'⚠ HF noise above 15 kHz — audible at high volume'}
          </p>}
          <div style={{marginTop:'.8rem'}}>
            <Tog label="Stem Separation (Demucs)" tip="Facebook Demucs separates vocals + instrumental before processing each independently. Slower but better on complex mixes."
                 on={demucs} set={setDemucs}/>
          </div>
        </Section>

      </div>

      {/* ── Process ─────────────────────────────────────────────────── */}
      <button className={`proc-btn ${busy?'busy':''}`} onClick={go} disabled={!file||busy}>
        {busy?'Processing…':mode==='split_only'?'✂ Split Stems':mode==='stem_fix'?'⚡ Fix per Stem':'⚡ Remove Artifacts'}
      </button>

      {/* ── Progress ────────────────────────────────────────────────── */}
      {jobState&&(
        <div className={`card prog-card ${err?'err':''}`}>
          <div className="prog-inner">
            <Ring pct={pct}/>
            <div className="prog-txt">
              <span className={`prog-status ${err?'err-c':''} ${cancelled?'cancelled-c':''}`}>
                {err?'❌ Error':done?'✅ Complete':cancelled?'⛔ Cancelled':'⚙ Processing'}
                {busy&&<span className="prog-pct"> {pct}%</span>}
              </span>
              <span className="prog-msg">{jobState.message}</span>
              {jobState.stats&&<span className="prog-meta">
                {jobState.stats.processing_time_s}s
                · {jobState.stats.source_profile}
                {jobState.stats.undetectr?.vectors_applied?.length>0&&
                  ` · V: ${jobState.stats.undetectr.vectors_applied.length}/5`}
              </span>}
            </div>
          </div>
          {!err&&<div className="prog-bar-w"><div className="prog-bar"><div className="prog-fill" style={{width:`${pct}%`}}/></div></div>}
          {busy&&<button className="cancel-btn" onClick={cancel} title="Stop processing">✕ Cancel</button>}
        </div>
      )}

      {/* ── Download ────────────────────────────────────────────────── */}
      {done&&downloadUrl&&(
        <div className="card dl-card">
          <div className="dl-icon">✅</div>
          <p className="dl-title">Cleaned track ready</p>
          {jobState?.stats?.undetectr?.vectors_applied?.length>0&&(
            <div className="badge-row">
              {jobState.stats.undetectr.vectors_applied.map(v=>(
                <span key={v} className="badge">✓ {v.replace(/_/g,' ')}</span>
              ))}
            </div>
          )}
          <a href={downloadUrl} download={`cleanwave_${file?.name||'output'}`} className="dl-btn">
            ⬇ Download {fmt.toUpperCase()}
          </a>
          <p className="ndpr">🔒 Deleted from our servers within 24 hours</p>
          <button className="rst-btn" onClick={()=>{setFile(null);setJobState(null)}}>Process another file</button>
        </div>
      )}

      <footer>
        MMM fork (CC0) · Undetectr-inspired engine · Built on CleanWave
      </footer>
    </div>
  )
}

function stealthColor(lvl){ return ['var(--green)','var(--yellow)','var(--red)'][lvl] }
