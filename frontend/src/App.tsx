import { useEffect, useMemo, useRef, useState } from 'react'
import { Activity, Camera, Check, Eye, LogOut, Pause, Play, Plus, ShieldCheck, Square, Users } from 'lucide-react'

const API = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000'
type CameraItem = { id:number; name:string; url:string; status:string; hours_recorded:number }
type Detection = { visit_id?:string; track_id?:number|null; box:number[]; confidence:number; class:string }
type Frame = { id:string; timestamp:string; vehicle_count:number; filtered_count:number; raw?:string; labelme?:string; masked?:string; averaged?:string; results?:string; occupancy?:{parking_pixels:number;occupied_pixels:number;empty_pixels:number;rate:number|null}; detections?:Detection[] }
type Summary = { frame_count:number; detections:number; avg_confidence:number; tracked_vehicles:number }
type PipelineSettings = { max_concurrent_cameras:number }
type CameraPipelineSettings = { detection_threshold:number; labelme_mask_enabled:boolean; segformer_enabled:boolean; segformer_input:'raw'|'labelme'; temporal_average_enabled:boolean; temporal_average_frames:number; temporal_presence_ratio:number; detection_input:'raw'|'labelme'|'segformer'|'averaged'; visualization_input:'raw'|'labelme'|'segformer'|'averaged' }
type Visit = { visit_id:string; class:string; frames_present:number; frames_captured:number; coverage_ratio:number; observed_stay_seconds:number }

async function request(path:string, method='GET', body?:unknown) {
  const token = localStorage.getItem('mobility_token')
  const response = await fetch(`${API}${path}`, { method, headers: { 'Content-Type':'application/json', ...(token ? { Authorization:`Bearer ${token}` } : {}) }, body: body ? JSON.stringify(body) : undefined })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.detail || 'The request could not be completed.')
  return data
}

function Auth({ onAuthenticated }:{onAuthenticated:()=>void}) {
  const [mode, setMode] = useState<'login'|'signup'|'verify'>('login'), [email,setEmail]=useState(''), [password,setPassword]=useState(''), [otp,setOtp]=useState(''), [error,setError]=useState(''), [busy,setBusy]=useState(false)
  const submit = async (event:React.FormEvent) => { event.preventDefault(); setBusy(true); setError(''); try {
    if (mode === 'signup') { await request('/auth/signup','POST',{email,password}); setMode('verify') }
    else if (mode === 'verify') { const res=await request('/auth/verify','POST',{email,otp}); localStorage.setItem('mobility_token',res.token); onAuthenticated() }
    else { const res=await request('/auth/login','POST',{email,password}); localStorage.setItem('mobility_token',res.token); onAuthenticated() }
  } catch (e) { setError(e instanceof Error ? e.message : 'Something went wrong.') } finally { setBusy(false) } }
  return <main className="min-h-screen grid place-items-center p-6 bg-[radial-gradient(circle_at_top_right,#173456,transparent_38%)]">
<form onSubmit={submit} className="w-full max-w-md rounded-2xl border border-line bg-panel p-8 shadow-2xl">
    <div className="mb-8 flex items-center gap-3">
<span className="grid h-11 w-11 place-items-center rounded-xl bg-accent text-ink">
<Activity/>
</span>
<div>
<h1 className="text-xl font-bold">Mobility Command</h1>
<p className="text-sm text-slate-400">Secure fleet operations</p>
</div>
</div>
    <h2 className="mb-5 text-2xl font-semibold">{mode === 'verify' ? 'Verify your email' : mode === 'signup' ? 'Create your account' : 'Welcome back'}</h2>
    {mode !== 'verify' && <>
<label className="block text-sm mb-1">Email address</label>
<input required type="email" value={email} onChange={e=>setEmail(e.target.value)} className="mb-4 w-full rounded-lg border border-line bg-ink p-3 outline-none focus:border-accent" placeholder="operator@company.com"/>
<label className="block text-sm mb-1">Password</label>
<input required minLength={10} type="password" value={password} onChange={e=>setPassword(e.target.value)} className="mb-5 w-full rounded-lg border border-line bg-ink p-3 outline-none focus:border-accent" placeholder="At least 10 characters"/>
</>}
    {mode === 'verify' && <>
<p className="mb-4 text-sm text-slate-400">We sent a six-digit code to <strong>{email}</strong>.</p>
<input required inputMode="numeric" maxLength={6} value={otp} onChange={e=>setOtp(e.target.value)} className="mb-5 w-full rounded-lg border border-line bg-ink p-3 tracking-[.5em] outline-none focus:border-accent" placeholder="000000"/>
</>}
    {error && <p className="mb-4 text-sm text-rose-400">{error}</p>}<button disabled={busy} className="w-full rounded-lg bg-accent py-3 font-semibold text-ink disabled:opacity-50">{busy?'Please wait…':mode === 'verify'?'Verify and enter dashboard':mode === 'signup'?'Send verification code':'Sign in'}</button>
    {mode !== 'verify' && <button type="button" onClick={()=>setMode(mode==='login'?'signup':'login')} className="mt-4 w-full text-sm text-accent">{mode==='login'?'Need an account? Sign up':'Already registered? Sign in'}</button>}
  </form>
</main>
}

const Metric=({label,value,icon}:{label:string;value:string|number;icon:React.ReactNode})=>
<div className="rounded-xl border border-line bg-panel p-5">
<div className="mb-3 flex justify-between text-slate-400">
<span>{label}</span>{icon}</div>
<strong className="text-3xl">{value}</strong>
</div>
function InspectionPanel({frames,visits,api}:{frames:Frame[];visits:Visit[];api:string}) {
  const [index,setIndex]=useState(0), [playing,setPlaying]=useState(false)
  useEffect(()=>setIndex(Math.max(0,frames.length-1)),[frames.length])
  useEffect(()=>{if(!playing||frames.length<2)return;const timer=window.setInterval(()=>setIndex(current=>(current+1)%frames.length),1200);return()=>window.clearInterval(timer)},[playing,frames.length])
  const frame=frames[index]
  if(!frame) return <div className="rounded-xl border border-line p-10 text-center text-slate-400">No saved frames are available for this camera yet.</div>
  return <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_22rem]">
<section className="rounded-xl border border-line bg-panel p-4">
<div className="mb-3 flex items-center justify-between">
<div>
<h2 className="font-semibold">Frame history player</h2>
<p className="text-sm text-slate-400">{new Date(frame.timestamp).toLocaleString()} · {frame.vehicle_count} detections</p>
</div>
<button onClick={()=>setPlaying(!playing)} className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink">{playing?'Pause':'Play'}</button>
</div>
<img src={`${api}${frame.results || frame.raw}`} alt="Annotated camera frame" className="max-h-[65vh] w-full rounded-lg object-contain bg-ink"/>
<div className="mt-4 flex items-center gap-3">
<span className="text-sm text-slate-400">{index+1}/{frames.length}</span>
<input aria-label="Select inspection frame" className="w-full accent-[#44d7b6]" type="range" min="0" max={frames.length-1} value={index} onChange={e=>{setPlaying(false);setIndex(Number(e.target.value))}}/>
</div>
</section>
<aside className="rounded-xl border border-line bg-panel p-4">
<h2 className="font-semibold">Tracking performance</h2>
<p className="mb-4 text-sm text-slate-400">Vehicle visits in this camera history.</p>
<div className="max-h-[70vh] space-y-3 overflow-y-auto">{visits.length?visits.map(visit=>
<article key={visit.visit_id} className="rounded-lg border border-line bg-ink p-3">
<div className="flex justify-between gap-2">
<strong>{visit.visit_id}</strong>
<span className="text-xs text-accent">{visit.class}</span>
</div>
<dl className="mt-2 grid grid-cols-2 gap-y-1 text-sm">
<dt className="text-slate-400">Present frames</dt>
<dd className="text-right">{visit.frames_present} / {visit.frames_captured}</dd>
<dt className="text-slate-400">Coverage</dt>
<dd className="text-right">{(visit.coverage_ratio*100).toFixed(1)}%</dd>
<dt className="text-slate-400">Observed stay</dt>
<dd className="text-right">{visit.observed_stay_seconds.toFixed(1)} s</dd>
</dl>
</article>):<p className="text-sm text-slate-400">No track visits have been recorded yet.</p>}</div>
</aside>
</div>
}
function InspectionWorkflow({frames,api}:{frames:Frame[];api:string}) {
  const [index,setIndex]=useState(0), [playing,setPlaying]=useState(false), [lookback,setLookback]=useState(12), [required,setRequired]=useState(3)
  const canvas=useRef<HTMLCanvasElement>(null)
  useEffect(()=>setIndex(Math.max(0,frames.length-1)),[frames.length])
  useEffect(()=>{if(!playing||frames.length<2)return;const timer=window.setInterval(()=>setIndex(i=>(i+1)%frames.length),1200);return()=>window.clearInterval(timer)},[playing,frames.length])
  const frame=frames[index]
  const accepted=useMemo(()=>{const counts=new Map<string,number>();frames.slice(Math.max(0,index-lookback+1),index+1).forEach(item=>(item.detections||[]).forEach(det=>{if(det.visit_id)counts.set(det.visit_id,(counts.get(det.visit_id)||0)+1)}));return new Set([...counts].filter(([,count])=>count>=required).map(([id])=>id))},[frames,index,lookback,required])
  useEffect(()=>{if(!frame||!canvas.current)return;const image=new Image();image.onload=()=>{const context=canvas.current!.getContext('2d')!;canvas.current!.width=image.naturalWidth;canvas.current!.height=image.naturalHeight;context.drawImage(image,0,0);(frame.detections||[]).filter(det=>det.visit_id&&accepted.has(det.visit_id)).forEach(det=>{const [x1,y1,x2,y2]=det.box;context.strokeStyle='#39ff88';context.lineWidth=2;context.strokeRect(x1,y1,x2-x1,y2-y1);context.fillStyle='#071018';context.fillRect(x1,Math.max(0,y1-20),150,20);context.fillStyle='#39ff88';context.font='12px sans-serif';context.fillText(`${det.visit_id} ${det.confidence.toFixed(2)}`,x1+3,Math.max(13,y1-6))})};image.src=`${api}${frame.averaged || frame.masked || frame.raw}`},[frame,accepted,api])
  if(!frame)return <div className="rounded-xl border border-line p-10 text-center text-slate-400">No saved frames are available for this camera yet.</div>
  return <section className="rounded-xl border border-line bg-panel p-4">
<div className="mb-3 flex flex-wrap items-end justify-between gap-3">
<div>
<h2 className="font-semibold">Retrospective inspection</h2>
<p className="text-sm text-slate-400">Masked frame with boxes reapplied only for persistent visits.</p>
</div>
<div className="flex flex-wrap items-end gap-3">
<label className="text-xs text-slate-400">Look-back frames<input type="number" min="2" max="200" value={lookback} onChange={e=>setLookback(Number(e.target.value))} className="mt-1 block w-24 rounded border border-line bg-ink p-2 text-sm text-white"/>
</label>
<label className="text-xs text-slate-400">Required frames<input type="number" min="2" max="50" value={required} onChange={e=>setRequired(Number(e.target.value))} className="mt-1 block w-24 rounded border border-line bg-ink p-2 text-sm text-white"/>
</label>
<button onClick={()=>setPlaying(!playing)} className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink">{playing?'Pause':'Play'}</button>
</div>
</div>
<canvas ref={canvas} className="max-h-[70vh] w-full rounded-lg bg-ink object-contain"/>
<div className="mt-4 flex items-center gap-3">
<span className="text-sm text-slate-400">{index+1}/{frames.length} · {accepted.size} stable visits</span>
<input className="w-full accent-[#44d7b6]" type="range" min="0" max={frames.length-1} value={index} onChange={e=>{setPlaying(false);setIndex(Number(e.target.value))}}/>
</div>
</section>
}

function InspectionCharts({visits}:{visits:Visit[]}) {
  const totalStay=visits.reduce((sum,visit)=>sum+visit.observed_stay_seconds,0)
  const averageStay=visits.length?totalStay/visits.length:0
  const averageCoverage=visits.length?visits.reduce((sum,visit)=>sum+visit.coverage_ratio,0)/visits.length:0
  const maxStay=Math.max(1,...visits.map(visit=>visit.observed_stay_seconds))
  return <aside className="rounded-xl border border-line bg-panel p-4">
<h2 className="font-semibold">Playback analytics</h2>
<p className="mb-4 text-sm text-slate-400">Metrics from recorded vehicle visits.</p>
<div className="grid grid-cols-2 gap-2">
<div className="rounded-lg bg-ink p-3">
<p className="text-xs text-slate-400">Average stay</p>
<strong>{averageStay.toFixed(1)} s</strong>
</div>
<div className="rounded-lg bg-ink p-3">
<p className="text-xs text-slate-400">Cumulative stay</p>
<strong>{totalStay.toFixed(1)} s</strong>
</div>
<div className="rounded-lg bg-ink p-3">
<p className="text-xs text-slate-400">Tracked visits</p>
<strong>{visits.length}</strong>
</div>
<div className="rounded-lg bg-ink p-3">
<p className="text-xs text-slate-400">Avg coverage</p>
<strong>{(averageCoverage*100).toFixed(1)}%</strong>
</div>
</div>
<h3 className="mb-3 mt-5 text-sm font-medium">Stay duration per vehicle visit</h3>
<div className="max-h-[52vh] space-y-3 overflow-y-auto">{visits.length?visits.map(visit=>
<div key={visit.visit_id}>
<div className="mb-1 flex justify-between gap-2 text-xs">
<span className="truncate text-slate-300">{visit.visit_id}</span>
<span>{visit.observed_stay_seconds.toFixed(1)} s</span>
</div>
<div className="h-2 overflow-hidden rounded bg-ink">
<div className="h-full rounded bg-accent" style={{width:`${(visit.observed_stay_seconds/maxStay)*100}%`}}/>
</div>
<p className="mt-1 text-xs text-slate-500">{visit.frames_present}/{visit.frames_captured} frames · {(visit.coverage_ratio*100).toFixed(1)}%</p>
</div>):<p className="text-sm text-slate-400">No persistent vehicle visits yet.</p>}</div>
</aside>
}

const LABELME_URL = import.meta.env.VITE_LABELME_URL || 'http://localhost:8080'

function LabelMeWorkspace({ cameraId }: { cameraId?: number }) {
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [embedUrl, setEmbedUrl] = useState(LABELME_URL)
  const [annotationFile, setAnnotationFile] = useState<File>()

  const prepare = async () => {
    if (!cameraId) return
    setBusy(true)
    try {
      const data = await request(`/cameras/${cameraId}/labelme/workspace`, 'POST')
      setMessage(
        `${data.copied_frames} raw frames copied to ${data.image_directory}. ` +
        `In the embedded desktop below, open a terminal or double-click Labelme and load ${data.image_directory}, draw "parking" shapes, save the JSON, then import it here.`
      )
      setEmbedUrl(LABELME_URL)
    } catch (e) {
      setMessage(e instanceof Error ? e.message : 'Could not prepare LabelMe.')
    } finally {
      setBusy(false)
    }
  }

  const importAnnotation = async () => {
    if (!cameraId) return
    if (!annotationFile) {
      setMessage('Choose the JSON file saved by LabelMe first, then click Use parking mask.')
      return
    }
    setBusy(true)
    try {
      const annotation = JSON.parse(await annotationFile.text())
      const data = await request(`/cameras/${cameraId}/labelme/parking-area`, 'POST', { annotation })
      setMessage(`${data.parking_areas} parking areas saved as parking_area.json. New frames will use this fixed parking mask.`)
    } catch (e) {
      setMessage(e instanceof Error ? e.message : 'Could not import the LabelMe JSON.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="space-y-5 rounded-xl border border-line bg-panel p-6">
      <div>
        <h2 className="text-xl font-semibold">LabelMe parking-area setup</h2>
        <p className="mt-2 text-sm text-slate-400">
          Draw rectangles or polygons around parking bays—not vehicles—and label every shape <code>parking</code>.
          Save the JSON file, then upload it below to update this camera&apos;s parking mask and occupancy calculation.
        </p>
      </div>

      <div className="flex flex-wrap items-end gap-3">
        <button
          disabled={!cameraId || busy}
          onClick={prepare}
          className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink disabled:opacity-50"
        >
          Prepare frames &amp; load LabelMe
        </button>
        <label className="text-sm text-slate-300">
          Import saved LabelMe JSON
          <input
            type="file"
            accept="application/json,.json"
            onChange={e => setAnnotationFile(e.target.files?.[0])}
            className="mt-1 block text-sm"
          />
          {annotationFile && <span className="mt-1 block text-xs text-accent">Selected: {annotationFile.name}</span>}
        </label>
        <button
          type="button"
          disabled={!cameraId || busy}
          onClick={importAnnotation}
          className="rounded-lg border border-accent px-4 py-2 font-semibold text-accent disabled:opacity-50"
        >
          Use parking mask
        </button>
      </div>

      {message && (
        <p className="rounded-lg border border-line bg-ink p-3 text-sm text-slate-300">{message}</p>
      )}

      <div className="overflow-hidden rounded-xl border border-line bg-ink">
        <iframe
          src={embedUrl}
          title="LabelMe XFCE Workspace"
          className="h-[72vh] w-full border-0"
          allow="clipboard-read; clipboard-write"
        />
      </div>
    </section>
  )
}

function CameraPipelinePanel({cameraId,cameraName}:{cameraId?:number;cameraName?:string}) {
  const defaults:CameraPipelineSettings={detection_threshold:.25,labelme_mask_enabled:true,segformer_enabled:true,segformer_input:'labelme',temporal_average_enabled:true,temporal_average_frames:12,temporal_presence_ratio:.7,detection_input:'raw',visualization_input:'averaged'}
  const [config,setConfig]=useState<CameraPipelineSettings>(defaults), [saved,setSaved]=useState(false), [error,setError]=useState('')
  useEffect(()=>{if(!cameraId)return;request(`/cameras/${cameraId}/pipeline-config`).then(data=>setConfig(data)).catch(e=>setError(e.message))},[cameraId])
  const save=async(event:React.FormEvent)=>{event.preventDefault();if(!cameraId)return;try{await request(`/cameras/${cameraId}/pipeline-config`,'PUT',config);setSaved(true);window.setTimeout(()=>setSaved(false),2500)}catch(e){setError(e instanceof Error?e.message:'Could not save camera pipeline.')}}
  const inputs=['raw','labelme','segformer','averaged'] as const
  const select=(label:string,value:string,onChange:(value:any)=>void,options:readonly string[]=inputs)=><label className="text-sm">{label}<select value={value} onChange={e=>onChange(e.target.value)} className="mt-1 block w-full rounded-lg border border-line bg-ink p-2">{options.map(option=><option key={option} value={option}>{option}</option>)}</select></label>
  if(!cameraId)return <section className="rounded-xl border border-line bg-panel p-6 text-slate-400">Select a camera to configure its pipeline.</section>
  return <form onSubmit={save} className="space-y-4 rounded-xl border border-line bg-panel p-5"><div><h2 className="text-xl font-semibold">{cameraName ?? `Camera ${cameraId}`} pipeline</h2><p className="text-sm text-slate-400">Each stage receives a selected prior result. Changes apply to the next captured frame.</p></div>{error&&<p className="text-sm text-rose-300">{error}</p>}<div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4"><section className="rounded-lg border border-line bg-ink p-3"><h3 className="font-medium">1. LabelMe mask</h3><label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={config.labelme_mask_enabled} onChange={e=>setConfig({...config,labelme_mask_enabled:e.target.checked})}/>Use fixed parking-area mask</label><p className="mt-2 text-xs text-slate-400">Produces a colored parking-area preview.</p></section><section className="rounded-lg border border-line bg-ink p-3"><h3 className="font-medium">2. SegFormer</h3><label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={config.segformer_enabled} onChange={e=>setConfig({...config,segformer_enabled:e.target.checked})}/>Enable segmentation</label>{select('Input',config.segformer_input,value=>setConfig({...config,segformer_input:value}),['raw','labelme'])}</section><section className="rounded-lg border border-line bg-ink p-3"><h3 className="font-medium">3. Average frames</h3><label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={config.temporal_average_enabled} onChange={e=>setConfig({...config,temporal_average_enabled:e.target.checked})}/>Keep persistent pixels</label><label className="mt-2 block text-sm">Frames<input type="number" min="2" max="200" value={config.temporal_average_frames} onChange={e=>setConfig({...config,temporal_average_frames:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-ink p-2"/></label><label className="mt-2 block text-sm">Presence ratio<input type="number" min=".05" max="1" step=".05" value={config.temporal_presence_ratio} onChange={e=>setConfig({...config,temporal_presence_ratio:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-ink p-2"/></label></section><section className="rounded-lg border border-line bg-ink p-3"><h3 className="font-medium">4. Detection & results</h3>{select('Detection input',config.detection_input,value=>setConfig({...config,detection_input:value}))}{select('Visualization input',config.visualization_input,value=>setConfig({...config,visualization_input:value}))}<label className="mt-2 block text-sm">Confidence<input type="number" min=".1" max="1" step=".05" value={config.detection_threshold} onChange={e=>setConfig({...config,detection_threshold:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-ink p-2"/></label></section></div><button className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink">{saved?'Saved':'Save camera pipeline'}</button></form>
}

function App() {
  const [authenticated,setAuthenticated]=useState(!!localStorage.getItem('mobility_token')), [cameras,setCameras]=useState<CameraItem[]>([]), [selected,setSelected]=useState<number|undefined>(), [frames,setFrames]=useState<Frame[]>([]), [summary,setSummary]=useState<Summary>(), [visits,setVisits]=useState<Visit[]>([]), [tab,setTab]=useState<'overview'|'vision'|'performance'|'inspection'|'labelme'>('overview'), [chosen,setChosen]=useState<number[]>([]), [error,setError]=useState(''), [add,setAdd]=useState(false), [settings,setSettings]=useState<PipelineSettings>({max_concurrent_cameras:4}), [settingsSaved,setSettingsSaved]=useState(false)
  const active = cameras.filter(c=>c.status==='active').length
  const selectedCamera=cameras.find(c=>c.id===selected); const latest=frames.at(-1)
  const asset=(path?:string)=>path ? `${API}${path}` : undefined
  const load = async () => { try { const data=await request('/cameras/stats'); setCameras(data); if (!selected && data[0]) setSelected(data[0].id) } catch(e) { setError(e instanceof Error?e.message:'Failed to load fleet.') } }
  useEffect(()=>{ if(authenticated) load() },[authenticated])
  useEffect(()=>{ if(authenticated) request('/config').then(setSettings).catch(e=>setError(e.message)) },[authenticated])
  useEffect(()=>{
    if(!selected) return
    const refreshAnalytics = () => request(`/cameras/${selected}/analytics`)
      .then(data=>{ setFrames(data.frames); setSummary(data.summary); setVisits(data.visits || []) })
      .catch(e=>setError(e.message))
    refreshAnalytics()
    const timer = window.setInterval(refreshAnalytics, 10_000)
    return () => window.clearInterval(timer)
  },[selected])
  useEffect(()=>{
    const openFrame=(event:MouseEvent)=>{
      const image=event.target instanceof HTMLImageElement ? event.target : null
      if(!image || !image.src.includes('/files/')) return
      window.open(image.src, '_blank', 'noopener,noreferrer')
    }
    document.addEventListener('click',openFrame)
    return ()=>document.removeEventListener('click',openFrame)
  },[])
  const command=async(action:string, ids:number[])=>{try{ if(ids.length>1) await request(`/pipeline/fleet/${action}`,'POST',{camera_ids:ids}); else await request(`/pipeline/${action}`,'POST',{camera_id:ids[0]}); await load()}catch(e){setError(e instanceof Error?e.message:'Command failed')}}
  const addCamera=async(event:React.FormEvent<HTMLFormElement>)=>{event.preventDefault(); const data=new FormData(event.currentTarget); try{await request('/cameras/','POST',{name:data.get('name'),url:data.get('url')});setAdd(false);load()}catch(e){setError(e instanceof Error?e.message:'Could not create camera')}}
  const saveSettings=async(event:React.FormEvent)=>{event.preventDefault();try{await request('/config','PUT',settings);setSettingsSaved(true);window.setTimeout(()=>setSettingsSaved(false),2500)}catch(e){setError(e instanceof Error?e.message:'Could not save settings')}}
  if(!authenticated) return <Auth onAuthenticated={()=>setAuthenticated(true)}/>
  return <div className="min-h-screen">
<header className="flex flex-wrap items-center justify-between gap-4 border-b border-line bg-panel px-6 py-4">
<div className="flex items-center gap-3">
<Activity className="text-accent"/>
<b>Mobility Command</b>
<span className="rounded-full bg-slate-800 px-3 py-1 text-xs text-slate-300">Admin</span>
</div>
<div className="flex gap-2">
<button onClick={()=>setAdd(true)} className="flex items-center gap-2 rounded-lg bg-accent px-3 py-2 text-sm font-semibold text-ink">
<Plus size={16}/> Add camera</button>
<button onClick={()=>{localStorage.removeItem('mobility_token');setAuthenticated(false)}} className="rounded-lg border border-line p-2 text-slate-300">
<LogOut size={17}/>
</button>
</div>
</header>
    <div className="mx-auto max-w-7xl p-6">
<nav className="mb-6 flex gap-2 border-b border-line">{(['overview','vision','labelme','inspection','performance'] as const).map(item=>
<button key={item} onClick={()=>setTab(item)} className={`px-4 py-3 capitalize ${tab===item?'border-b-2 border-accent text-accent':'text-slate-400'}`}>{item}</button>)}</nav>{error&&<div className="mb-4 rounded-lg border border-rose-900 bg-rose-950/30 p-3 text-sm text-rose-300">{error}</div>}
    {tab==='labelme' && <LabelMeWorkspace cameraId={selected}/>} 
    {tab==='inspection' && <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_22rem]">
<InspectionWorkflow frames={frames} api={API}/>
<InspectionCharts visits={visits}/>
</div>} 
    {tab==='overview' && <>
<section className="mb-6 grid gap-4 md:grid-cols-4">
<Metric label="Registered cameras" value={cameras.length} icon={<Camera size={18}/>}/>
<Metric label="Active streams" value={active} icon={<Activity size={18}/>}/>
<Metric label="Selected frames" value={summary?.frame_count ?? '—'} icon={<Eye size={18}/>}/>
<Metric label="Tracked vehicles" value={summary?.tracked_vehicles ?? '—'} icon={<Users size={18}/>}/>
</section>
<form onSubmit={saveSettings} className="mb-6 flex flex-wrap items-end gap-4 rounded-xl border border-line bg-panel p-5">
<div>
<h2 className="font-semibold">Fleet capacity</h2>
<p className="text-sm text-slate-400">Limits simultaneous camera pipelines; excess cameras wait in Celery.</p>
</div>
<label className="ml-auto text-sm">Maximum cameras<input type="number" min="1" max="25" value={settings.max_concurrent_cameras} onChange={e=>setSettings({...settings,max_concurrent_cameras:Number(e.target.value)})} className="mt-1 block w-28 rounded-lg border border-line bg-ink p-2"/>
</label>
<button className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink">{settingsSaved?'Saved':'Save fleet capacity'}</button>
</form>
<section className="rounded-xl border border-line bg-panel">
<div className="flex items-center justify-between p-5">
<div>
<h2 className="font-semibold">Fleet control</h2>
<p className="text-sm text-slate-400">Select cameras, then apply an action to one or many streams.</p>
</div>
<div className="flex gap-2">
<button onClick={()=>command('start',chosen)} disabled={!chosen.length} className="action bg-emerald-400">
<Play size={15}/>Start</button>
<button onClick={()=>command('pause',chosen)} disabled={!chosen.length} className="action bg-amber-300">
<Pause size={15}/>Pause</button>
<button onClick={()=>command('stop',chosen)} disabled={!chosen.length} className="action bg-rose-400">
<Square size={14}/>Stop</button>
</div>
</div>
<div className="overflow-x-auto">
<table className="w-full text-left text-sm">
<thead className="border-y border-line text-slate-400">
<tr>
<th className="p-4">
<input type="checkbox" checked={chosen.length===cameras.length&&!!cameras.length} onChange={e=>setChosen(e.target.checked?cameras.map(c=>c.id):[])}/>
</th>
<th>Name</th>
<th>Status</th>
<th>Runtime</th>
<th>
</th>
</tr>
</thead>
<tbody>{cameras.map(camera=>
<tr key={camera.id} className="border-b border-line/70">
<td className="p-4">
<input type="checkbox" checked={chosen.includes(camera.id)} onChange={e=>setChosen(e.target.checked?[...chosen,camera.id]:chosen.filter(id=>id!==camera.id))}/>
</td>
<td>
<button onClick={()=>{setSelected(camera.id);setTab('vision')}} className="font-medium hover:text-accent">{camera.name}</button>
<p className="max-w-64 truncate text-xs text-slate-500">{camera.url}</p>
</td>
<td>
<span className={`rounded-full px-2 py-1 text-xs ${camera.status==='active'?'bg-emerald-500/15 text-emerald-300':'bg-slate-700 text-slate-300'}`}>{camera.status}</span>
</td>
<td>{camera.hours_recorded.toFixed(2)} h</td>
<td>
<button onClick={()=>command(camera.status==='active'?'pause':'start',[camera.id])} className="text-accent">{camera.status==='active'?'Pause':'Start'}</button>
</td>
</tr>)}</tbody>
</table>
</div>
</section>
</>}
    {tab==='vision' && <section>
<div className="mb-5 flex flex-wrap items-center justify-between gap-3">
<div>
<h2 className="text-xl font-semibold">Camera visual review</h2>
<p className="text-sm text-slate-400">Raw ingestion, SegFormer mask, temporal average, and tracked detection output.</p>
</div>
<select value={selected ?? ''} onChange={e=>setSelected(Number(e.target.value))} className="rounded-lg border border-line bg-panel p-2">{cameras.map(c=>
<option key={c.id} value={c.id}>{c.name}</option>)}</select>
</div>{latest?<>
<CameraPipelinePanel cameraId={selected} cameraName={selectedCamera?.name}/><div className="mt-5 grid gap-4 lg:grid-cols-5">{([['Raw frame','raw'],['LabelMe mask','labelme'],['SegFormer mask','masked'],['Final averaged mask','averaged'],['Detection result','results']] as const).map(([label,key])=>
<article key={key} className="overflow-hidden rounded-xl border border-line bg-panel">
<div className="p-4 font-medium">{label}</div>{asset(latest[key])?<img className="aspect-video w-full object-cover" src={asset(latest[key])}/>:<div className="grid aspect-video place-items-center text-slate-500">No asset yet</div>}</article>)}</div>
<p className="mt-4 text-sm text-slate-400">Latest frame: {new Date(latest.timestamp).toLocaleString()} · {latest.vehicle_count} detections{latest.occupancy?.rate != null ? ` · Parking occupancy ${(latest.occupancy.rate*100).toFixed(1)}% (${latest.occupancy.occupied_pixels.toLocaleString()} occupied / ${latest.occupancy.parking_pixels.toLocaleString()} parking pixels)` : ' · Add a LabelMe parking annotation to calculate occupancy.'}</p>
</>:<><CameraPipelinePanel cameraId={selected} cameraName={selectedCamera?.name}/><div className="mt-5 rounded-xl border border-line p-10 text-center text-slate-400">No saved frames are available for {selectedCamera?.name ?? 'this camera'}.</div></>}</section>}
    {tab==='performance' && <section>
<h2 className="mb-1 text-xl font-semibold">Model performance</h2>
<p className="mb-6 text-sm text-slate-400">Inference quality metrics computed from the selected camera’s tracking registry.</p>
<div className="grid gap-4 md:grid-cols-3">
<Metric label="Average detection confidence" value={summary ? `${(summary.avg_confidence*100).toFixed(1)}%`:'—'} icon={<ShieldCheck size={18}/>}/>
<Metric label="Total detections" value={summary?.detections ?? '—'} icon={<Check size={18}/>}/>
<Metric label="Frames evaluated" value={summary?.frame_count ?? '—'} icon={<Eye size={18}/>}/>
</div>
<div className="mt-6 rounded-xl border border-line bg-panel p-5">
<h3 className="mb-4 font-medium">Detection volume — latest frames</h3>
<div className="flex h-48 items-end gap-1">{frames.slice(-40).map(frame=>
<div key={frame.id} title={`${frame.vehicle_count} vehicles`} className="min-w-1 flex-1 rounded-t bg-accent/80" style={{height:`${Math.max(4,Math.min(100,frame.vehicle_count*12))}%`}}/> )}</div>
</div>
</section>}</div>
    {add&&<div className="fixed inset-0 grid place-items-center bg-black/65 p-4">
<form onSubmit={addCamera} className="w-full max-w-md rounded-xl border border-line bg-panel p-6">
<h2 className="mb-4 text-xl font-semibold">Register camera</h2>
<input name="name" required placeholder="Camera or lot name" className="mb-3 w-full rounded-lg border border-line bg-ink p-3"/>
<input name="url" required placeholder="Public webcam URL" className="mb-4 w-full rounded-lg border border-line bg-ink p-3"/>
<div className="flex justify-end gap-2">
<button type="button" onClick={()=>setAdd(false)} className="rounded-lg px-4 py-2">Cancel</button>
<button className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink">Deploy</button>
</div>
</form>
</div>}</div>
}
export default App
