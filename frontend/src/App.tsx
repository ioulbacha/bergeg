import { useEffect, useMemo, useRef, useState } from 'react'
import { Activity, Camera, Check, Eye, LogOut, Pause, Play, Plus, ShieldCheck, Square, Users } from 'lucide-react'

const API = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000'
type CameraItem = { id:number; camera_uid:string; name:string; url:string; city?:string; country?:string; postal_code?:string; status:string; hours_recorded:number }
type Detection = { visit_id?:string; track_id?:number|null; box:number[]; confidence:number; class:string }
type HeightAdjustedOccupancy = { occupied_ground_area_m2:number; parking_ground_area_m2:number; rate:number|null; calibration_points:number }
type Occupancy = { parking_pixels:number; occupied_pixels:number; empty_pixels:number; rate:number|null; height_adjusted?:HeightAdjustedOccupancy|null }
type Frame = { id:string; timestamp:string; vehicle_count:number; filtered_count:number; raw?:string; labelme?:string; masked?:string; segmentation_heatmap?:string; averaged?:string; results?:string; visualization?:string; occupancy?:Occupancy; detections?:Detection[] }
type Summary = { frame_count:number; detections:number; avg_confidence:number; tracked_vehicles:number }
type PipelineState = { occupancy?:Occupancy; average_mask?:{enabled:boolean;input:string;pixels:number;frame_ratio:number;window_frames:number;presence_ratio:number}; detection?:{input:string;vehicle_count:number;persistent_vehicle_count:number;average_confidence:number} }
type TimedPipelineState = PipelineState & { timestamp?:string }
type PipelineSettings = { max_concurrent_cameras:number }
type CameraPipelineSettings = { detection_threshold:number; labelme_mask_enabled:boolean; labelme_mask_style:'normal'|'inverted'; labelme_visualization_input:'raw'|'labelme'; segformer_enabled:boolean; segformer_input:'raw'|'labelme'; segformer_visualization_input:'raw'|'labelme'|'segformer'; segformer_mask_style:'normal'|'inverted'; temporal_average_enabled:boolean; temporal_average_input:'raw'|'labelme'|'segformer'; temporal_average_visualization_input:'raw'|'labelme'|'segformer'|'averaged'; temporal_average_mask_style:'normal'|'inverted'; temporal_average_frames:number; temporal_presence_ratio:number; detection_input:'raw'|'labelme'|'segformer'|'averaged'; visualization_input:'raw'|'labelme'|'segformer'|'averaged'|'results'; tracking_enabled:boolean; tracking_overlap_threshold:number; tracking_max_gap_seconds:number; tracking_box_presence_ratio:number; ground_plane_image_points:number[][]; ground_plane_world_points:number[][]; night_start:string; night_end:string; night_gamma:number; night_clahe_clip:number; auto_dark_luma_threshold:number|null }
type Visit = { visit_id:string; class:string; frames_present:number; frames_captured:number; coverage_ratio:number; observed_stay_seconds:number; start_time?:string; end_time?:string }

function drawStageOverlay(ctx:CanvasRenderingContext2D,width:number,height:number,stage:any,name:string,showLabels=false) {
  const polygons=stage.polygons||[], path=(item:any)=>{const points=item.points||[];if(points.length<3)return false;ctx.moveTo(points[0][0],points[0][1]);points.slice(1).forEach((point:number[])=>ctx.lineTo(point[0],point[1]));ctx.closePath();return true}
  ctx.strokeStyle=stage.color;ctx.lineWidth=name==='tracking'?3:2
  if(stage.style==='inverted') { ctx.save();ctx.beginPath();ctx.rect(0,0,width,height);polygons.forEach((item:any)=>path(item));ctx.clip('evenodd');ctx.fillStyle=`${stage.color}55`;ctx.fillRect(0,0,width,height);ctx.restore() }
  polygons.forEach((item:any)=>{ctx.beginPath();if(!path(item))return;if(stage.style!=='inverted'){ctx.fillStyle=`${stage.color}33`;ctx.fill()}ctx.stroke();if(showLabels||name==='detections'||name==='tracking'){ctx.fillStyle=stage.color;ctx.font='12px sans-serif';ctx.fillText(showLabels?name:item.visit_id||item.class||name,item.points[0][0]+3,Math.max(12,item.points[0][1]-4))}})
}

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
function OccupancyRates({occupancy}:{occupancy?:Occupancy}) {
  const pixelRate=occupancy?.rate
  const ground=occupancy?.height_adjusted
  return <div className="grid gap-3 sm:grid-cols-2">
    <div className="rounded-lg border border-line bg-ink p-3"><p className="text-xs text-slate-400">Pixel occupancy</p><strong className="text-xl">{pixelRate != null?`${(pixelRate*100).toFixed(1)}%`:'- '}</strong>{occupancy&&<p className="mt-1 text-xs text-slate-500">{occupancy.occupied_pixels.toLocaleString()} / {occupancy.parking_pixels.toLocaleString()} parking pixels</p>}</div>
    <div className="rounded-lg border border-line bg-ink p-3"><p className="text-xs text-slate-400">Ground-truth occupancy</p><strong className="text-xl">{ground?.rate != null?`${(ground.rate*100).toFixed(1)}%`:'- '}</strong>{ground?<p className="mt-1 text-xs text-slate-500">{ground.occupied_ground_area_m2.toFixed(2)} / {ground.parking_ground_area_m2.toFixed(2)} m2</p>:<p className="mt-1 text-xs text-amber-300">Ground-plane calibration required</p>}</div>
  </div>
}
function StageOverlay({frame,api,stages}:{frame:Frame;api:string;stages:string[]}) {
  const canvas=useRef<HTMLCanvasElement>(null)
  useEffect(()=>{if(!canvas.current||!frame.raw||!frame.visualization)return;let cancelled=false;Promise.all([fetch(`${api}${frame.visualization}`).then(r=>r.json()),new Promise<HTMLImageElement>((resolve,reject)=>{const image=new Image();image.onload=()=>resolve(image);image.onerror=reject;image.src=`${api}${frame.raw}`})]).then(([data,image])=>{if(cancelled||!canvas.current)return;const ctx=canvas.current.getContext('2d')!;canvas.current.width=image.naturalWidth;canvas.current.height=image.naturalHeight;ctx.drawImage(image,0,0);stages.forEach(name=>{const stage=data.stages?.[name];if(stage)drawStageOverlay(ctx,canvas.current!.width,canvas.current!.height,stage,name)})}).catch(()=>{});return()=>{cancelled=true}},[frame,api,stages.join(',')])
  return <canvas ref={canvas} className="aspect-video w-full rounded bg-ink object-contain"/>
}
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
<StageOverlay frame={frame} api={api} stages={['labelme','segformer','averaged','detections','tracking']}/>
<div className="mt-4"><OccupancyRates occupancy={frame.occupancy}/></div>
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
  const [index,setIndex]=useState(0), [playing,setPlaying]=useState(false), [lookback,setLookback]=useState(12), [required,setRequired]=useState(3), [rangeStart,setRangeStart]=useState(0), [rangeEnd,setRangeEnd]=useState(0), [layer,setLayer]=useState<'raw'|'labelme'|'masked'|'averaged'|'results'|'tracking'>('averaged')
  const canvas=useRef<HTMLCanvasElement>(null)
  useEffect(()=>{const last=Math.max(0,frames.length-1);setIndex(last);setRangeStart(0);setRangeEnd(last)},[frames.length])
  useEffect(()=>{if(!playing||rangeEnd<=rangeStart)return;const timer=window.setInterval(()=>setIndex(i=>i>=rangeEnd?rangeStart:i+1),1200);return()=>window.clearInterval(timer)},[playing,rangeStart,rangeEnd])
  const frame=frames[index]
  const accepted=useMemo(()=>{const counts=new Map<string,number>();frames.slice(Math.max(0,index-lookback+1),index+1).forEach(item=>(item.detections||[]).forEach(det=>{if(det.visit_id)counts.set(det.visit_id,(counts.get(det.visit_id)||0)+1)}));return new Set([...counts].filter(([,count])=>count>=required).map(([id])=>id))},[frames,index,lookback,required])
  useEffect(()=>{if(!frame||!canvas.current)return;const image=new Image();image.onload=()=>{const context=canvas.current!.getContext('2d')!;canvas.current!.width=image.naturalWidth;canvas.current!.height=image.naturalHeight;context.drawImage(image,0,0);if(layer!=='results')(frame.detections||[]).filter(det=>det.visit_id&&accepted.has(det.visit_id)).forEach(det=>{const [x1,y1,x2,y2]=det.box;context.strokeStyle='#39ff88';context.lineWidth=2;context.strokeRect(x1,y1,x2-x1,y2-y1);context.fillStyle='#071018';context.fillRect(x1,Math.max(0,y1-20),150,20);context.fillStyle='#39ff88';context.font='12px sans-serif';context.fillText(`${det.visit_id} ${det.confidence.toFixed(2)}`,x1+3,Math.max(13,y1-6))})};image.src=`${api}${(frame as unknown as Record<string,string|undefined>)[layer] || frame.raw}`},[frame,accepted,api,layer])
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
<label className="text-xs text-slate-400">Playback layer<select value={layer} onChange={e=>setLayer(e.target.value as typeof layer)} className="mt-1 block rounded border border-line bg-ink p-2 text-sm text-white">
<option value="raw">Raw frame</option>
<option value="labelme">LabelMe mask</option>
<option value="masked">SegFormer result</option>
<option value="averaged">Averaged result</option>
<option value="results">Detection result</option>
<option value="tracking">Tracking result</option>
</select>
</label>
<button onClick={()=>setPlaying(!playing)} className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink">{playing?'Pause':'Play'}</button>
</div>
</div>
<StageOverlay frame={frame} api={api} stages={layer==='raw'?[]:layer==='masked'?['segformer']:layer==='results'?['detections']:layer==='tracking'?['detections','tracking']:[layer]}/>
<div className="mt-4"><OccupancyRates occupancy={frame.occupancy}/></div>
<div className="mt-4 flex items-center gap-3">
<span className="text-sm text-slate-400">{index+1}/{frames.length} · {accepted.size} stable visits</span>
<input className="w-full accent-[#44d7b6]" type="range" min={rangeStart} max={rangeEnd} value={index} onChange={e=>{setPlaying(false);setIndex(Number(e.target.value))}}/>
</div>
<div className="mt-4 grid gap-3 rounded-lg border border-line bg-ink p-3 md:grid-cols-2">
<label className="text-xs text-slate-400">Collection start: {rangeStart+1}<input className="mt-1 block w-full accent-[#44d7b6]" type="range" min="0" max={rangeEnd} value={rangeStart} onChange={e=>{const value=Number(e.target.value);setRangeStart(value);if(index<value)setIndex(value)}}/>
</label>
<label className="text-xs text-slate-400">Collection end: {rangeEnd+1}<input className="mt-1 block w-full accent-[#44d7b6]" type="range" min={rangeStart} max={frames.length-1} value={rangeEnd} onChange={e=>{const value=Number(e.target.value);setRangeEnd(value);if(index>value)setIndex(value)}}/>
</label>
</div>
<div className="mt-4 grid gap-2 text-xs sm:grid-cols-5">
<div className="rounded bg-slate-700 p-2">
<b>Raw</b>
<br/>Original camera pixels.</div>
<div className="rounded bg-orange-500/30 p-2">
<b>LabelMe</b>
<br/>Orange parking-area overlay.</div>
<div className="rounded bg-red-500/30 p-2">
<b>SegFormer</b>
<br/>Red occupied pixels.</div>
<div className="rounded bg-emerald-500/30 p-2">
<b>Average</b>
<br/>Green persistent pixels.</div>
<div className="rounded bg-[#39ff88]/20 p-2">
<b>Detection</b>
<br/>Green boxes are tracked vehicles.</div>
</div>
</section>
}

function InspectionCharts({visits}:{visits:Visit[]}) {
  const maxMinutes=Math.max(1,Math.ceil(Math.max(60,...visits.map(visit=>visit.observed_stay_seconds))/60)), [minMinutes,setMinMinutes]=useState(0), [maxSelected,setMaxSelected]=useState(maxMinutes), [from,setFrom]=useState(''), [to,setTo]=useState('')
  useEffect(()=>setMaxSelected(current=>Math.max(current,maxMinutes)),[maxMinutes])
  const shown=visits.filter(visit=>{const minutes=visit.observed_stay_seconds/60,start=visit.start_time?new Date(visit.start_time).getTime():NaN,end=visit.end_time?new Date(visit.end_time).getTime():NaN,fromTime=from?new Date(from).getTime():-Infinity,toTime=to?new Date(to).getTime():Infinity;return minutes>=minMinutes&&minutes<=maxSelected&&(!Number.isFinite(start)||!Number.isFinite(end)||(end>=fromTime&&start<=toTime))})
  const totalStay=shown.reduce((sum,visit)=>sum+visit.observed_stay_seconds,0)
  const averageStay=shown.length?totalStay/shown.length:0
  const averageCoverage=shown.length?shown.reduce((sum,visit)=>sum+visit.coverage_ratio,0)/shown.length:0
  const maxStay=Math.max(1,...shown.map(visit=>visit.observed_stay_seconds))
  const formatTime=(value?:string)=>value?new Date(value).toLocaleString():'Not recorded'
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
<strong>{shown.length}</strong>
</div>
<div className="rounded-lg bg-ink p-3">
<p className="text-xs text-slate-400">Avg coverage</p>
<strong>{(averageCoverage*100).toFixed(1)}%</strong>
</div>
</div>
<h3 className="mb-3 mt-5 text-sm font-medium">Stay duration per vehicle visit</h3>
<div className="mb-4 rounded-lg bg-ink p-3 text-xs"><div className="flex justify-between"><span>Duration filter</span><span>{minMinutes}–{maxSelected} min</span></div><input className="mt-2 w-full accent-[#44d7b6]" type="range" min="0" max={maxMinutes} value={Math.min(minMinutes,maxMinutes)} onChange={e=>setMinMinutes(Math.min(Number(e.target.value),maxSelected))}/><input className="w-full accent-[#44d7b6]" type="range" min="0" max={maxMinutes} value={Math.min(maxSelected,maxMinutes)} onChange={e=>setMaxSelected(Math.max(Number(e.target.value),minMinutes))}/><label className="mt-2 block">Visit overlaps from<input type="datetime-local" value={from} onChange={e=>setFrom(e.target.value)} className="mt-1 block w-full rounded border border-line bg-panel p-1"/></label><label className="mt-2 block">Visit overlaps until<input type="datetime-local" value={to} onChange={e=>setTo(e.target.value)} className="mt-1 block w-full rounded border border-line bg-panel p-1"/></label></div>
<div className="max-h-[52vh] space-y-3 overflow-y-auto">{shown.length?shown.map(visit=>
<div key={visit.visit_id}>
<div className="mb-1 flex justify-between gap-2 text-xs">
<span className="truncate text-slate-300">{visit.visit_id}</span>
<span>{(visit.observed_stay_seconds/60).toFixed(1)} min</span>
</div>
<div className="h-2 overflow-hidden rounded bg-ink">
<div className="h-full rounded bg-accent" style={{width:`${(visit.observed_stay_seconds/maxStay)*100}%`}}/>
</div>
<p className="mt-1 text-xs text-slate-500">Start: {formatTime(visit.start_time)}<br/>End: {formatTime(visit.end_time)}</p>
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

function YoloTrainingWorkspace({cameraId,cameraName}:{cameraId?:number;cameraName?:string}) {
  const [classes,setClasses]=useState('car\ntruck\nbus\nmotorcycle'), [workspace,setWorkspace]=useState<any>(), [models,setModels]=useState<any>(), [baseModels,setBaseModels]=useState<any>(), [files,setFiles]=useState<FileList>(), [weight,setWeight]=useState<File>(), [baseWeight,setBaseWeight]=useState<File>(), [baseModel,setBaseModel]=useState(''), [epochs,setEpochs]=useState(50), [imageSize,setImageSize]=useState(640), [job,setJob]=useState<any>(), [message,setMessage]=useState(''), [busy,setBusy]=useState(false)
  const load=async()=>{if(!cameraId)return;try{const [w,m,b]=await Promise.all([request(`/cameras/${cameraId}/training-workspace`),request(`/cameras/${cameraId}/yolo-models`),request('/yolo-base-models')]);setWorkspace(w);setModels(m);setBaseModels(b);if(!baseModel&&b.models?.[0])setBaseModel(b.models[0]);if(w.classes?.length)setClasses(w.classes.join('\n'))}catch(e){setMessage(e instanceof Error?e.message:'Could not load training workspace.')}}
  useEffect(()=>{load()},[cameraId])
  useEffect(()=>{if(!job?.task_id)return;const poll=()=>request(`/yolo-training-jobs/${job.task_id}`).then((next:any)=>{setJob(next);if(next.state==='SUCCESS')load()}).catch(e=>setMessage(e.message));poll();const timer=window.setInterval(poll,3000);return()=>window.clearInterval(timer)},[job?.task_id])
  const run=async(action:()=>Promise<any>)=>{setBusy(true);try{const data=await action();setMessage(data.message||data.status||'Completed.');await load()}catch(e){setMessage(e instanceof Error?e.message:'Operation failed.')}finally{setBusy(false)}}
  const saveClasses=()=>run(()=>request(`/cameras/${cameraId}/training-workspace/classes`,'PUT',{classes:classes.split(/[\n,]/).map(value=>value.trim()).filter(Boolean)}))
  const importAnnotations=()=>run(async()=>{if(!files?.length)throw new Error('Select one or more LabelMe JSON files.');let count=0;for(const file of Array.from(files)){await request(`/cameras/${cameraId}/training-workspace/annotations`,'POST',{annotation:JSON.parse(await file.text())});count++}return {message:`Imported ${count} LabelMe annotations.`}})
  const upload=()=>run(async()=>{if(!weight)throw new Error('Choose a .pt, .onnx, or .engine file.');const encoded=await weight.arrayBuffer();const bytes=new Uint8Array(encoded);let binary='';for(let i=0;i<bytes.length;i+=0x8000)binary+=String.fromCharCode(...bytes.subarray(i,i+0x8000));return request(`/cameras/${cameraId}/yolo-models/upload`,'POST',{filename:weight.name,content_base64:btoa(binary)})})
  const uploadBase=()=>run(async()=>{if(!baseWeight)throw new Error('Choose a base model weights file.');const bytes=new Uint8Array(await baseWeight.arrayBuffer());let binary='';for(let i=0;i<bytes.length;i+=0x8000)binary+=String.fromCharCode(...bytes.subarray(i,i+0x8000));const result=await request('/yolo-base-models/upload','POST',{filename:baseWeight.name,content_base64:btoa(binary)});setBaseModel(baseWeight.name);return result})
  const startTraining=()=>run(async()=>{const result=await request(`/cameras/${cameraId}/yolo-models/train`,'POST',{base_model:baseModel,epochs,image_size:imageSize});setJob({task_id:result.task_id,state:'PENDING',log:'Waiting for a worker to start the job…'});return result})
  const go=(id:string)=>{const step={classes:'1.',dataset:'2.',train:'3.',deploy:'4.'}[id];Array.from(document.querySelectorAll('h3')).find(node=>node.textContent?.startsWith(step||''))?.scrollIntoView({behavior:'smooth',block:'center'})}
  return <section className="space-y-5 rounded-xl border border-line bg-panel p-6">
    <div><h2 className="text-xl font-semibold">YOLO training & model registry</h2><p className="mt-1 text-sm text-slate-400">Training assets and deployed weights are isolated for {cameraName||`camera ${cameraId||''}`}. Active models run from <code>models/YOLO/camera_{cameraId}</code>.</p></div>
    <div className="grid gap-2 sm:grid-cols-4">{[['classes','1. Classes'],['dataset','2. Annotate'],['train','3. Train'],['deploy','4. Deploy']].map(([id,label])=><button key={id} onClick={()=>go(id)} className="rounded border border-line bg-ink p-3 text-left text-sm hover:border-accent hover:text-accent">{label}</button>)}</div>
    <div className="grid gap-5 lg:grid-cols-2"><div id="classes" className="rounded-lg border border-line bg-ink p-4"><h3 className="font-medium">1. Define LabelMe classes</h3><p className="mt-1 text-xs text-slate-400">One class per line. Use exactly these labels when drawing boxes or polygons in LabelMe.</p><textarea value={classes} onChange={e=>setClasses(e.target.value)} className="mt-3 h-28 w-full rounded border border-line bg-panel p-2 text-sm"/><div className="mt-3 flex gap-2"><button disabled={!cameraId||busy} onClick={saveClasses} className="rounded bg-accent px-3 py-2 text-sm font-semibold text-ink disabled:opacity-50">Save classes</button><button onClick={()=>go('dataset')} className="rounded border border-line px-3 py-2 text-sm">Next</button></div></div>
    <div className="rounded-lg border border-line bg-ink p-4"><h3 className="font-medium">2. Build training dataset</h3><p className="mt-1 text-xs text-slate-400">Prepare frames in LabelMe, annotate objects with your classes, then import the saved JSON files.</p><input multiple accept="application/json,.json" type="file" onChange={e=>setFiles(e.target.files||undefined)} className="mt-3 block w-full text-sm"/><div className="mt-3 flex flex-wrap gap-2"><button disabled={!cameraId||busy} onClick={importAnnotations} className="rounded border border-accent px-3 py-2 text-sm text-accent disabled:opacity-50">Import annotations</button><button disabled={!cameraId||busy} onClick={()=>run(()=>request(`/cameras/${cameraId}/training-workspace/export-yolo`,'POST'))} className="rounded bg-accent px-3 py-2 text-sm font-semibold text-ink disabled:opacity-50">Export YOLO dataset</button></div><p className="mt-3 text-xs text-slate-400">{workspace?.images||0} frames · {workspace?.annotations||0} annotations · exports a deterministic 80/20 train/val split and <code>data.yaml</code>.</p></div></div>
    <div className="rounded-lg border border-line bg-ink p-4"><h3 className="font-medium">3. Fine-tune from a base model</h3><p className="mt-1 text-xs text-slate-400">Upload a pretrained YOLO base model once, select it, and start training in the background using the exported dataset.</p><div className="mt-3 flex flex-wrap items-end gap-3"><label className="text-sm">Upload base model<input accept=".pt,.onnx,.engine" type="file" onChange={e=>setBaseWeight(e.target.files?.[0])} className="mt-1 block text-xs"/></label><button disabled={busy} onClick={uploadBase} className="rounded border border-accent px-3 py-2 text-sm text-accent disabled:opacity-50">Save base model</button><label className="text-sm">Base model<select value={baseModel} onChange={e=>setBaseModel(e.target.value)} className="mt-1 block rounded border border-line bg-panel p-2 text-sm">{baseModels?.models?.length?<>{baseModels.models.map((name:string)=><option key={name}>{name}</option>)}</>:<option value="">Upload a base model first</option>}</select></label><label className="text-sm">Epochs<input value={epochs} min="1" max="1000" type="number" onChange={e=>setEpochs(Number(e.target.value))} className="mt-1 block w-20 rounded border border-line bg-panel p-2 text-sm"/></label><label className="text-sm">Image size<input value={imageSize} min="128" step="32" type="number" onChange={e=>setImageSize(Number(e.target.value))} className="mt-1 block w-24 rounded border border-line bg-panel p-2 text-sm"/></label><button disabled={!cameraId||!baseModel||busy} onClick={startTraining} className="rounded bg-accent px-4 py-2 text-sm font-semibold text-ink disabled:opacity-50">Start training</button></div>{job&&<div className="mt-4"><p className="text-sm">Training status: <b className="text-accent">{job.state}</b> <span className="ml-2 text-xs text-slate-400">Job {job.task_id}</span></p><pre className="mt-2 max-h-72 overflow-auto rounded border border-line bg-black p-3 text-xs text-slate-300 whitespace-pre-wrap">{job.log}</pre></div>}</div>
    <div className="rounded-lg border border-line bg-ink p-4"><div className="flex flex-wrap items-end justify-between gap-3"><div><h3 className="font-medium">4. Camera model lifecycle</h3><p className="mt-1 text-xs text-slate-400">Upload weights or place them directly in the camera directory. Activating a model takes effect when that camera pipeline restarts.</p></div><label className="text-sm">Upload weights<input accept=".pt,.onnx,.engine" type="file" onChange={e=>setWeight(e.target.files?.[0])} className="mt-1 block text-xs"/></label><button disabled={!cameraId||busy} onClick={upload} className="rounded bg-accent px-3 py-2 text-sm font-semibold text-ink disabled:opacity-50">Upload</button></div>
      <div className="mt-4 grid gap-3 md:grid-cols-2"><div><p className="text-sm font-medium">Available weights</p>{models?.weights?.length?models.weights.map((model:any)=><div key={model.filename} className="mt-2 flex items-center justify-between gap-2 rounded border border-line p-2 text-xs"><span className="truncate">{model.filename}{models.active===model.filename&&<b className="ml-2 text-accent">ACTIVE</b>}</span><span className="flex gap-2"><button onClick={()=>run(()=>request(`/cameras/${cameraId}/yolo-models/activate`,'POST',{filename:model.filename}))} className="text-accent">Activate</button><button onClick={()=>run(()=>request(`/cameras/${cameraId}/yolo-models/archive`,'POST',{filename:model.filename}))} className="text-amber-300">Archive</button></span></div>):<p className="mt-2 text-xs text-slate-400">No weights yet.</p>}</div><div><p className="text-sm font-medium">Archived weights</p>{models?.archives?.length?models.archives.map((model:any)=><p key={model.filename} className="mt-2 rounded border border-line p-2 text-xs text-slate-400">{model.filename}</p>):<p className="mt-2 text-xs text-slate-400">No archived weights.</p>}</div></div></div>
    {message&&<p className="rounded-lg border border-line bg-ink p-3 text-sm text-slate-300">{message}</p>}
  </section>
}

function DetectionResultCard({cameraId,src}:{cameraId?:number;src?:string}) {
  const [model,setModel]=useState('Loading model…')
  useEffect(()=>{if(!cameraId)return;request(`/cameras/${cameraId}/yolo-models`).then(data=>setModel(data.inference_model||'default/yolov8n.pt')).catch(()=>setModel('Model unavailable'))},[cameraId])
  return <article className="overflow-hidden rounded-xl border border-line bg-panel"><div className="p-4 font-medium">Detection result</div>{src?<img className="aspect-video w-full object-cover" src={src}/>:<div className="grid aspect-video place-items-center text-slate-500">No asset yet</div>}<div className="border-t border-line px-4 py-3 text-xs text-slate-400"><span className="text-slate-500">YOLO model in use</span><br/><b className="break-all text-accent">{model}</b></div></article>
}

function CameraPipelinePanel({cameraId,cameraName}:{cameraId?:number;cameraName?:string}) {
  const defaults:CameraPipelineSettings={detection_threshold:.25,labelme_mask_enabled:true,labelme_mask_style:'normal',labelme_visualization_input:'labelme',segformer_enabled:true,segformer_input:'labelme',segformer_visualization_input:'segformer',segformer_mask_style:'normal',temporal_average_enabled:true,temporal_average_input:'segformer',temporal_average_visualization_input:'averaged',temporal_average_mask_style:'normal',temporal_average_frames:12,temporal_presence_ratio:.7,detection_input:'averaged',visualization_input:'results',tracking_enabled:true,tracking_overlap_threshold:.95,tracking_max_gap_seconds:75,tracking_box_presence_ratio:.05,ground_plane_image_points:[],ground_plane_world_points:[],night_start:'18:00',night_end:'06:00',night_gamma:.72,night_clahe_clip:2,auto_dark_luma_threshold:45}
  const [config,setConfig]=useState<CameraPipelineSettings>(defaults), [saved,setSaved]=useState(false), [error,setError]=useState('')
  useEffect(()=>{if(!cameraId)return;request(`/cameras/${cameraId}/pipeline-config`).then(data=>setConfig(data)).catch(e=>setError(e.message))},[cameraId])
  const save=async(event:React.FormEvent)=>{event.preventDefault();if(!cameraId)return;try{await request(`/cameras/${cameraId}/pipeline-config`,'PUT',config);setSaved(true);window.setTimeout(()=>setSaved(false),2500)}catch(e){setError(e instanceof Error?e.message:'Could not save camera pipeline.')}}
  const inputs=['raw','labelme','segformer','averaged'] as const
  const select=(label:string,value:string,onChange:(value:any)=>void,options:readonly string[]=inputs)=>
<label className="text-sm">{label}<select value={value} onChange={e=>onChange(e.target.value)} className="mt-1 block w-full rounded-lg border border-line bg-ink p-2">{options.map(option=>
<option key={option} value={option}>{option}</option>)}</select>
</label>
  if(!cameraId)return <section className="rounded-xl border border-line bg-panel p-6 text-slate-400">Select a camera to configure its pipeline.</section>
  return <form onSubmit={save} className="space-y-4 rounded-xl border border-line bg-panel p-5">
<div>
<h2 className="text-xl font-semibold">{cameraName ?? `Camera ${cameraId}`} pipeline</h2>
<p className="text-sm text-slate-400">Models always receive the raw frame for full context. Masks constrain accepted results and control the stage preview. Changes apply to the next captured frame.</p>
</div>{error&&<p className="text-sm text-rose-300">{error}</p>}<div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
<section className="rounded-lg border border-line bg-ink p-3">
<h3 className="font-medium">1. LabelMe mask</h3>
<label className="mt-2 flex items-center gap-2 text-sm">
<input type="checkbox" checked={config.labelme_mask_enabled} onChange={e=>setConfig({...config,labelme_mask_enabled:e.target.checked})}/>Use fixed parking-area mask</label>
{select('Input source','raw',()=>{},['raw'])}{select('Output style',config.labelme_mask_style,value=>setConfig({...config,labelme_mask_style:value as 'normal'|'inverted'}),['normal','inverted'])}{select('Visualization output',config.labelme_visualization_input,value=>setConfig({...config,labelme_visualization_input:value as 'raw'|'labelme'}),['raw','labelme'])}<p className="mt-2 text-xs text-slate-400">Normal colors the parking mask; inverted colors its surroundings.</p>
</section>
<section className="rounded-lg border border-line bg-ink p-3">
<h3 className="font-medium">2. SegFormer</h3>
<label className="mt-2 flex items-center gap-2 text-sm">
<input type="checkbox" checked={config.segformer_enabled} onChange={e=>setConfig({...config,segformer_enabled:e.target.checked})}/>Enable segmentation</label><p className="mt-2 text-xs text-slate-400">Inference source: raw camera frame. When LabelMe is enabled, its region restricts the segmentation result after inference.</p>{select('Output style',config.segformer_mask_style,value=>setConfig({...config,segformer_mask_style:value as 'normal'|'inverted'}),['normal','inverted'])}{select('Visualization output',config.segformer_visualization_input,value=>setConfig({...config,segformer_visualization_input:value as 'raw'|'labelme'|'segformer'}),['raw','labelme','segformer'])}<div className="mt-2 grid grid-cols-2 gap-2"><label className="text-xs">Night starts<input type="time" value={config.night_start} onChange={e=>setConfig({...config,night_start:e.target.value})} className="mt-1 block w-full rounded border border-line bg-panel p-1"/></label><label className="text-xs">Night ends<input type="time" value={config.night_end} onChange={e=>setConfig({...config,night_end:e.target.value})} className="mt-1 block w-full rounded border border-line bg-panel p-1"/></label></div><p className="mt-2 text-xs text-slate-400">Night enhancement uses the configured range and dark-frame luma fallback.</p></section>
<section className="rounded-lg border border-line bg-ink p-3">
<h3 className="font-medium">3. Average frames</h3>
<label className="mt-2 flex items-center gap-2 text-sm">
<input type="checkbox" checked={config.temporal_average_enabled} onChange={e=>setConfig({...config,temporal_average_enabled:e.target.checked})}/>Keep persistent pixels</label>
{select('Input source',config.temporal_average_input,value=>setConfig({...config,temporal_average_input:value}),['raw','labelme','segformer'])}
{select('Output style',config.temporal_average_mask_style,value=>setConfig({...config,temporal_average_mask_style:value as 'normal'|'inverted'}),['normal','inverted'])}
{select('Visualization output',config.temporal_average_visualization_input,value=>setConfig({...config,temporal_average_visualization_input:value as 'raw'|'labelme'|'segformer'|'averaged'}),['raw','labelme','segformer','averaged'])}
<label className="mt-2 block text-sm">Frames<input type="number" min="2" max="200" value={config.temporal_average_frames} onChange={e=>setConfig({...config,temporal_average_frames:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-ink p-2"/>
</label>
<label className="mt-2 block text-sm">Presence ratio<input type="number" min=".05" max="1" step=".05" value={config.temporal_presence_ratio} onChange={e=>setConfig({...config,temporal_presence_ratio:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-ink p-2"/>
</label>
</section>
<section className="rounded-lg border border-line bg-ink p-3">
<h3 className="font-medium">4. Detection & results</h3>{select('Detection acceptance mask',config.detection_input,value=>setConfig({...config,detection_input:value}),['raw','segformer','averaged'])}<p className="mt-2 text-xs text-slate-400">YOLO always receives the raw camera frame. Only boxes whose ground point falls inside this binary mask are shown and tracked.</p>{select('Visualization output',config.visualization_input,value=>setConfig({...config,visualization_input:value as CameraPipelineSettings['visualization_input']}),['raw','labelme','segformer','averaged','results'])}<label className="mt-2 block text-sm">Confidence<input type="number" min=".1" max="1" step=".05" value={config.detection_threshold} onChange={e=>setConfig({...config,detection_threshold:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-ink p-2"/>
</label>
</section>
<section className="rounded-lg border border-line bg-ink p-3">
<h3 className="font-medium">5. Tracking</h3><label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={config.tracking_enabled} onChange={e=>setConfig({...config,tracking_enabled:e.target.checked})}/>Recheck prior boxes when YOLO misses a frame</label>
<label className="mt-2 block text-sm">Same-visit overlap<input type="number" min=".05" max="1" step=".05" value={config.tracking_overlap_threshold} onChange={e=>setConfig({...config,tracking_overlap_threshold:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-panel p-2"/></label>
<label className="mt-2 block text-sm">Box vehicle-pixel ratio<input type="number" min="0" max="1" step=".01" value={config.tracking_box_presence_ratio} onChange={e=>setConfig({...config,tracking_box_presence_ratio:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-panel p-2"/></label>
<label className="mt-2 block text-sm">Maximum gap (seconds)<input type="number" min="1" max="600" value={config.tracking_max_gap_seconds} onChange={e=>setConfig({...config,tracking_max_gap_seconds:Number(e.target.value)})} className="mt-1 block w-full rounded-lg border border-line bg-panel p-2"/></label>
<p className="mt-2 text-xs text-slate-400">At 95%, a new YOLO box is the same visit only when its IoU with the existing box is at least 0.95. Between detections, foreground pixels must occupy the configured share of the old box and match the saved vehicle’s colour and texture.</p>
</section>
</div>
<details className="rounded-lg border border-line bg-ink p-3"><summary className="cursor-pointer font-medium">5. Ground-plane calibration (meters)</summary><p className="mt-2 text-xs text-slate-400">Enter matching points in the same order. Image points are pixels [x,y]; world points are ground coordinates [x,y] in meters. Use at least four points around the parking area.</p><div className="mt-3 grid gap-3 md:grid-cols-2"><label className="text-sm">Image points<textarea value={JSON.stringify(config.ground_plane_image_points)} onChange={e=>{try{setConfig({...config,ground_plane_image_points:JSON.parse(e.target.value)})}catch{}}} className="mt-1 block h-24 w-full rounded border border-line bg-panel p-2 font-mono text-xs" placeholder="[[120,300],[900,280],[1020,700],[80,720]]"/></label><label className="text-sm">World points (m)<textarea value={JSON.stringify(config.ground_plane_world_points)} onChange={e=>{try{setConfig({...config,ground_plane_world_points:JSON.parse(e.target.value)})}catch{}}} className="mt-1 block h-24 w-full rounded border border-line bg-panel p-2 font-mono text-xs" placeholder="[[0,0],[20,0],[20,12],[0,12]]"/></label></div></details>
<button className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink">{saved?'Saved':'Save camera pipeline'}</button>
</form>
}

function PipelineTimeline({states,scrapeInterval}:{states:TimedPipelineState[];scrapeInterval:number}) {
  const [grouping,setGrouping]=useState<'frame'|'minute'|'hour'>('frame'), [start,setStart]=useState(''), [end,setEnd]=useState(''), [frameStart,setFrameStart]=useState(0), [frameEnd,setFrameEnd]=useState(0), [visibleBars,setVisibleBars]=useState(40), [metricTab,setMetricTab]=useState<'occupancy'|'average'|'detections'>('occupancy')
  const rangeDrag=useRef<{x:number;start:number;end:number}|null>(null)
  useEffect(()=>{setFrameStart(0);setFrameEnd(Math.max(0,states.length-1))},[states.length])
  const selectedStates=states.slice(frameStart,frameEnd+1)
  const grouped=useMemo(()=>{const filtered=selectedStates.filter(state=>{const time=state.timestamp?new Date(state.timestamp).getTime():0;return (!start||time>=new Date(start).getTime())&&(!end||time<=new Date(end).getTime())});const buckets=new Map<string,TimedPipelineState[]>();filtered.forEach((state,index)=>{const date=state.timestamp?new Date(state.timestamp):null;const key=grouping==='frame'?String(index):grouping==='minute'&&date?date.toISOString().slice(0,16):grouping==='hour'&&date?date.toISOString().slice(0,13):String(index);buckets.set(key,[...(buckets.get(key)||[]),state])});return [...buckets.entries()].map(([key,items])=>({key,occupancy:items.reduce((sum,item)=>sum+(item.occupancy?.rate??0),0)/items.length,average:items.reduce((sum,item)=>sum+(item.average_mask?.frame_ratio??0),0)/items.length,detections:items.reduce((sum,item)=>sum+(item.detection?.vehicle_count??0),0)/items.length}))},[selectedStates,grouping,start,end])
  const maxDetections=Math.max(1,...grouped.map(item=>item.detections))
  const metric={occupancy:{label:'Occupancy',color:'bg-amber-400',value:(item:typeof grouped[number])=>item.occupancy,format:(value:number)=>`${(value*100).toFixed(1)}%`,scale:1},average:{label:'Average mask',color:'bg-accent',value:(item:typeof grouped[number])=>item.average,format:(value:number)=>`${(value*100).toFixed(1)}%`,scale:1},detections:{label:'Detections',color:'bg-sky-400',value:(item:typeof grouped[number])=>item.detections,format:(value:number)=>value.toFixed(1),scale:maxDetections}}[metricTab]
  return <div className="mt-6 rounded-xl border border-line bg-panel p-5">
<div className="flex flex-wrap items-end justify-between gap-3">
<div>
<h3 className="font-medium">Pipeline metrics over time</h3>
<p className="text-sm text-slate-400">Scrape interval: {scrapeInterval}s · {states.length} recorded frames</p>
</div>
<label className="text-xs text-slate-400">Start<input type="datetime-local" value={start} onChange={e=>setStart(e.target.value)} className="mt-1 block rounded border border-line bg-ink p-2"/>
</label>
<label className="text-xs text-slate-400">End<input type="datetime-local" value={end} onChange={e=>setEnd(e.target.value)} className="mt-1 block rounded border border-line bg-ink p-2"/>
</label>
<select value={grouping} onChange={e=>setGrouping(e.target.value as 'frame'|'minute'|'hour')} className="rounded border border-line bg-ink p-2 text-sm">
<option value="frame">Per frame</option>
<option value="minute">Per minute</option>
<option value="hour">Per hour</option>
</select>
<label className="text-xs text-slate-400">Visible bars<input type="number" min="5" max="200" value={visibleBars} onChange={e=>setVisibleBars(Math.max(5,Number(e.target.value)))} className="mt-1 block w-20 rounded border border-line bg-ink p-2"/></label>
</div>{states.length>1&&<div className="mt-4 rounded-lg border border-line bg-ink p-3">
<div className="mb-2 flex justify-between gap-3 text-xs text-slate-400">
<span title={states[frameStart]?.timestamp}>Frame {frameStart+1}: {states[frameStart]?.timestamp&&new Date(states[frameStart].timestamp!).toLocaleString()}</span>
<span title={states[frameEnd]?.timestamp}>Frame {frameEnd+1}: {states[frameEnd]?.timestamp&&new Date(states[frameEnd].timestamp!).toLocaleString()}</span>
</div>
<div className="relative h-6 rounded bg-slate-700">
<div title="Drag the selected frame range" className="absolute top-1 h-4 cursor-ew-resize rounded bg-accent/50" style={{left:`${frameStart/Math.max(1,states.length-1)*100}%`,width:`${Math.max(1,(frameEnd-frameStart)/Math.max(1,states.length-1)*100)}%`}} onPointerDown={e=>{rangeDrag.current={x:e.clientX,start:frameStart,end:frameEnd};e.currentTarget.setPointerCapture(e.pointerId)}} onPointerMove={e=>{const drag=rangeDrag.current;if(!drag)return;const delta=Math.round((e.clientX-drag.x)/e.currentTarget.parentElement!.getBoundingClientRect().width*(states.length-1));const width=drag.end-drag.start;const nextStart=Math.min(Math.max(0,drag.start+delta),states.length-1-width);setFrameStart(nextStart);setFrameEnd(nextStart+width)}} onPointerUp={()=>{rangeDrag.current=null}}/>
<input aria-label="Timeline range start" className="pointer-events-none absolute inset-0 z-10 h-6 w-full cursor-ew-resize appearance-none bg-transparent accent-[#44d7b6] [&::-webkit-slider-thumb]:pointer-events-auto" type="range" min="0" max={frameEnd} value={frameStart} onChange={e=>setFrameStart(Number(e.target.value))}/>
<input aria-label="Timeline range end" className="pointer-events-none absolute inset-0 z-10 h-6 w-full cursor-ew-resize appearance-none bg-transparent accent-[#44d7b6] [&::-webkit-slider-thumb]:pointer-events-auto" type="range" min={frameStart} max={states.length-1} value={frameEnd} onChange={e=>setFrameEnd(Number(e.target.value))}/>
</div>
<p className="mt-1 text-xs text-slate-500">Drag either handle to resize, or drag the highlighted range to move the whole collection ({selectedStates.length} frames).</p>
</div>}{grouped.length?<><div className="mt-5 flex gap-2 border-b border-line">{(['occupancy','average','detections'] as const).map(tab=><button key={tab} onClick={()=>setMetricTab(tab)} className={`px-3 py-2 text-sm capitalize ${metricTab===tab?'border-b-2 border-accent text-accent':'text-slate-400'}`}>{tab==='average'?'Average mask':tab}</button>)}</div><div className="mt-4 overflow-x-auto"><div style={{minWidth:`${Math.max(100,grouped.length/visibleBars*100)}%`}}><p className="mb-2 text-xs text-slate-400">{metric.label}</p><div className="flex h-56 items-end gap-px">{grouped.map((item,index)=>{const value=metric.value(item);return <div key={index} title={`${item.key}\n${metric.label}: ${metric.format(value)}`} className={`min-w-1 flex-1 ${metric.color}`} style={{height:`${Math.max(2,value/metric.scale*100)}%`}}/>})}</div></div></div></>:<p className="mt-4 text-sm text-slate-400">No frames fall within this time range.</p>}</div>
}

function OccupancyLineChart({frames}:{frames:Frame[]}) {
  const history=frames.slice(-100)
  const points=(rate:(frame:Frame)=>number|null|undefined)=>history.map((frame,index)=>({x:history.length>1?index/(history.length-1)*100:50,y:rate(frame),timestamp:frame.timestamp})).filter((point):point is {x:number;y:number;timestamp:string}=>point.y != null).map(point=>`${point.x.toFixed(2)},${(100-point.y*100).toFixed(2)}`).join(' ')
  const pixelPoints=points(frame=>frame.occupancy?.rate)
  const groundPoints=points(frame=>frame.occupancy?.height_adjusted?.rate)
  return <section className="mt-5 rounded-xl border border-line bg-panel p-5">
    <div className="flex flex-wrap items-end justify-between gap-3"><div><h2 className="font-semibold">Occupancy over time</h2><p className="text-sm text-slate-400">Each point is a processed frame; both lines use the same 0-100% scale.</p></div><div className="flex gap-4 text-xs"><span className="flex items-center gap-2"><i className="h-0.5 w-5 bg-amber-400"/>Pixel occupancy</span><span className="flex items-center gap-2"><i className="h-0.5 w-5 bg-accent"/>Ground-truth occupancy</span></div></div>
    {history.length?<div className="mt-4"><svg viewBox="0 0 100 100" preserveAspectRatio="none" className="h-64 w-full overflow-visible rounded bg-ink" role="img" aria-label="Pixel and ground-truth occupancy line chart"><line x1="0" y1="0" x2="100" y2="0" stroke="#334155" strokeWidth="0.4"/><line x1="0" y1="50" x2="100" y2="50" stroke="#334155" strokeWidth="0.4"/><line x1="0" y1="100" x2="100" y2="100" stroke="#334155" strokeWidth="0.4"/>{pixelPoints&&<polyline points={pixelPoints} fill="none" stroke="#fbbf24" strokeWidth="1.3" vectorEffect="non-scaling-stroke"/>}{groundPoints&&<polyline points={groundPoints} fill="none" stroke="#44d7b6" strokeWidth="1.3" vectorEffect="non-scaling-stroke"/>}</svg><div className="mt-1 flex justify-between text-xs text-slate-500"><span>100%</span><span>50%</span><span>0%</span></div>{!groundPoints&&<p className="mt-2 text-xs text-amber-300">Ground-truth points will appear after a newly processed calibrated frame is available.</p>}</div>:<p className="mt-4 text-sm text-slate-400">No occupancy frames are available yet.</p>}
  </section>
}

function Visualizations({frames,api,cameraId}:{frames:Frame[];api:string;cameraId?:number}) {
  const [index,setIndex]=useState(Math.max(0,frames.length-1)), [data,setData]=useState<any>(), [selected,setSelected]=useState(''), [view,setView]=useState<'interactive'|'3d'>('interactive'), [calibration,setCalibration]=useState<any>()
  const canvas=useRef<HTMLCanvasElement>(null); const frame=frames[index]
  useEffect(()=>setIndex(Math.max(0,frames.length-1)),[frames.length])
  useEffect(()=>{setSelected('');if(!frame?.visualization){setData(undefined);return}fetch(`${api}${frame.visualization}`).then(response=>response.json()).then(setData).catch(()=>setData(undefined))},[frame,api])
  useEffect(()=>{if(!cameraId)return;request(`/cameras/${cameraId}/pipeline-config`).then(setCalibration).catch(()=>setCalibration(undefined))},[cameraId])
  useEffect(()=>{if(!canvas.current||!frame?.raw||!data)return;const image=new Image();image.onload=()=>{const ctx=canvas.current!.getContext('2d')!;canvas.current!.width=image.naturalWidth;canvas.current!.height=image.naturalHeight;ctx.drawImage(image,0,0);Object.entries(data.stages||{}).forEach(([name,stage]:any)=>drawStageOverlay(ctx,canvas.current!.width,canvas.current!.height,stage,name,true))};image.src=`${api}${frame.raw}`},[frame,data,api])
  const click=(event:React.MouseEvent<HTMLCanvasElement>)=>{if(!canvas.current||!data)return;const bounds=canvas.current.getBoundingClientRect(),x=(event.clientX-bounds.left)*canvas.current.width/bounds.width,y=(event.clientY-bounds.top)*canvas.current.height/bounds.height;for(const [name,stage] of Object.entries(data.stages||{}) as any){for(const item of stage.polygons||[]){const points=item.points||[];let inside=false;for(let i=0,j=points.length-1;i<points.length;j=i++){const [xi,yi]=points[i],[xj,yj]=points[j];if((yi>y)!==(yj>y)&&x<(xj-xi)*(y-yi)/(yj-yi)+xi)inside=!inside}if(inside){setSelected(`${name}: ${item.class||'mask region'} · ${points.length} points`);return}}}setSelected('No visualization polygon at this point.')}
  if(!frame)return <div className="rounded-xl border border-line p-10 text-center text-slate-400">No frames available.</div>
  const calibrated=calibration?.ground_plane_image_points?.length>=4&&calibration?.ground_plane_world_points?.length>=4
  return <><section className="rounded-xl border border-line bg-panel p-5"><div className="flex gap-2 border-b border-line"><button onClick={()=>setView('interactive')} className={`px-3 py-2 text-sm ${view==='interactive'?'border-b-2 border-accent text-accent':'text-slate-400'}`}>Interactive polygons</button><button onClick={()=>setView('3d')} className={`px-3 py-2 text-sm ${view==='3d'?'border-b-2 border-accent text-accent':'text-slate-400'}`}>3D ground plane</button></div>{view==='interactive'?<><h2 className="mt-4 text-xl font-semibold">Interactive visualizations</h2><p className="mt-1 text-sm text-slate-400">Click a colored polygon to inspect its stage and shape.</p>{data?<canvas ref={canvas} onClick={click} className="mt-4 max-h-[70vh] w-full cursor-crosshair rounded bg-ink object-contain"/>:<p className="mt-4 text-sm text-slate-400">This frame predates visualization JSON. Wait for a newly processed frame.</p>}</>:<div className="mt-4 rounded-lg border border-line bg-ink p-6"><h2 className="text-xl font-semibold">3D ground-plane view</h2>{calibrated?<><p className="mt-2 text-sm text-slate-300">Calibration is ready: {calibration.ground_plane_image_points.length} image-to-meter point pairs are configured for this camera.</p><p className="mt-4 text-sm text-slate-400">The calibrated polygon projection will appear here for newly generated visualization frames.</p></>:<p className="mt-2 text-sm text-amber-300">Calibration required. Add at least four matching image and world-meter points in Vision → Ground-plane calibration, then save the camera pipeline.</p>}</div>}<div className="mt-3 flex flex-wrap justify-between gap-3 text-sm"><span>{selected}</span><span>{index+1}/{frames.length}</span></div><input className="mt-3 w-full accent-[#44d7b6]" type="range" min="0" max={frames.length-1} value={index} onChange={e=>setIndex(Number(e.target.value))}/></section><OccupancyLineChart frames={frames}/></>
}

function App() {
  const [authenticated,setAuthenticated]=useState(!!localStorage.getItem('mobility_token')), [cameras,setCameras]=useState<CameraItem[]>([]), [selected,setSelected]=useState<number|undefined>(), [frames,setFrames]=useState<Frame[]>([]), [summary,setSummary]=useState<Summary>(), [visits,setVisits]=useState<Visit[]>([]), [tab,setTab]=useState<'overview'|'vision'|'performance'|'inspection'|'labelme'|'training'|'visualizations'>('overview'), [chosen,setChosen]=useState<number[]>([]), [error,setError]=useState(''), [add,setAdd]=useState(false), [settings,setSettings]=useState<PipelineSettings>({max_concurrent_cameras:4}), [settingsSaved,setSettingsSaved]=useState(false)
  const [pipelineState,setPipelineState]=useState<PipelineState>(), [activePipelineConfig,setActivePipelineConfig]=useState<CameraPipelineSettings>(), [heatmap,setHeatmap]=useState<string>()
  const [pipelineStates,setPipelineStates]=useState<TimedPipelineState[]>([]), [scrapeInterval,setScrapeInterval]=useState(60)
  const active = cameras.filter(c=>c.status==='active').length
  const selectedCamera=cameras.find(c=>c.id===selected); const latest=frames.at(-1)
  const asset=(path?:string)=>path ? `${API}${path}` : undefined
  const load = async () => { try { const data=await request('/cameras/stats'); setCameras(data); if (!selected && data[0]) setSelected(data[0].id) } catch(e) { setError(e instanceof Error?e.message:'Failed to load fleet.') } }
  useEffect(()=>{ if(authenticated) load() },[authenticated])
  useEffect(()=>{ if(authenticated) request('/config').then(setSettings).catch(e=>setError(e.message)) },[authenticated])
  useEffect(()=>{
    if(!selected) return
    const refreshAnalytics = () => request(`/cameras/${selected}/analytics`)
      .then(data=>{ setFrames(data.frames); setSummary(data.summary); setVisits(data.visits || []); setPipelineState(data.pipeline_state); setPipelineStates(data.pipeline_states || []); setScrapeInterval(data.scrape_interval_seconds || 60) })
      .catch(e=>setError(e.message))
    refreshAnalytics()
    const timer = window.setInterval(refreshAnalytics, 10_000)
    return () => window.clearInterval(timer)
  },[selected])
  useEffect(()=>{if(selected)request(`/cameras/${selected}/pipeline-config`).then(setActivePipelineConfig).catch(()=>setActivePipelineConfig(undefined))},[selected,latest?.id])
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
  const addCamera=async(event:React.FormEvent<HTMLFormElement>)=>{event.preventDefault(); const data=new FormData(event.currentTarget); try{await request('/cameras/','POST',{name:data.get('name'),url:data.get('url'),city:data.get('city'),country:data.get('country'),postal_code:data.get('postal_code')});setAdd(false);load()}catch(e){setError(e instanceof Error?e.message:'Could not create camera')}}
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
<nav className="mb-6 flex flex-wrap gap-2 border-b border-line">{(['overview','vision','labelme','training','inspection','visualizations','performance'] as const).map(item=>
<button key={item} onClick={()=>setTab(item)} className={`px-4 py-3 capitalize ${tab===item?'border-b-2 border-accent text-accent':'text-slate-400'}`}>{item}</button>)}</nav>{error&&<div className="mb-4 rounded-lg border border-rose-900 bg-rose-950/30 p-3 text-sm text-rose-300">{error}</div>}
    {tab==='labelme' && <LabelMeWorkspace cameraId={selected}/>} 
    {tab==='training' && <YoloTrainingWorkspace cameraId={selected} cameraName={selectedCamera?.name}/>}
    {tab==='visualizations' && <Visualizations frames={frames} api={API} cameraId={selected}/>}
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
<th>Location</th>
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
<p className="text-xs text-slate-600">ID: {camera.camera_uid}</p>
</td>
<td className="text-slate-300"><div>{camera.city || '—'}, {camera.country || '—'}</div><p className="text-xs text-slate-500">{camera.postal_code || '—'}</p></td>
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
<CameraPipelinePanel cameraId={selected} cameraName={selectedCamera?.name}/>
<div className="mt-5 grid gap-4 lg:grid-cols-3 xl:grid-cols-6">{([['Raw frame',[]],['LabelMe mask',['labelme']],['SegFormer mask',['segformer']],['Final averaged mask',['averaged']],['Detection',['detections']],['Tracking',['tracking']]] as [string,string[]][]).filter(([,stages])=>stages[0]!=='labelme'||activePipelineConfig?.labelme_mask_enabled!==false).filter(([,stages])=>stages[0]!=='segformer'||activePipelineConfig?.segformer_enabled!==false).filter(([,stages])=>stages[0]!=='averaged'||activePipelineConfig?.temporal_average_enabled!==false).map(([label,stages])=>
<article key={label} onClick={()=>label==='SegFormer mask'&&latest.segmentation_heatmap&&setHeatmap(latest.segmentation_heatmap)} className={`overflow-hidden rounded-xl border border-line bg-panel ${label==='SegFormer mask'&&latest.segmentation_heatmap?'cursor-pointer hover:border-accent':''}`}><div className="p-4 font-medium">{label}{label==='SegFormer mask'&&latest.segmentation_heatmap&&<span className="ml-2 text-xs font-normal text-accent">Open model heatmap</span>}</div><StageOverlay frame={latest} api={API} stages={stages}/></article>)}</div>
{heatmap&&<div onClick={()=>setHeatmap(undefined)} className="fixed inset-0 z-50 grid place-items-center bg-black/80 p-6"><section onClick={event=>event.stopPropagation()} className="w-full max-w-5xl rounded-xl border border-line bg-panel p-5"><div className="mb-3 flex items-center justify-between"><div><h2 className="text-xl font-semibold">Segmentation convolution heatmap</h2><p className="text-sm text-slate-400">Final Mask2Former convolution activation, overlaid on the raw frame.</p></div><button onClick={()=>setHeatmap(undefined)} className="rounded border border-line px-3 py-1">Close</button></div><img src={`${API}${heatmap}`} className="max-h-[75vh] w-full object-contain"/></section></div>}
<p className="mt-4 text-sm text-slate-400">Latest frame: {new Date(latest.timestamp).toLocaleString()} · {latest.vehicle_count} detections</p>
<div className="mt-3"><OccupancyRates occupancy={latest.occupancy}/></div>
</>:<>
<CameraPipelinePanel cameraId={selected} cameraName={selectedCamera?.name}/>
<div className="mt-5 rounded-xl border border-line p-10 text-center text-slate-400">No saved frames are available for {selectedCamera?.name ?? 'this camera'}.</div>
</>}</section>}
    {tab==='performance' && <section>
<h2 className="mb-1 text-xl font-semibold">Model performance</h2>
<p className="mb-6 text-sm text-slate-400">Inference quality metrics computed from the selected camera’s tracking registry.</p>
<div className="grid gap-4 md:grid-cols-3">
<Metric label="Average detection confidence" value={summary ? `${(summary.avg_confidence*100).toFixed(1)}%`:'—'} icon={<ShieldCheck size={18}/>}/>
<Metric label="Total detections" value={summary?.detections ?? '—'} icon={<Check size={18}/>}/>
<Metric label="Frames evaluated" value={summary?.frame_count ?? '—'} icon={<Eye size={18}/>}/>
</div>
<div className="mt-6 rounded-xl border border-line bg-panel p-5">
<h3 className="font-medium">Latest pipeline state</h3>{pipelineState?<div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
<Metric label="Pixel occupancy" value={pipelineState.occupancy?.rate != null?`${(pipelineState.occupancy.rate*100).toFixed(1)}%`:'—'} icon={<Activity size={18}/>}/>
<Metric label="Ground-truth occupancy" value={pipelineState.occupancy?.height_adjusted?.rate != null?`${(pipelineState.occupancy.height_adjusted.rate*100).toFixed(1)}%`:'—'} icon={<Activity size={18}/>}/>
<Metric label="Parking pixels" value={pipelineState.occupancy?.parking_pixels ?? '—'} icon={<Eye size={18}/>}/>
<Metric label="Average-mask pixels" value={pipelineState.average_mask?.pixels ?? '—'} icon={<Check size={18}/>}/>
<Metric label="Detection input" value={pipelineState.detection?.input ?? '—'} icon={<ShieldCheck size={18}/>}/>
</div>:<p className="mt-2 text-sm text-slate-400">No pipeline state has been recorded yet. It is saved after the next frame is processed.</p>} {pipelineState?.average_mask&&<p className="mt-4 text-sm text-slate-400">Average mask: {pipelineState.average_mask.input} · {(pipelineState.average_mask.frame_ratio*100).toFixed(1)}% of frame · {pipelineState.average_mask.window_frames} frames at {(pipelineState.average_mask.presence_ratio*100).toFixed(0)}% presence. Detection: {pipelineState.detection?.vehicle_count ?? 0} vehicles, {pipelineState.detection?.persistent_vehicle_count ?? 0} persistent, average confidence {((pipelineState.detection?.average_confidence ?? 0)*100).toFixed(1)}%.</p>}</div>
<PipelineTimeline states={pipelineStates} scrapeInterval={scrapeInterval}/>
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
<div className="mb-4 grid gap-3 sm:grid-cols-2">
<input name="city" required placeholder="City" className="w-full rounded-lg border border-line bg-ink p-3"/>
<input name="country" required placeholder="Country" className="w-full rounded-lg border border-line bg-ink p-3"/>
</div>
<input name="postal_code" required placeholder="Postal code" className="mb-4 w-full rounded-lg border border-line bg-ink p-3"/>
<div className="flex justify-end gap-2">
<button type="button" onClick={()=>setAdd(false)} className="rounded-lg px-4 py-2">Cancel</button>
<button className="rounded-lg bg-accent px-4 py-2 font-semibold text-ink">Deploy</button>
</div>
</form>
</div>}</div>
}
export default App
