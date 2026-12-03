import React, {useEffect, useRef, useState} from 'react';
import {request, useResource} from './api';

export function Resource({state, children}) {
  if (state.error) return <div className="panel" role="alert"><p>{state.error}</p><button className="btn btn-outline-dark" onClick={state.retry}>Retry</button></div>;
  if (!state.data) return <p role="status"><span className="spinner-border spinner-border-sm me-2"/>Loading research data…</p>;
  return children(state.data);
}

function Result({result}) {
  return <section className="panel" aria-label="Educational research report"><h2>Research report</h2>
    <p className="lead">{result.class === 'opacity' ? 'Model flagged opacity' : 'Model classified the sample as opacity-negative'}</p>
    <dl className="facts">{Object.entries({'Opacity score':result.score.toFixed(4), 'Operating threshold':result.threshold.toFixed(4),
      'Inference time':Math.round(result.inference_ms)+' ms', 'Model version':result.model_version}).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <div className="panels">{[['original','Original radiograph'],['heatmap','Grad-CAM heatmap'],['overlay','Grad-CAM overlay']].map(([k,title])=>
      <figure key={k}><img src={result[k]} alt={title+' for '+result.sample_id}/><figcaption>{title}</figcaption></figure>)}</div>
    {result.explanation_status==='no_positive_evidence' && <p>The explanation produced a flat map.</p>}
    <p>{result.uncertainty} Grad-CAM highlights regions that influenced this prediction. It cannot confirm the location of pneumonia.</p><small>{result.notice}</small></section>;
}

export function Workspace({gallery, initial}) {
  const state = useResource('samples');
  const [selected,setSelected] = useState(initial || '');
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const [result,setResult] = useState(null);
  const pending = useRef(null);
  useEffect(()=>()=>pending.current?.abort(),[]);
  async function predict() {
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true); setResult(null); setError('');
    try {
      const next = await request('predict',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({sample_id:selected}),signal:controller.signal});
      if (next.sample_id !== selected) throw new Error('The response belongs to another sample.');
      setResult(next);
    } catch (e) { if (!controller.signal.aborted) setError(e.message); }
    finally { if (!controller.signal.aborted) setBusy(false); }
  }
  return <Resource state={state}>{({samples})=>{
    if (!samples.length) return <section className="panel empty"><h2>Sample review is pending</h2><p>The public gallery has no approved radiographs yet. Predictions will be available once reviewed samples are published.</p><a href="#performance">Explore measured model performance →</a></section>;
    if (gallery) return <div className="panels">{samples.map(s=><article className="panel" key={s.sample_id}><img src={s.preview} alt={'Reviewed sample '+s.sample_id}/><h2>{s.sample_id}</h2><p>{s.attribution} · {s.modifications}</p><a href={'#prediction/'+encodeURIComponent(s.sample_id)}>Open sample →</a></article>)}</div>;
    const sample=samples.find(s=>s.sample_id===selected);
    return <><section className="panel"><label htmlFor="sample">Approved research sample</label>
      <select id="sample" className="form-select my-3" value={sample ? selected : ''} disabled={busy} onChange={e=>{setSelected(e.target.value);setResult(null);setError('');}}>
      <option value="">Select a sample</option>{samples.map(s=><option key={s.sample_id}>{s.sample_id}</option>)}</select>
      {selected && !sample && <p role="alert">This sample is unavailable or unapproved.</p>}
      {sample && <figure><img className="preview" src={sample.preview} alt={'Selected X-ray '+selected}/><figcaption>{sample.attribution} · {sample.modifications}</figcaption></figure>}
      <button className="btn btn-primary" disabled={!sample || busy} onClick={predict}>{busy ? 'Analyzing sample…' : 'Analyze sample'}</button>
      <span role="status" className="ms-2">{busy && 'Calculating score and Grad-CAM.'}</span>
      {error && <p className="mt-3" role="alert">{error}</p>}</section>{result && <Result result={result}/>}</>;
  }}</Resource>;
}
