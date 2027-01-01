import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Upload, Camera, ArrowRight, ArrowLeft, X, ShieldCheck, LoaderCircle } from 'lucide-react';
import CameraCapture from '../CameraCapture';
import SkinToneSelector from '../SkinToneSelector';
import { useProfile } from '../state/ProfileContext';
import { analyzePhoto, confirmProfile, getModelStatus } from '../services/api';
import { PageHeading, ErrorState, Button, StepIndicator } from '../components/UI';

export default function Analysis() {
  const { result: confirmed, confirm } = useProfile();
  const navigate=useNavigate();
  const [step,setStep]=useState(1),[image,setImage]=useState(null),[preview,setPreview]=useState(''),[camera,setCamera]=useState(false);
  const [mode,setMode]=useState('manual'),[mst,setMst]=useState(confirmed?.skin_profile.skin_tone.replace('MST-','')||''),[undertone,setUndertone]=useState('unknown');
  const [visualize,setVisualize]=useState(false),[regions,setRegions]=useState(false),[proposal,setProposal]=useState(null),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const [status,setStatus]=useState(null),[statusError,setStatusError]=useState(''),[statusRetry,setStatusRetry]=useState(0);
  const request=useRef(null),input=useRef(null),heading=useRef(null);
  useEffect(()=>{const controller=new AbortController();let timer;let attempts=0;async function check(){try{const data=await getModelStatus(controller.signal);if(controller.signal.aborted)return;setStatus(data);setStatusError('');if(data.experimental_model?.reason?.includes('busy')&&attempts++<4)timer=setTimeout(check,1500);}catch(e){if(!controller.signal.aborted)setStatusError(e.message);}}check();return()=>{controller.abort();clearTimeout(timer);};},[statusRetry]);
  useEffect(()=>()=>request.current?.abort(),[]);
  useEffect(()=>()=>{if(preview)URL.revokeObjectURL(preview);},[preview]);
  useEffect(()=>{heading.current?.focus({preventScroll:true});heading.current?.scrollIntoView({block:'nearest'});},[step]);
  function select(file){if(busy)return;setCamera(false);setError('');setProposal(null);setRegions(false);setVisualize(false);
    if(!file){setImage(null);setPreview('');setStep(1);return;}
    if(!['image/jpeg','image/png','image/webp'].includes(file.type)||file.size>10*1024*1024){setImage(null);setPreview('');setError('Choose a JPG, PNG or WEBP file under 10 MB.');return;}
    setImage(file);setPreview(URL.createObjectURL(file));
  }
  async function analyze(event){event.preventDefault();if(busy)return;if(!image){setStep(1);setError('Choose a photograph first.');return;}if(mode==='manual'&&!mst){setError('Select an MST reference for manual analysis.');return;}
    const controller=new AbortController();request.current?.abort();request.current=controller;setBusy(true);setError('');setProposal(null);
    try{const data=await analyzePhoto({image,mst:mode==='manual'?mst:'',undertone:'',visualize,mode,signal:controller.signal});if(controller.signal.aborted)return;setProposal(data);setMst(data.skin_profile.skin_tone.replace('MST-',''));setUndertone(data.skin_profile.undertone.undertone);setStep(3);}
    catch(e){if(!controller.signal.aborted)setError(e.message);}
    finally{if(!controller.signal.aborted)setBusy(false);}
  }
  async function accept(){if(busy||!proposal||!mst)return;setStep(4);setBusy(true);setError('');const controller=new AbortController();request.current=controller;
    try{const data=await confirmProfile({proposal_token:proposal.proposal_token,mst:Number(mst),undertone},controller.signal);if(controller.signal.aborted)return;confirm(data);navigate('/palette');}
    catch(e){if(!controller.signal.aborted){setStep(3);setError(e.message);}}
    finally{if(!controller.signal.aborted)setBusy(false);}
  }
  const ai=status?.experimental_model;
  return <div className="page-shell analysis-page task-page">
    <PageHeading eyebrow="Your colour profile" title="Find your colour direction.">A photograph, an experimental suggestion if you choose, and a final decision that is yours.</PageHeading>
    <StepIndicator steps={['Capture','Analysis','Confirm profile','Reveal palette']} current={step}/>
    <div className="analysis-workspace">
      <div className="photo-stage" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(step===1&&!busy)select(e.dataTransfer.files?.[0]);}}>
        {camera?<CameraCapture onCapture={select} onCancel={()=>setCamera(false)}/>:preview?<><img className="analysis-preview" src={regions&&proposal?.visualization?proposal.visualization:preview} alt={regions?'Opt-in skin sampling visualization':'Your selected photograph'}/>{step===1&&<div className="photo-tools"><button className="icon-button" aria-label="Remove photograph" onClick={()=>select(null)}><X size={18}/></button></div>}<span className="image-caption">{regions?'Skin sampling regions':'Your photograph · temporary session'}</span></>:<div className="photo-empty"><Upload size={28}/><h2>Start with a clear photograph.</h2><p>Drop a file here or browse.<br/>JPG, PNG or WEBP · up to 10 MB</p><Button secondary onClick={()=>input.current.click()}>Browse files <ArrowRight size={16}/></Button></div>}
      </div>
      <div className="analysis-controls">
        <h2 ref={heading} tabIndex={-1}>{['','Capture a clear view.','Choose your analysis mode.','Review your proposed profile.','Creating your palette.'][step]}</h2>
        {step===1?<><p>Use even lighting, keep the camera at eye level, avoid strong shadows and skip filters.</p><div className="input-options"><Button secondary onClick={()=>{setCamera(false);input.current.click();}}><Upload size={16}/>{image?'Replace photo':'Upload Photo'}</Button><Button secondary onClick={()=>setCamera(true)}><Camera size={16}/>{image?.name==='selfie.jpg'?'Retake':'Take Selfie'}</Button></div><input id="photo" ref={input} className="visually-hidden" tabIndex={-1} aria-label="Upload photograph" type="file" accept="image/jpeg,image/png,image/webp" onChange={e=>{select(e.target.files?.[0]);e.target.value='';}}/>{image&&<p className="filename">{image.name}</p>}<div className="privacy-inline"><ShieldCheck size={18}/><p>Continuing sends this photograph to the local application backend. It is not saved in your profile or sent to a third-party face service.</p></div><Button disabled={!image||camera} onClick={()=>{setStep(2);setError('');}}>Continue <ArrowRight size={16}/></Button></>:null}
        {step===2&&<form onSubmit={analyze} aria-busy={busy}><fieldset disabled={busy} className="analysis-fields mode-choices"><legend>How would you like to start?</legend><label><input type="radio" name="analysis-mode" value="manual" checked={mode==='manual'} onChange={()=>setMode('manual')}/><strong>Manual profile</strong><small>Choose your own MST reference. Image quality checks still apply.</small></label><label className={!ai?.available?'unavailable':''}><input type="radio" name="analysis-mode" value="experimental" disabled={!ai?.available} checked={mode==='experimental'} onChange={()=>setMode('experimental')}/><strong>Experimental AI assistance</strong><small>{ai?.available?'MobileNetV3-Small proposes a reference; you confirm or correct it.':status?'Unavailable: '+(ai?.reason||'Model not configured.'):statusError||'Checking local model status…'}</small></label>{!ai?.available&&<button type="button" className="text-button" onClick={()=>{setStatus(null);setStatusError('');setStatusRetry(statusRetry+1);}}>Retry model status</button>}{mode==='manual'&&<SkinToneSelector value={mst} onChange={setMst} modelAvailable={false}/>}<label className="check-label visualization-option"><input type="checkbox" checked={visualize} onChange={e=>setVisualize(e.target.checked)}/>Return a skin-region visualization (optional)</label><small>Only enable this if you want an annotated photograph returned. It is not stored in your confirmed profile.</small></fieldset><p className="field-note">AI output is experimental teacher-trained estimation, not verified human-labelled accuracy. No calibrated confidence percentage is available.</p>{busy?<p className="processing" role="status"><LoaderCircle className="spin" size={18}/>Processing your photograph: quality, face regions and {mode==='experimental'?'model inference':'colour features'}.</p>:<div className="action-row"><Button type="submit">{mode==='experimental'?'Run experimental analysis':'Analyse my photograph'}<ArrowRight size={16}/></Button><button type="button" className="text-button" onClick={()=>{setStep(1);setError('');}}><ArrowLeft size={15}/>Change photograph</button></div>}</form>}
        {step===3&&proposal&&<><div className="profile-summary"><strong>{proposal.skin_profile.skin_tone}</strong><span>{proposal.skin_profile.tone_source==='model_prediction'?'Experimental AI estimate':'Your selected reference'}</span><small>{proposal.skin_profile.uncertainty_note||'Screen swatches and lighting are approximate. Confirm or correct your profile.'}</small>{proposal.model_estimate?.out_of_range&&<small>The raw score was outside MST 1–10 and bounded for display. This is not a confidence value.</small>}</div><SkinToneSelector value={mst} onChange={setMst} modelAvailable={false}/><fieldset className="undertone-options"><legend>Undertone · confirm or change</legend>{[['warm','Warm'],['cool','Cool'],['neutral','Neutral'],['unknown','Not sure']].map(([value,label])=><label key={value} className={undertone===value?'selected':''}><input type="radio" name="undertone" value={value} checked={undertone===value} onChange={()=>setUndertone(value)}/>{label}</label>)}</fieldset><p className="field-note">The initial undertone suggestion is an experimental image heuristic. Illumination, camera processing and makeup can change it. Not sure uses a versatile neutral palette.</p>{proposal.visualization&&<button className="text-button" aria-pressed={regions} onClick={()=>setRegions(!regions)}>{regions?'Show original photograph':'Show skin regions'}</button>}<div className="action-row"><Button onClick={accept}>Confirm & reveal my palette <ArrowRight size={16}/></Button><button className="text-button" onClick={()=>{setStep(2);setError('');}}>Change analysis mode</button></div></>}
        {step===4&&<p className="processing" role="status"><LoaderCircle className="spin" size={18}/>Generating recommendations from your confirmed profile…</p>}
        {error&&<ErrorState message={error}/>}
        {error&&step===2&&mode==='experimental'&&<button className="text-button" onClick={()=>{setMode('manual');setError('');}}>Use manual selection instead</button>}
      </div>
    </div>
    <p className="session-note">Photographs stay on this page only. Your existing confirmed profile is replaced only after you confirm a new one. Refreshing clears session data.</p>
  </div>;
}
