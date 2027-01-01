// Academic submission screenshots. Artificial image + synthetic landmarks; real frozen weights.
// No participant image or identity is used. See docs/screenshots/README.md.
// Isolated headless Chrome/CDP audit. Synthetic pixels/camera and fixture API only.
// Start tests.browser_audit_server (8007), Vite (5178), Chrome CDP (9227).
import fs from 'node:fs/promises';
import path from 'node:path';

const output=process.env.MATCHME_SCREENSHOT_OUTPUT || 'docs/screenshots';
await fs.mkdir(output,{recursive:true});
const target=await (await fetch('http://127.0.0.1:9227/json/new?about:blank',{method:'PUT'})).json();
const ws=new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true});});
let sequence=0;const pending=new Map();const exceptions=[];const passed=[];
ws.addEventListener('message',({data})=>{const response=JSON.parse(data);if(response.id){const job=pending.get(response.id);pending.delete(response.id);response.error?job.reject(new Error(JSON.stringify(response.error))):job.resolve(response.result);}else if(response.method==='Runtime.exceptionThrown') exceptions.push(response.params.exceptionDetails.text);});
function cdp(method,params={}){return new Promise((resolve,reject)=>{const id=++sequence;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));});}
async function js(expression){const result=await cdp('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});if(result.exceptionDetails)throw new Error(result.exceptionDetails.exception?.description||result.exceptionDetails.text);return result.result.value;}
async function wait(expression,timeout=12000){const start=Date.now();while(Date.now()-start<timeout){if(await js(`Boolean(${expression})`))return;await new Promise(r=>setTimeout(r,80));}throw new Error('Timed out: '+expression);}
async function check(name,expression){if(!await js(`Boolean(${expression})`))throw new Error('Failed: '+name);passed.push(name);console.log('PASS',name);}
async function click(text,selector='button'){await js(`(()=>{const e=[...document.querySelectorAll(${JSON.stringify(selector)})].find(e=>e.textContent.trim()===${JSON.stringify(text)});if(!e)throw new Error('Missing control '+${JSON.stringify(text)});e.click()})()`);}
async function set(selector,value){await js(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});if(!e)throw new Error('Missing '+${JSON.stringify(selector)});Object.getOwnPropertyDescriptor(e instanceof HTMLSelectElement?HTMLSelectElement.prototype:HTMLInputElement.prototype,'value').set.call(e,${JSON.stringify(value)});e.dispatchEvent(new Event('input',{bubbles:true}));e.dispatchEvent(new Event('change',{bubbles:true}));})()`);}
async function photo(type='image/png',size=null){await js(`(async()=>{const canvas=document.createElement('canvas');canvas.width=400;canvas.height=400;const ctx=canvas.getContext('2d');const pixels=ctx.createImageData(400,400);let seed=77;for(let i=0;i<pixels.data.length;i+=4){seed=(Math.imul(seed,1664525)+1013904223)>>>0;pixels.data[i]=120+(seed%70);pixels.data[i+1]=90+((seed>>>8)%60);pixels.data[i+2]=65+((seed>>>16)%50);pixels.data[i+3]=255;}ctx.putImageData(pixels,0,0);let blob=await new Promise(resolve=>canvas.toBlob(resolve,${JSON.stringify(type==='image/gif'?'image/png':type)}));${size?'blob=new Blob([new Uint8Array('+size+')]);':''}const file=new File([blob],'ARTIFICIAL-upload.'+(${JSON.stringify(type)}==='image/jpeg'?'jpg':'png'),{type:${JSON.stringify(type)}});const transfer=new DataTransfer();transfer.items.add(file);const input=document.querySelector('#photo');input.files=transfer.files;input.dispatchEvent(new Event('change',{bubbles:true}));})()`);}
function init(){
  const audit=window.__audit={requests:[],delay:0,fail:'',cameraMode:'normal',cameraCalls:0,streams:[],texts:[],draws:0,download:null};
  const originalFetch=window.fetch.bind(window);
  window.fetch=async(input,options={})=>{
    if(typeof input==='string'&&input.startsWith('http://127.0.0.1:8000/')){
      const endpoint=input.replace('http://127.0.0.1:8000','');const entry={endpoint,method:options.method||'GET'};
      if(typeof options.body==='string')entry.body=JSON.parse(options.body);
      if(options.body instanceof FormData)entry.form=[...options.body].map(([key,value])=>[key,value instanceof File?{type:value.type,size:value.size}:value]);
      audit.requests.push(entry);if(audit.delay)await new Promise(resolve=>setTimeout(resolve,audit.delay));
      if(audit.fail===endpoint)return new Response(JSON.stringify({detail:'Synthetic audit outage'}),{status:503,headers:{'Content-Type':'application/json'}});
      const response=await originalFetch(input.replace(':8000/',':8007/'),options);entry.status=response.status;
      if(endpoint==='/api/analyze'){entry.response=await response.clone().json();}
      return response;
    }
    return originalFetch(input,options);
  };
  const media=navigator.mediaDevices;const originalCamera=media?.getUserMedia.bind(media);
  if(media)media.getUserMedia=async constraints=>{
    audit.cameraCalls++;if(audit.cameraMode==='denied')throw new DOMException('Synthetic permission denial','NotAllowedError');
    if(audit.cameraMode==='missing')throw new DOMException('Synthetic absent camera','NotFoundError');
    const stream=await originalCamera(constraints);audit.streams.push(stream);
    if(audit.cameraMode==='pending')await new Promise(resolve=>setTimeout(resolve,700));return stream;
  };
  const fill=CanvasRenderingContext2D.prototype.fillText;CanvasRenderingContext2D.prototype.fillText=function(text,...args){audit.texts.push(String(text));return fill.call(this,text,...args);};
  const draw=CanvasRenderingContext2D.prototype.drawImage;CanvasRenderingContext2D.prototype.drawImage=function(...args){audit.draws++;return draw.apply(this,args);};
  const blobMap=new Map();const create=URL.createObjectURL.bind(URL);URL.createObjectURL=blob=>{const url=create(blob);blobMap.set(url,blob);return url;};
  const anchor=HTMLAnchorElement.prototype.click;HTMLAnchorElement.prototype.click=function(){if(this.download){audit.download={name:this.download,blob:blobMap.get(this.href)};}return anchor.call(this);};
}
async function route(url){await js(`(()=>{const link=document.querySelector('.site-header a[href="${url}"]');if(link)link.click();else {history.pushState({},'',${JSON.stringify(url)});dispatchEvent(new PopStateEvent('popstate'));}})()`);await wait(`location.pathname===${JSON.stringify(url)}`);await js(`new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))`);}
const captures=[];
async function capture(name, selector=null) {
  await js(`document.fonts.ready`);
  await js(`document.querySelectorAll('img').forEach(image=>image.loading='eager')`);
  if(selector)await js(`(()=>{const el=document.querySelector(${JSON.stringify(selector)});if(!el)throw new Error('Missing screenshot region');scrollTo(0,Math.max(0,el.getBoundingClientRect().top+scrollY-110));})()`);
  else await js(`scrollTo(0,0)`);
  await js(`new Promise(resolve=>setTimeout(resolve,650))`);
  const shot=await cdp('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
  await fs.writeFile(path.join(output,name+'.png'),Buffer.from(shot.data,'base64'));captures.push(name+'.png');console.log('CAPTURE',name);
}
try {
 await cdp('Runtime.enable');await cdp('Page.enable');
 await cdp('Page.addScriptToEvaluateOnNewDocument',{source:`(${init.toString()})()`});
 await fs.mkdir('/private/tmp/matchme-submission-downloads',{recursive:true});
 await cdp('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:'/private/tmp/matchme-submission-downloads'});
 await cdp('Emulation.setDeviceMetricsOverride',{width:1600,height:1000,deviceScaleFactor:1,mobile:false});
 await cdp('Emulation.setEmulatedMedia',{features:[{name:'prefers-reduced-motion',value:'reduce'}]});
 await cdp('Page.navigate',{url:'http://127.0.0.1:5178/'});await wait(`document.querySelector('.editorial-hero')`);
 await wait(`document.querySelector('.hero-image img').complete&&document.querySelector('.hero-image img').naturalWidth>0`,30000);
 await capture('01-home');
 await route('/analysis');await capture('02-colour-analysis');
 await photo();await capture('03-photograph-upload');
 await click('Continue');await wait(`!document.querySelector('input[name="analysis-mode"][value="experimental"]').disabled`,30000);
 await check('Manual is the initial mode',`document.querySelector('input[name="analysis-mode"][value="manual"]').checked`);
 await capture('04-analysis-modes');
 await js(`document.querySelector('input[name="analysis-mode"][value="experimental"]').click()`);
 await click('Run experimental analysis');await wait(`document.body.innerText.includes('Confirm & reveal my palette')`,30000);
 await check('No fabricated prediction',`__audit.requests.filter(r=>r.endpoint==='/api/analyze').at(-1).response.skin_profile.model_version==='ml6-mobilenet-v3-small-regression-v3'&&Number.isFinite(__audit.requests.filter(r=>r.endpoint==='/api/analyze').at(-1).response.model_estimate.raw_score)`);
 await capture('05-profile-confirmation');
 await js(`document.querySelector('input[name="skin-tone"][value="6"]').click();document.querySelector('input[name="undertone"][value="warm"]').click()`);
 await click('Confirm & reveal my palette');await wait(`location.pathname==='/palette'&&document.querySelectorAll('.large-swatch').length===8`);
 await capture('06-personalized-palette');await capture('07-alternative-shades','.alternative-section');
 await click('Download palette PNG');await wait(`__audit.download`);
 const data=await js(`new Promise(resolve=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.readAsDataURL(__audit.download.blob);})`);
 await fs.writeFile(path.join(output,'palette-card-example.png'),Buffer.from(data,'base64'));
 await capture('08-palette-download','.download-section');
 await route('/discover');await wait(`document.querySelectorAll('.product-card').length>0`);await capture('09-discover-clothing');
 await set('select[name=category]','tops');await wait(`!document.querySelector('.skeleton-grid')`);await capture('10-clothing-filters','.product-filters');
 await route('/outfits');await capture('11-outfit-studio');await click('Generate Outfits');await wait(`document.querySelector('.outfit-card')`);await capture('12-outfit-suggestions','.outfit-grid');
 await route('/profile');await capture('13-my-profile');await capture('14-feedback-system','[aria-labelledby="feedback-heading"]');
 await check('Screenshot feedback does not submit a record',`!document.querySelector('input[name=consent]').checked&&__audit.requests.filter(r=>r.endpoint==='/api/feedback').length===0`);
 await route('/about');await capture('15-about');
 if(exceptions.length)throw new Error('Browser exceptions: '+exceptions.join(','));
 await fs.writeFile(path.join(output,'manifest.json'),JSON.stringify({viewport:{width:1600,height:1000,deviceScaleFactor:1},screenshots:captures,palette_export:'palette-card-example.png',fixture:'Deterministic artificial RGB image, injected synthetic face landmarks, genuine frozen MobileNetV3-Small. The confirmed MST-6 warm profile is a deliberate demonstration correction, not a human prediction.',stock_images:'Existing credited Pexels imagery is illustrative and never analysed.',privacy:'No participant image, identifier, comment or feedback receipt. No feedback submitted.',scientific_accuracy_claim:false},null,2)+'\n');
 console.log('Submission screenshot capture passed',captures.length);
} finally { await cdp('Page.close').catch(()=>{});ws.close(); }
