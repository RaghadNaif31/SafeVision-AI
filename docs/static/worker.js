const CDN='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
let session,loading,backend;
const INPUT=960;
const status=text=>postMessage({type:'status',text});
async function init(){
 if(session)return session;
 if(loading)return loading;
 loading=(async()=>{
  importScripts(CDN+'ort.all.min.js');
  ort.env.wasm.wasmPaths=CDN;ort.env.wasm.numThreads=1;
  const url=new URL('../models/manifest.json',self.location.href);
  const r=await fetch(url,{cache:'no-cache'});if(!r.ok)throw Error('Model manifest missing');
  const m=await r.json();if(m.input!==INPUT||!m.parts?.length)throw Error('Run prepare_v2.py first');
  const bytes=new Uint8Array(m.size);let offset=0;
  for(const [i,part] of m.parts.entries()){
   status(`Loading detection engine (${i+1}/${m.parts.length})…`);
   const response=await fetch(new URL(part,url));if(!response.ok)throw Error('Missing model part: '+part);
   const b=new Uint8Array(await response.arrayBuffer());bytes.set(b,offset);offset+=b.length;
  }
  if(offset!==m.size)throw Error('Incomplete model');
  if(m.sha256&&self.crypto?.subtle){const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');if(hash!==m.sha256)throw Error('Model checksum mismatch');}
  status('Initializing detection engine…');
  if(self.navigator.gpu){try{session=await ort.InferenceSession.create(bytes,{executionProviders:['webgpu']});backend='WebGPU';await warm();return session;}catch(e){if(session)await session.release().catch(()=>{});session=null;}}
  session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']});backend='WASM';await warm();return session;
 })();try{return await loading;}catch(e){session=null;throw e;}finally{loading=null;}
}
async function warm(){const t=new ort.Tensor('float32',new Float32Array(3*INPUT*INPUT),[1,3,INPUT,INPUT]);try{const out=await session.run({[session.inputNames[0]]:t});Object.values(out).forEach(v=>v.dispose());}finally{t.dispose();}}
function iou(a,b){const i=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));return i/Math.max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i);}
function decode(out,w,h,rw,rh,px,py){const d=out.data, dims=out.dims; if(dims.length!==3||dims[0]!==1||!(dims[1]===18||dims[2]===18))throw Error('Unexpected model output');const trans=dims[1]!==18,n=trans?dims[1]:dims[2],at=(k,i)=>trans?d[i*18+k]:d[k*n+i];const candidates=[];
 for(let i=0;i<n;i++){let cls=0,score=0;for(let k=0;k<14;k++){const p=at(k+4,i);if(p>score){score=p;cls=k;}}if(score<.25||!Number.isFinite(score)||cls>4)continue;const x=at(0,i),y=at(1,i),bw=at(2,i),bh=at(3,i);const box=[(x-bw/2-px)*w/rw,(y-bh/2-py)*h/rh,(x+bw/2-px)*w/rw,(y+bh/2-py)*h/rh].map((v,k)=>Math.max(0,Math.min(k%2?h:w,v)));if(box.every(Number.isFinite)&&box[2]>box[0]&&box[3]>box[1])candidates.push({cls,score,box});}
 const kept=[];for(const r of candidates.sort((a,b)=>b.score-a.score).slice(0,5000)){if(!kept.some(k=>k.cls===r.cls&&iou(k.box,r.box)>.45))kept.push(r);if(kept.length>=300)break;}return kept;
}
async function analyze(bitmap){try{const s=await init(),w=bitmap.width,h=bitmap.height,scale=Math.min(INPUT/w,INPUT/h),rw=Math.max(1,Math.round(w*scale)),rh=Math.max(1,Math.round(h*scale)),px=Math.floor((INPUT-rw)/2),py=Math.floor((INPUT-rh)/2);const canvas=new OffscreenCanvas(INPUT,INPUT),g=canvas.getContext('2d',{willReadFrequently:true});g.fillStyle='#727272';g.fillRect(0,0,INPUT,INPUT);g.drawImage(bitmap,px,py,rw,rh);const rgba=g.getImageData(0,0,INPUT,INPUT).data,n=INPUT*INPUT,t=new Float32Array(n*3);for(let i=0;i<n;i++){t[i]=rgba[i*4]/255;t[n+i]=rgba[i*4+1]/255;t[2*n+i]=rgba[i*4+2]/255;}const tensor=new ort.Tensor('float32',t,[1,3,INPUT,INPUT]);let result;try{result=await s.run({[s.inputNames[0]]:tensor});return decode(result[s.outputNames[0]],w,h,rw,rh,px,py);}finally{tensor.dispose();if(result)Object.values(result).forEach(v=>v.dispose());}}finally{bitmap.close();}}
self.onmessage=async e=>{try{if(e.data.type==='init'){await init();postMessage({type:'ready',backend});}else if(e.data.type==='analyze'){const start=performance.now();const detections=await analyze(e.data.bitmap);postMessage({type:'result',detections,elapsed:(performance.now()-start)/1000});}}catch(e){postMessage({type:'error',text:e.message||String(e)});}};
