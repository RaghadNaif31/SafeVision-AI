const $=id=>document.getElementById(id); let latest=null, previewUrl=null, session=null;
const labels=['Worker','Helmet','Safety vest','Missing helmet','Missing vest','Gloves','Goggles','Mask','Missing gloves','Missing goggles','Missing mask','Possible fall','Ladder','Safety cone'];
const names=['Possible fall','Gloves','Goggles','Helmet','Ladder','Mask','Missing gloves','Missing goggles','Missing helmet','Missing mask','Missing vest','Worker','Safety cone','Safety vest'];
function stats(counts){$('stats').replaceChildren(...labels.slice(0,5).map(label=>{let el=document.createElement('div');el.className='stat'+(label.startsWith('Missing')?' danger':'');let s=document.createElement('span');s.textContent=label;let n=document.createElement('strong');n.textContent=counts?counts[label]||0:'—';el.append(s,n);return el;}));}stats(null);
function reset(){latest=null;stats(null);$('result').hidden=true;$('empty').hidden=false;$('rows').replaceChildren();$('saveimage').disabled=true;$('savecsv').disabled=true;}
$('file').onchange=()=>{reset();if(previewUrl)URL.revokeObjectURL(previewUrl);let f=$('file').files[0];$('preview').hidden=!f;$('filename').textContent=f?f.name:'Choose an image';if(f){previewUrl=URL.createObjectURL(f);$('preview').src=previewUrl;}};
async function loadModel(){if(session)return session;if(!window.ort)throw Error('Detection engine could not load. Check your internet connection.');ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';const response=await fetch('./models/manifest.json');if(!response.ok)throw Error('Model files are missing. Run prepare_web.py and publish the docs folder.');const manifest=await response.json();let lastError;for(const entry of manifest.models){try{const bytes=new Uint8Array(entry.size);let pos=0;for(let i=0;i<entry.parts.length;i++){ $('status').textContent=`Loading detection engine (${i+1}/${entry.parts.length})…`;const r=await fetch('./models/'+entry.parts[i]);if(!r.ok)throw Error('Missing model part');const b=new Uint8Array(await r.arrayBuffer());bytes.set(b,pos);pos+=b.length;}if(pos!==entry.size)throw Error('Incomplete model');session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']});return session;}catch(e){lastError=e;console.warn('Model initialization failed',e);}}throw Error('Detection engine could not initialize: '+lastError?.message);}
function iou(a,b){let x=Math.max(a[0],b[0]),y=Math.max(a[1],b[1]),w=Math.max(0,Math.min(a[2],b[2])-x),h=Math.max(0,Math.min(a[3],b[3])-y),i=w*h;return i/Math.max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i);}
const INPUT=640;
function decode(out,scaleX,scaleY,px,py,w,h,threshold){
  const d=out.data,n=out.dims[2];
  if(out.dims.length!==3||out.dims[1]!==18)throw Error('Unexpected detection output shape');
  const candidates=[];
  for(let i=0;i<n;i++){
    let cls=0,score=0;
    for(let k=0;k<14;k++){const p=d[(k+4)*n+i];if(p>score){score=p;cls=k;}}
    if(score<threshold||!Number.isFinite(score))continue;
    const x=d[i],y=d[n+i],bw=d[2*n+i],bh=d[3*n+i];
    const box=[(x-bw/2-px)/scaleX,(y-bh/2-py)/scaleY,(x+bw/2-px)/scaleX,(y+bh/2-py)/scaleY].map((v,k)=>Math.max(0,Math.min(k%2?h:w,v)));
    if(box.every(Number.isFinite)&&box[2]>box[0]&&box[3]>box[1])candidates.push({cls,score,box});
  }
  return suppress(candidates,.45);
}
function suppress(rows,threshold){
  const kept=[];
  for(const r of [...rows].sort((a,b)=>b.score-a.score).slice(0,5000)){
    if(!kept.some(k=>k.cls===r.cls&&iou(k.box,r.box)>threshold))kept.push(r);
    if(kept.length>=300)break;
  }
  return kept;
}
function regions(w,h){
  const result=[{x:0,y:0,w,h}];
  if(Math.max(w,h)<=640)return result;
  // Four overlapping crops preserve more detail than a single resized frame.
  const tw=Math.ceil(w*.62),th=Math.ceil(h*.62);
  for(const y of [...new Set([0,h-th])])for(const x of [...new Set([0,w-tw])])result.push({x,y,w:tw,h:th});
  return result;
}
async function inferRegion(s,c,r,threshold){
  const input=document.createElement('canvas');input.width=input.height=INPUT;
  const g=input.getContext('2d');const scale=Math.min(INPUT/r.w,INPUT/r.h);
  const rw=Math.round(r.w*scale),rh=Math.round(r.h*scale),px=Math.floor((INPUT-rw)/2),py=Math.floor((INPUT-rh)/2);
  g.fillStyle='#727272';g.fillRect(0,0,INPUT,INPUT);g.drawImage(c,r.x,r.y,r.w,r.h,px,py,rw,rh);
  const rgba=g.getImageData(0,0,INPUT,INPUT).data,n=INPUT*INPUT,t=new Float32Array(n*3);
  for(let i=0;i<n;i++){t[i]=rgba[4*i]/255;t[n+i]=rgba[4*i+1]/255;t[2*n+i]=rgba[4*i+2]/255;}
  const tensor=new ort.Tensor('float32',t,[1,3,INPUT,INPUT]);let result;
  try{
    result=await s.run({[s.inputNames[0]]:tensor});
    return decode(result[s.outputNames[0]],rw/r.w,rh/r.h,px,py,r.w,r.h,threshold).map(d=>({...d,box:d.box.map((v,k)=>v+(k%2?r.y:r.x))}));
  }finally{tensor.dispose?.();if(result)for(const value of Object.values(result))value.dispose?.();}
}
function mergeDetections(rows){
  const kept=suppress(rows,.45);
  // Conflicting positive/negative labels at the same location need human review.
  const pairs=[[3,8],[13,10],[1,6],[2,7],[5,9]];
  const used=new Set(),out=[];
  for(let i=0;i<kept.length;i++){
    if(used.has(i))continue;
    const r=kept[i];let label=names[r.cls];
    const pair=pairs.find(p=>p.includes(r.cls));
    if(pair){const opposite=pair.find(c=>c!==r.cls);const j=kept.findIndex((k,j)=>j!==i&&!used.has(j)&&k.cls===opposite&&iou(k.box,r.box)>.5);
      if(j>=0){used.add(j);label='Uncertain '+names[pair[0]].toLowerCase();}}
    out.push({label,confidence:Math.round(r.score*1000)/10,box:r.box.map(Math.round)});
  }
  return out;
}
async function analyze(file){
  if(file.size>12*1024*1024)throw Error('Image exceeds the 12 MB limit.');
  if(!['image/jpeg','image/png','image/webp'].includes(file.type))throw Error('Use JPG, PNG or WebP.');
  const bitmap=await createImageBitmap(file),c=document.createElement('canvas');
  const f=Math.min(1,2000/Math.max(bitmap.width,bitmap.height));c.width=Math.max(1,Math.round(bitmap.width*f));c.height=Math.max(1,Math.round(bitmap.height*f));
  const ctx=c.getContext('2d');ctx.drawImage(bitmap,0,0,c.width,c.height);bitmap.close();
  const s=await loadModel(),tiles=regions(c.width,c.height),all=[];
  for(let i=0;i<tiles.length;i++){
    $('status').textContent=`Analyzing image on your device (${i+1}/${tiles.length})…`;
    await new Promise(r=>setTimeout(r,35));
    all.push(...await inferRegion(s,c,tiles[i],i===0?.20:.25));
  }
  const rows=mergeDetections(all),counts={},occupied=[];
  ctx.lineWidth=Math.max(2,c.width/500);const font=Math.max(13,Math.round(c.width/85));ctx.font=`${font}px Arial`;ctx.textBaseline='top';
  for(const r of rows){
    counts[r.label]=(counts[r.label]||0)+1;
    const [x,y,x2,y2]=r.box;
    const color=r.label.startsWith('Uncertain')?'#fbbf24':r.label.startsWith('Missing')||r.label==='Possible fall'?'#ef4444':r.label==='Worker'?'#60a5fa':'#22c55e';
    ctx.strokeStyle=color;ctx.strokeRect(x,y,x2-x,y2-y);
    const text=r.label,tw=ctx.measureText(text).width+10,th=font+8,left=Math.max(0,Math.min(x,c.width-tw));
    const clamp=v=>Math.max(0,Math.min(c.height-th,v));
    const choices=[y-th,y2,y,y-th*2,y2+th].map(clamp);
    const free=choices.find(top=>!occupied.some(b=>left<b[2]&&left+tw>b[0]&&top<b[3]&&top+th>b[1]));
    const top=free??choices[0];occupied.push([left,top,left+tw,top+th]);
    ctx.fillStyle=color;ctx.fillRect(left,top,tw,th);ctx.fillStyle='#111827';ctx.fillText(text,left+5,top+4);
  }
  return {image:c.toDataURL('image/jpeg',.9),counts,detections:rows};
}
$('form').onsubmit=async e=>{e.preventDefault();let f=$('file').files[0];if(!f)return;reset();$('run').disabled=true;$('file').disabled=true;try{let data=await analyze(f);latest=data;stats(data.counts);$('result').src=data.image;$('result').hidden=false;$('empty').hidden=true;for(let r of data.detections){let tr=document.createElement('tr');for(let v of [r.label,r.confidence+'%']){let td=document.createElement('td');td.textContent=v;tr.append(td);}$('rows').append(tr);}$('status').textContent=`Analysis complete · ${data.detections.length} relevant detections. Review results below.`;$('saveimage').disabled=false;$('savecsv').disabled=false;}catch(err){$('status').textContent=err.message;}finally{$('run').disabled=false;$('file').disabled=false;}};
function download(url,name){let a=document.createElement('a');a.href=url;a.download=name;a.click();}$('saveimage').onclick=()=>{if(latest)download(latest.image,'safevision-analysis.jpg');};$('savecsv').onclick=()=>{if(!latest)return;let csv='class,confidence_percent,x1,y1,x2,y2\n'+latest.detections.map(r=>[r.label,r.confidence,...r.box].join(',')).join('\n');let url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));download(url,'safevision-report.csv');setTimeout(()=>URL.revokeObjectURL(url),1000);};
const navLinks=[...document.querySelectorAll('nav a')];function markNav(){const hash=location.hash||'#overview';navLinks.forEach(a=>{const active=a.getAttribute('href')===hash;a.classList.toggle('active',active);if(active)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');});}window.addEventListener('hashchange',markNav);markNav();
