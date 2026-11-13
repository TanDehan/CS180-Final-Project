'use strict';
const $=id=>document.getElementById(id);
let file=null, demo=false, style='balanced', last=null, method='optimized', videoObjectURL=null, activeMoment=0;
const fileInput=$('fileInput'), drop=$('dropzone'), countSlider=$('momentSlider'), thresholdSlider=$('thresholdSlider');
const status=$('status'), generator=$('generateBtn');

function setStatus(message,isError=false){status.textContent=message;status.classList.toggle('error',isError);}
function setFile(f){
 if(!f)return;
 if(videoObjectURL)URL.revokeObjectURL(videoObjectURL);
 if(f.size>120*1024*1024){setStatus('Maximum upload: 120 MB. Trim or compress your footage.',true);return;}
 demo=false;file=f;videoObjectURL=URL.createObjectURL(f);
 $('sourceVideo').src=videoObjectURL;$('videoBox').hidden=false;$('videoName').textContent=f.name+' · '+(f.size/(1024*1024)).toFixed(1)+' MB';
 $('generateText').textContent='CREATE MY MOTION STORY';generator.disabled=false;
 drop.querySelector('.drop-primary').textContent='Change video';setStatus('Ready. Best results: stationary camera, one moving subject, 5–15 second clip.');
}
fileInput.addEventListener('change',()=>setFile(fileInput.files[0]));
for(const ev of ['dragenter','dragover'])drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.add('dragover')});
for(const ev of ['dragleave','drop'])drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.remove('dragover')});
drop.addEventListener('drop',e=>setFile(e.dataTransfer.files[0]));
$('demoBtn').addEventListener('click',()=>{
 demo=true;file=null;if(videoObjectURL){URL.revokeObjectURL(videoObjectURL);videoObjectURL=null;}
 $('videoBox').hidden=false;$('sourceVideo').src='/assets/demo_runner.mp4';$('videoName').textContent='Bundled synthetic running video · original generated asset';
 $('generateText').textContent='GENERATE SAMPLE STORY';generator.disabled=false;setStatus('Demo loaded. Click Generate to create a composite.');
});
countSlider.addEventListener('input',()=>$('countLabel').textContent=countSlider.value);
thresholdSlider.addEventListener('input',()=>$('thresholdLabel').textContent=thresholdSlider.value);
document.querySelectorAll('[data-style]').forEach(btn=>btn.addEventListener('click',()=>{
 document.querySelectorAll('[data-style]').forEach(b=>b.classList.toggle('active',b===btn));style=btn.dataset.style;
}));

generator.addEventListener('click',async()=>{
 if(!file&&!demo)return;
 generator.disabled=true;$('generateText').textContent='PROCESSING YOUR VIDEO…';
 setStatus('Analyzing frames, reconstructing background and optimizing pose selection. Processing may take a little time on CPU.');
 const form=new FormData();form.append('moments',countSlider.value);form.append('style',style);form.append('threshold',thresholdSlider.value);
 if(!demo)form.append('file',file);
 try{
  const response=await fetch(demo?'/api/demo':'/api/process',{method:'POST',body:form});
  const data=await response.json();
  if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Could not process the video.');
  last=data;method='optimized';activeMoment=0;renderResult();
  setStatus(data.warnings.length?data.warnings.join(' '):'Composition ready. Click a silhouette in the photograph to find its source moment.');
 }catch(e){setStatus(e.message||'Error processing video',true)}
 finally{generator.disabled=false;$('generateText').textContent=demo?'REGENERATE SAMPLE STORY':'REGENERATE MOTION STORY';}
});
function url(name){return '/results/'+encodeURIComponent(last.job_id)+'/'+name;}
function renderResult(){
 $('placeholder').hidden=true;$('resultImage').hidden=false;$('imageHint').hidden=false;$('resultSection').hidden=false;
 document.querySelectorAll('[data-method]').forEach(b=>b.classList.toggle('active',b.dataset.method===method));
 const d=last.methods[method];
 $('resultImage').src=url(d.image);
 $('resultImage').onload=()=>{
   const map=new Image();map.onload=()=>{
     const canvas=$('clickCanvas');canvas.width=map.naturalWidth;canvas.height=map.naturalHeight;
     const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(map,0,0);
   };map.src=url(d.clickmap);
 };
 $('downloadBtn').href=url(d.image);$('downloadBtn').download='time_weaving_'+method+'.png';
 $('momentTotal').textContent=d.moments.length+' MOMENTS / '+(last.info.duration||0).toFixed(1)+' SEC';
 const m=d.metrics;
 $('stats').replaceChildren();
 for(const [number,label] of [[(m.mean_subject_overlap*100).toFixed(1)+'%','MEAN OVERLAP'],[m.mean_pose_center_distance.toFixed(3),'POSE SPREAD'],[m.time_span_seconds.toFixed(1)+'s','TIME SPAN']]){
  const el=document.createElement('div');el.className='stat';
  const val=document.createElement('strong');val.textContent=number;
  const lab=document.createElement('span');lab.textContent=label;el.append(val,lab);$('stats').append(el);
 }
 const timeline=$('timeline');timeline.replaceChildren();
 d.moments.forEach((moment,i)=>{
  const card=document.createElement('button');card.className='moment-card'+(i===activeMoment?' active':'');
  const img=document.createElement('img');img.src=url(moment.thumbnail);img.alt='Source video frame '+(i+1);
  const label=document.createElement('span');label.textContent='MOMENT '+String(i+1).padStart(2,'0');
  const stamp=document.createElement('small');stamp.textContent=moment.t.toFixed(2)+'s · frame '+moment.frame_index;
  card.append(img,label,stamp);card.addEventListener('click',()=>selectMoment(i));timeline.append(card);
 });
 $('uniformImage').src=url(last.methods.uniform.image);$('optimizedImage').src=url(last.methods.optimized.image);
}
function selectMoment(i){
 if(!last)return;activeMoment=i;
 document.querySelectorAll('.moment-card').forEach((el,idx)=>el.classList.toggle('active',idx===i));
 const moment=last.methods[method].moments[i];
 const video=$('sourceVideo');if(video&&Number.isFinite(moment.t)){
  video.currentTime=Math.max(0,moment.t);video.pause();
  if(video.closest('[hidden]'))video.closest('[hidden]').hidden=false;
 }
 setStatus('Moment '+(i+1)+' selected · '+moment.t.toFixed(2)+' seconds into the original video.');
}
$('resultImage').addEventListener('click',ev=>{
 const canvas=$('clickCanvas');const img=$('resultImage');
 if(!last||!canvas.width)return;
 const rect=img.getBoundingClientRect();
 const naturalAspect=img.naturalWidth/img.naturalHeight;const displayAspect=rect.width/rect.height;
 let drawW,drawH,offX,offY;
 if(displayAspect>naturalAspect){drawH=rect.height;drawW=drawH*naturalAspect;offX=(rect.width-drawW)/2;offY=0;}
 else {drawW=rect.width;drawH=drawW/naturalAspect;offX=0;offY=(rect.height-drawH)/2;}
 const x=(ev.clientX-rect.left-offX)/drawW*canvas.width;
 const y=(ev.clientY-rect.top-offY)/drawH*canvas.height;
 if(x<0||y<0||x>=canvas.width||y>=canvas.height)return;
 // click ID encoded in RED channel of PNG (BGR channel 2 in OpenCV).
 const pixel=canvas.getContext('2d',{willReadFrequently:true}).getImageData(Math.floor(x),Math.floor(y),1,1).data;
 const index=pixel[0]-1;
 if(index>=0&&index<last.methods[method].moments.length)selectMoment(index);
});
document.querySelectorAll('[data-method]').forEach(b=>b.addEventListener('click',()=>{if(!last)return;method=b.dataset.method;activeMoment=0;renderResult();}));
$('compareBtn').addEventListener('click',()=>{$('comparison').hidden=false;$('comparison').scrollIntoView({behavior:'smooth'});});
$('closeCompare').addEventListener('click',()=>{$('comparison').hidden=true;});
$('clearBtn').addEventListener('click',async()=>{
 if(last){fetch('/api/results/'+last.job_id,{method:'DELETE'}).catch(()=>{});}
 last=null;$('resultSection').hidden=true;$('resultImage').hidden=true;$('imageHint').hidden=true;$('placeholder').hidden=false;$('comparison').hidden=true;
 setStatus('Result cleared. Your next upload remains ready.');
});
