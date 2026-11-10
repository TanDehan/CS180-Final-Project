'use strict';
let data=null, scene=null, frame=0, playing=true, source=false;
let lastTime=0;
const $ = id => document.getElementById(id);
const fmt=(x,d=2)=>Number(x).toFixed(d);
function setScene(idx){
  scene=data.scenes[idx]; frame=0; $('scrub').max=scene.sequences.fixed.length-1;
  const sourceLabels={synthetic_oracle:'Procedural synthetic stereo test data (oracle disparity)',middlebury_oracle:'Middlebury 2014 stereo data (ground-truth disparity as input)',predicted_monocular:'RGB-only monocular predicted depth (no ground-truth disparity input)',provided_disparity:'User-supplied disparity map'};
  $('provenance').textContent='Dataset provenance: '+(sourceLabels[scene.source_mode]||scene.source_mode);
  $('origin').src=scene.image;$('depth').src=scene.depth;
  $('target').src=scene.reference||scene.right_projection||scene.image;
  $('fixedpose').textContent=fmt(scene.fixed.pose)+'×';
  $('smartpose').textContent=fmt(scene.optimized.pose)+'×';
  $('fixedholes').textContent=fmt(scene.fixed.hole_fraction*100,1)+'%';
  $('smartholes').textContent=fmt(scene.optimized.hole_fraction*100,1)+'%';
  const ref=scene.reference_metrics_at_pose_one;
  $('refmetrics').textContent=ref?`At calibrated pose 1.0: PSNR ${fmt(ref.psnr)} dB · SSIM ${fmt(ref.ssim,3)} (same-pose reference).`:'No same-pose stereo reference available for this photograph.';
  drawGraph();renderFrame();
}
function renderFrame(){
  if(!scene)return;
  const count=scene.sequences.fixed.length;
  frame=(frame+count)%count;
  $('scrub').value=frame;
  $('frameval').textContent=String(frame+1).padStart(2,'0')+' / '+count;
  $('fixedimg').src=source?scene.image:scene.sequences.fixed[frame];
  $('smartimg').src=source?scene.image:scene.sequences.optimized[frame];
}
function drawGraph(){
  const pts=scene.candidates, width=590,left=60,top=16,height=160;
  const pmax=Math.max(...pts.map(p=>p.parallax_px),.01),hmax=Math.max(...pts.map(p=>p.hole_fraction*100),.01);
  const poseMax=Math.max(...pts.map(p=>p.pose),.01);
  const xx=p=>left+p.pose/poseMax*width;
  const yyP=p=>top+height-(p.parallax_px/pmax)*height;
  const yyH=p=>top+height-(p.hole_fraction*100/hmax)*height;
  const mk=(fn,color)=>`<path d="${pts.map((p,i)=>`${i?'L':'M'}${xx(p).toFixed(1)},${fn(p).toFixed(1)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="3" stroke-linejoin="round"/>`;
  let svg=`<rect x="60" y="16" width="590" height="160" rx="8" fill="#111b2b"/>`;
  for(let i=0;i<=4;i++){let y=top+height*i/4; svg+=`<line x1="60" x2="650" y1="${y}" y2="${y}" stroke="#34445d" opacity=".5"/>`;}
  svg+=mk(yyP,'#5fe2d6')+mk(yyH,'#ffc48e');
  const x=xx(scene.optimized);
  svg+=`<line x1="${x}" x2="${x}" y1="16" y2="178" stroke="#f9859f" stroke-width="2" stroke-dasharray="6,6"/>`;
  svg+=`<circle cx="${x}" cy="${yyH(scene.optimized)}" r="6" fill="#f9859f"/>`;
  svg+=`<text x="60" y="205" fill="#95a8c0" font-size="12">0</text><text x="619" y="205" fill="#95a8c0" font-size="12">${fmt(poseMax,2)} pose</text>`;
  svg+=`<text x="70" y="32" fill="#5fe2d6" font-size="11">max ${fmt(pmax,1)}px</text>`;
  svg+=`<text x="520" y="32" fill="#ffc48e" font-size="11">max ${fmt(hmax,1)}%</text>`;
  $('curve').innerHTML=svg;
}
async function start(){
  try{
    const response=await fetch('gallery.json');if(!response.ok)throw new Error('gallery.json not found');
    data=await response.json();
    if(!data.scenes?.length)throw new Error('No scenes found; build the gallery first.');
    for(const [i,s] of data.scenes.entries()){
      const option=document.createElement('option');option.value=String(i);option.textContent=s.name;$('scene').appendChild(option);
    }
    $('scene').onchange=e=>setScene(Number(e.target.value));
    $('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'❚❚ Pause animation':'▶ Play animation';};
    $('mode').onclick=()=>{source=!source;$('mode').textContent=source?'◈ Show reconstructed':'◈ Show source image';renderFrame();};
    $('scrub').oninput=e=>{playing=false;$('play').textContent='▶ Play animation';frame=Number(e.target.value);renderFrame();};
    $('prev').onclick=()=>{playing=false;$('play').textContent='▶ Play animation';frame--;renderFrame();};
    $('next').onclick=()=>{playing=false;$('play').textContent='▶ Play animation';frame++;renderFrame();};
    for(const id of ['fixedwindow','smartwindow']){
      const node=$(id);node.addEventListener('pointermove',e=>{
        if(e.buttons!==1)return;
        const rect=node.getBoundingClientRect();
        frame=Math.round((e.clientX-rect.left)/rect.width*($('scrub').max));
        playing=false;$('play').textContent='▶ Play animation';renderFrame();
      });
      node.addEventListener('pointerdown',e=>node.setPointerCapture(e.pointerId));
    }
    setScene(0);
    requestAnimationFrame(tick);
  }catch(err){console.error(err);document.querySelector('.lead').textContent='Gallery unavailable: '+err.message+' · Run python -m hpostcards demo and serve site/ through a local HTTP server.';}
}
function tick(timestamp){
  if(playing&&timestamp-lastTime>95){lastTime=timestamp;frame+=1;renderFrame();}
  requestAnimationFrame(tick);
}
start();
