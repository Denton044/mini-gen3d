<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#1d1f20;color:#e9e6e1;font:15px/1.45 system-ui,sans-serif;min-height:100vh;display:flex;flex-direction:column}
main{flex:1;display:grid;grid-template-columns:repeat(var(--n,3),minmax(0,1fr));gap:2px;background:#000;touch-action:pan-y;cursor:grab;user-select:none}main:active{cursor:grabbing}
figure{margin:0;background:#26292a;display:flex;flex-direction:column;justify-content:center;min-width:0}canvas{width:100%;aspect-ratio:1;display:block}
figcaption{padding:10px 14px 12px;background:#1d1f20}figcaption b{font-weight:600}figcaption span{display:block;color:#aaa69f;font-size:13px}
nav{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;padding:12px 14px}nav div{display:flex}
button{font:inherit;color:inherit;background:#303436;border:1px solid #454a4c;padding:7px 14px;cursor:pointer;margin-left:-1px}button[aria-pressed=true]{background:#e9e6e1;color:#1d1f20}button:focus-visible{outline:2px solid #7ddc3c;outline-offset:2px}nav p{margin:0;color:#aaa69f;font-size:13px}
@media(max-width:700px){main{grid-template-columns:1fr}canvas{max-height:60vh;object-fit:contain}}
</style>
<nav><div role="group" aria-label="Framing"><button data-z="full" aria-pressed="true">Whole figure</button><button data-z="face">Face</button></div><div role="group" aria-label="Surface"><button data-m="paint" aria-pressed="true">Painted</button><button data-m="clay">Sculpt only</button></div><div><button id="spin" aria-pressed="true">Spin</button></div><p>Drag to turn every view. Scroll to zoom.</p></nav>
<main><figure><canvas id="r" width="900" height="900"></canvas><figcaption><b>Your recording</b><span>Camera height is fixed</span></figcaption></figure><figure><canvas id="o"></canvas><figcaption><b>Old model</b><span>__OLDLABEL__</span></figcaption></figure><figure><canvas id="n"></canvas><figcaption><b>New model</b><span>Rebuilt from the recording</span></figcaption></figure></main>
<script type="importmap">__IMP__</script>
<script type="module">
import * as THREE from 'three';import {GLTFLoader} from 'gltf';
const FR=__FR__,CFG=__CFG__,S=CFG.size,GLB={o:"__OLD__",n:"__NEW__"};
const imgs=FR.map(([a,s])=>{const i=new Image();i.src=s;return{a,i}});
document.documentElement.style.setProperty('--n',CFG.has_old?3:2);const KS=CFG.has_old?['o','n']:['n'];if(!CFG.has_old)document.getElementById('o').parentNode.remove();
let az=0,tilt=0,spin=!matchMedia('(prefers-reduced-motion: reduce)').matches,mode='paint',view={x:0,y:0,w:S},goal={...view};const V={};
const VIEW={full:{x:0,y:0,w:S},face:CFG.face};
const buf=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer;
for(const k of KS){const c=document.getElementById(k),r=new THREE.WebGLRenderer({canvas:c,antialias:true,preserveDrawingBuffer:true}),s=new THREE.Scene();s.background=new THREE.Color('#26292a');
 const t=CFG[k=='o'?'old':'new'],cam=new THREE.PerspectiveCamera(2*Math.atan(S/2/CFG.f)*180/Math.PI,1,.01,.2);
 s.add(new THREE.AmbientLight(0xffffff,1.9));const d=new THREE.DirectionalLight(0xffffff,2);s.add(d,d.target);
 V[k]={c,r,s,cam,d,t,off:k=='o'?CFG.old_yaw:0};
 new GLTFLoader().parse(buf(GLB[k]),'',g=>{s.add(g.scene);V[k].g=g.scene;g.scene.traverse(m=>{if(m.isMesh){if(m.material.map)m.material.map.anisotropy=8;m.material.metalness=0;m.userData.p=m.material;m.userData.k=new THREE.MeshStandardMaterial({color:0xb9b5ae,roughness:.8})}});V.ready=(V.ready||0)+1;setMode(mode)},e=>console.error(e))}
function setMode(m){mode=m;for(const k of KS){const v=V[k];if(!v.g)continue;v.g.traverse(x=>{if(x.isMesh)x.material=m=='clay'?x.userData.k:x.userData.p});v.s.children[0].intensity=m=='clay'?.5:1.9}}
const rc=document.getElementById('r'),rx=rc.getContext('2d');
function draw(){for(const k in view)view[k]+=(goal[k]-view[k])*.18;
 const a=((az%360)+360)%360;let b=imgs[0],bd=999;for(const f of imgs){const d=Math.abs((f.a-a+540)%360-180);if(d<bd){bd=d;b=f}}
 rx.fillStyle='#1b1d1e';rx.fillRect(0,0,900,900);if(b.i.complete){rx.imageSmoothingQuality='high';const q=900/view.w;rx.drawImage(b.i,-view.x*q,-view.y*q,S*q,S*q)}
 for(const k of KS){const v=V[k],w=Math.round(v.c.clientWidth*Math.min(devicePixelRatio,2));if(v.c.width!=w||v.c.height!=w)v.r.setSize(w,w,false);
  const t=(az+v.off)*Math.PI/180,e=CFG.el+tilt,D=5*V.n.t.s,[x,y,z]=v.t.t;const p=new THREE.Vector3(-Math.sin(t)*Math.cos(e),Math.sin(e),Math.cos(t)*Math.cos(e)),c=new THREE.Vector3(k=='o'?CFG.old_axis[0]:x,V.n.t.t[1],k=='o'?CFG.old_axis[1]:z);
  v.cam.position.copy(c).addScaledVector(p,D);v.cam.lookAt(c);v.cam.setViewOffset(S,S,view.x,view.y,view.w,view.w);
  v.d.target.position.copy(c);v.d.position.copy(c).add(new THREE.Vector3(-Math.sin(t-.5),.9,Math.cos(t-.5)));v.r.render(v.s,v.cam)}}
let last=performance.now();function loop(n){if(spin)az+=(n-last)*.03;last=n;draw();requestAnimationFrame(loop)}requestAnimationFrame(loop);
const press=(g,b)=>g.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x==b)),sp=document.getElementById('spin');const setSpin=v=>{spin=v;sp.setAttribute('aria-pressed',v)};setSpin(spin);
document.querySelectorAll('[data-z]').forEach(b=>b.onclick=()=>{press(b.parentNode,b);goal={...VIEW[b.dataset.z]}});document.querySelectorAll('[data-m]').forEach(b=>b.onclick=()=>{press(b.parentNode,b);setMode(b.dataset.m)});sp.onclick=()=>setSpin(!spin);
const M=document.querySelector('main');let dr=null;M.onpointerdown=e=>{dr=[e.clientX,e.clientY,az,tilt];setSpin(false);M.setPointerCapture(e.pointerId)};M.onpointermove=e=>{if(!dr)return;az=dr[2]-(e.clientX-dr[0])*.5;tilt=Math.max(-.3,Math.min(1.2,dr[3]+(e.clientY-dr[1])*.005))};M.onpointerup=M.onpointercancel=()=>dr=null;
M.addEventListener('wheel',e=>{e.preventDefault();const c=e.target.closest('canvas');if(!c)return;const b=c.getBoundingClientRect(),u=(e.clientX-b.left)/b.width,v=(e.clientY-b.top)/b.height,w=Math.max(70,Math.min(S,goal.w*Math.exp(e.deltaY*.0015))),k=goal.w-w;goal={x:Math.max(0,Math.min(S-w,goal.x+u*k)),y:Math.max(0,Math.min(S-w,goal.y+v*k)),w}},{passive:false});
window.addEventListener('keydown',e=>{if(e.key=='ArrowLeft'||e.key=='ArrowRight'){setSpin(false);az+=e.key=='ArrowLeft'?-5:5}});
const h=new URLSearchParams(location.hash.slice(1));if(h.has('az')){setSpin(false);az=+h.get('az')}if(h.get('z')){goal={...VIEW[h.get('z')]};view={...goal}}if(h.get('m'))mode=h.get('m');
</script></html>
