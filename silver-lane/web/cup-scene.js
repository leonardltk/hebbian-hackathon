import * as T from "./assets/three.js";
import {buildStage} from "./scene.js";
import {cup,lid,pill,discard} from "./object-scene.js";
import {appearance} from "./object-profile.js";
import {clamp} from "./cup-physics.js";
import {heldPose} from "./cup-motion.js";

const V=(...coords)=>new T.Vector3(...coords);
const group=(parent)=>{const g=new T.Group();parent.add(g);return g;};
const PI=Math.PI;
const palette=appearance();
const pos=({x,y,z=0})=>V(.001*x,.001*y,.001*z);
function plate(parent,size,at,color){
 const mesh=new T.Mesh(new T.BoxGeometry(...size),new T.MeshStandardMaterial({color,roughness:.61}));
 mesh.position.set(...at);
 mesh.castShadow=mesh.receiveShadow=true;
 parent.add(mesh);
 return mesh;
}

// Original geometric proxy, in mm. One pad is fixed and one opens.
// The mount follows wrist roll. Its lens is illustrative and uncalibrated.
function assembly(rotor){
 const hand=group(rotor);
 hand.scale.setScalar(.001);
 const ivory=0xe3e7e3,light=0xf7f6e9,grey=0x353b3e,board=0x27413c;
 plate(hand,[49,43,9],[1,0,-4.5],ivory);
 for(const side of [-1,1]) {
   plate(hand,[6,41,34],[side*22,0,-23],ivory);
   plate(hand,[42,5,32],[1,side*19,-23],ivory);
 }
 plate(hand,[42,40,7],[1,0,-41],ivory);
 const hub=group(hand);
 hub.position.set(-.777061,.848136,-106.683131);
 function finger(sign){
   const pad=group(hub);
   plate(pad,[8,17,36],[4*sign,0,18.5],light);
   plate(pad,[10,20,8],[5*sign,0,35],grey);
   for(let i=0;i<6;i++)plate(pad,[1,16,1.2],[.25*sign,0,3+4.4*i],ivory);
   plate(pad,[10,9,31],[7*sign,0,50],ivory).rotation.y=sign*.09;
   plate(pad,[11,9,10],[8*sign,0,63],ivory);
   return pad;
 }
 const fixed=finger(-1),moving=finger(1);
 const mount=group(hand);
 plate(mount,[17,37,6],[2,35,0],ivory);
 plate(mount,[33,11,6],[2,53,0],ivory);
 const camera=group(mount);
 camera.position.set(2.711747,71.420501,2.218447);
 camera.rotation.x=2.705260341;
 plate(camera,[38,38,2],[0,0,0],board);
 plate(camera,[17,17,8],[0,0,5],grey);
 plate(camera,[15,6,5],[0,13,-3],0xddd8b6);
 for(const [r,z,color] of [[7.1,11.5,0x161719],[5,15.4,0x42638c]]){
  const lens=new T.Mesh(new T.CylinderGeometry(r,r,r===5?1:6,32),new T.MeshStandardMaterial({color,roughness:.3}));
  lens.rotation.x=PI/2;
  lens.position.z=z;
  camera.add(lens);
 }
 for(const side of [-1,1]) for(const edge of [-1,1])
    plate(camera,[2.5,2.5,1],[side*16,edge*16,1.5],0xd4d2bc);
 return {camera,hub,adjust(d,gap){
   fixed.position.x=-d.width/2;moving.position.x=gap-d.width/2;
 }};
}
function pathLine(parent,points,colour,opacity){
 const line=new T.Line(new T.BufferGeometry().setFromPoints(points),
    new T.LineBasicMaterial({color:colour,opacity,transparent:true,depthWrite:false}));
 parent.add(line);
 return line;
}
function idle(bench){
 return {q:bench.qReady,body:heldPose(bench.qPick),gap:bench.d.width+11,stage:"Ready"};
}

export async function cupScene(canvas,onMove){
 const stage=await buildStage(canvas,true);
 if(!stage)return flatScene(canvas,onMove);
 const {camera,scene,renderer,rotors}=stage;
 const gripper=assembly(rotors[4]);
 const stand=group(scene),targetMesh=group(scene),body=group(scene),track=group(scene),outline=group(scene);
 for(const g of [stand,targetMesh,body])g.scale.setScalar(.001);
 const shape=group(body);
 shape.rotation.z=PI/2;
 const home=()=>[-.18,.54,1];
 let [az,el,zoom]=home();
 let view="desk",bench,target,frame,drag,active=false,trail;
 const ray=new T.Raycaster();
 const label=document.getElementById("target-label");
 const rimPoint=()=>pos({...target,z:bench.d.height});
 function cameraPose(){
   if(!bench||!canvas.clientWidth)return;
   const ratio=canvas.clientWidth/canvas.clientHeight;
   camera.aspect=ratio;
   camera.up.set(0,0,1);
   camera.fov=26;
   camera.near=.003;
   if(view==="wrist"){
      const board=gripper.camera;
      const eye=board.localToWorld(V(0,0,16.05));
      const axis=board.localToWorld(V(0,0,116)).sub(eye).normalize();
      camera.position.copy(eye);
      camera.up.copy(board.localToWorld(V(0,-1,16.05)).sub(eye).normalize());
      camera.lookAt(eye.clone().add(axis));
      camera.near=.002;
      camera.fov=Math.max(63,80/Math.max(1,ratio*.86));
   }else{
     let aim=V(.207,0,.104),w=.73,h=.46;
     if(view==="top"){aim.z=.038;h=.365;}
     if(view==="rim"){
       aim=pos({...target,z:bench.d.height*.75});
       w=h=Math.max(.2,bench.d.outside*.0027,bench.d.height*.0021);
     }
     if(view==="lid"){
       aim=pos({...bench.lid,z:bench.d.deck+14});
       w=h=Math.max(.146,bench.d.lid*.0021);
     }
     const distance=Math.max(h,w/ratio)*zoom/(2*Math.tan(camera.fov*PI/360));
     camera.position.copy(aim).addScaledVector(V(sin(az)*cos(el),-cos(az)*cos(el),sin(el)),distance);
     camera.lookAt(aim);
   }
   camera.updateProjectionMatrix();
   camera.updateMatrixWorld();
 }
 function draw(){
   if(!bench||!frame||!canvas.clientWidth)return;
   cameraPose();
   renderer.render(scene,camera);
   const pt=rimPoint().project(camera);
   const show=view==="desk"||view==="top";
   label.hidden=!show||abs(pt.x)>.91||pt.y>.67;
   label.style.left=(pt.x+1)*50+"%";
   label.style.top=(1-pt.y)*canvas.clientHeight*.5-(view==="top"?40:33)+"px";
   label.querySelector("span").textContent=Math.round(target.x)+" mm";
 }
 function pose(f){
   frame=f;
   rotors.slice(0,5).forEach((link,i)=>link.rotation.z=f.q[i]);
   gripper.adjust(bench.d,f.gap);
   body.position.copy(pos(f.body));
   body.rotation.set(0,f.body.roll,f.body.heading,"ZYX");
 }
 function setTarget(t){
   target=t;
   targetMesh.position.copy(pos(t));
   outline.position.copy(pos(t));
 }
 function set(next,t){
   if(bench!==next){
     bench=next;
     for(const g of [stand,targetMesh,shape,outline])discard(g);
     cup(targetMesh,bench.d,palette);
     lid(stand,bench.d,palette);
     pill(shape,bench.d,palette,true);
     stand.position.copy(pos(bench.lid));
     const r=bench.d.outside*.0005+.009;
     for(let i=0;i<4;i++){
       const arc=Array.from({length:26},(_,j)=>{
          const a=i*PI/2+.24+j*.042;
          return V(r*cos(a),r*sin(a),.00015);
       });
       pathLine(outline,arc,0xc3fa50,.88);
     }
   }
   setTarget(t);
   active=false;trail=null;discard(track);pose(idle(bench));draw();
 }
 function show(m,t,lock=false){
   active=lock;
   const f=m.frame(t);
   pose(f);
   if(!trail||trail.motion!==m){
      discard(track);
      const points=Array.from({length:91},(_,i)=>pos(m.frame(m.releaseAt+m.flight.stop*i/90).body));
      trail={motion:m,line:pathLine(track,points,m.flight.hit?0xc5ff6d:0xffad78,.96)};
   }
   trail.line.geometry.setDrawRange(0,Math.round(90*clamp((t-m.releaseAt)/m.flight.stop,0,1))+1);
   draw();
   return f.stage;
 }
 function resize(){
   if(!canvas.clientHeight)return;
   renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);draw();
 }
 function point(e,z){
   const r=canvas.getBoundingClientRect();
   ray.setFromCamera(new T.Vector2(2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height),camera);
   return ray.ray.intersectPlane(new T.Plane(V(0,0,1),-.001*z),V());
 }
 function grab(e){
    if(active||!bench||!["desk","top"].includes(view))return null;
    for(const z of [bench.d.height,bench.d.height*.5,0]){
      const a=point(e,z);
      if(a&&hypot(a.x-target.x*.001,a.y-target.y*.001)<bench.d.outside*.0005+.014)return a;
    }
    return null;
 }
 canvas.onpointerdown=e=>{
   if(!bench||view==="wrist"||e.button!==0)return;
   const p=grab(e);
   drag={x:e.clientX,y:e.clientY,p,origin:target,az,el};
   canvas.setPointerCapture(e.pointerId);
 };
 canvas.onpointermove=e=>{
   if(!drag){canvas.style.cursor=grab(e)?"move":view==="wrist"?"default":"grab";return}
   if(drag.p){
     const p=point(e,drag.p.z*1000);
     if(p) setTarget({x:clamp(Math.round(drag.origin.x+1000*(p.x-drag.p.x)),300,450),
       y:clamp(Math.round(drag.origin.y+1000*(p.y-drag.p.y)),-80,80)});
   }else{
     az=drag.az-(e.clientX-drag.x)*.008;
     el=clamp(drag.el+(e.clientY-drag.y)*.008,.08,PI/2-.0001);
   }
   draw();
 };
 canvas.onpointerup=()=>{
    const changed=drag?.p && (drag.origin.x!==target.x || drag.origin.y!==target.y);
    drag=null;
    if(changed)onMove(target);
 };
 canvas.onpointercancel=canvas.onlostpointercapture=()=>{
    if(drag?.p){setTarget(drag.origin);draw()}
    drag=null;
 };
 canvas.onwheel=e=>{
   if(!e.ctrlKey)return;
   e.preventDefault();zoom=clamp(zoom*Math.exp(e.deltaY*.003),.5,1.65);draw();
 };
 canvas.onkeydown=e=>{
    if(!["ArrowRight","ArrowLeft","ArrowUp","ArrowDown"].includes(e.key))return;
    e.preventDefault();
    az+=e.key==="ArrowRight"?.125:e.key==="ArrowLeft"?-.125:0;
    el=clamp(el+(e.key==="ArrowUp"?.09:e.key==="ArrowDown"?-.09:0),.08,PI/2-.0001);draw();
 };
 new ResizeObserver(resize).observe(canvas);
 canvas.addEventListener("webglcontextrestored",resize);
 resize();
 return {set,show,view(name){
    view=name;
    [az,el,zoom]=name==="top"?[0,PI/2-.0001,1]:name==="rim"?[.3,1.04,1]:name==="lid"?[-.64,.62,1]:home();
    draw();
 }};
}
const {sin,cos,abs,hypot}=Math;

// Kiosks without WebGL retain the same scoring and trajectory in plan view.
function flatScene(canvas,onMove){
 const g=canvas.getContext("2d");
 let t,b,locked=false;
 document.getElementById("view-controls").hidden=true;
 document.getElementById("drag-tip").textContent="Top view · Click to move the cup";
 document.getElementById("target-label").hidden=true;
 function draw(f){
   const {d}=b;
   canvas.width=1200;canvas.height=700;
   g.setTransform(2,0,0,-2,94,350);
   g.fillStyle="#21272d";g.fillRect(-47,-175,600,350);
   const circle=(x,y,r,color)=>{g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,2*PI);g.fill()};
   circle(t.x,t.y,d.outside/2,"#f9edd1");
   circle(t.x,t.y,d.inside/2,"#957662");
   circle(b.lid.x,b.lid.y,d.lid/2,palette.lid);
   circle(b.lid.x,b.lid.y,d.lidInner/2,"#834276");
   const grasp=heldPose(f.q);
   g.lineCap="round";g.strokeStyle="#bbbfc4";g.lineWidth=24;
   g.beginPath();g.moveTo(10,0);g.lineTo(grasp.x*.47,grasp.y*.4);g.lineTo(grasp.x-25,grasp.y);g.stroke();
   circle(10,0,33,"#ddd");circle(10,0,20,"#222");
   g.save();g.translate(f.body.x,f.body.y);g.rotate(f.body.heading);
   g.fillStyle=palette.pill;g.strokeStyle="#ffb697";g.lineWidth=1;
   g.beginPath();g.roundRect(-d.width/2,-d.length/2,d.width,d.length,d.width/2);g.fill();g.stroke();g.restore();
 }
 canvas.onclick=e=>{if(t&&!locked)onMove({x:clamp(Math.round(e.offsetX/canvas.clientWidth*600-47),300,450),y:clamp(Math.round(175-e.offsetY/canvas.clientHeight*350),-80,80)})};
 return {set(bench,target){b=bench;t=target;locked=false;draw(idle(b))},
 show(m,time,lock){locked=lock;const f=m.frame(time);draw(f);return f.stage},view(){}};
}

