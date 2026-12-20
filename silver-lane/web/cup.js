import {icons,Q,label,metrics,n2,chart} from "./display.js";
import {fields,validate} from "./object-model.js";
import {readDimensions,storageKey,geometry} from "./object-profile.js";
import {setup,trial} from "./cup-motion.js";
import {cupScene} from "./cup-scene.js";
import {start,align,current,newRound,parameters,bounds,recommend,simulate,describe,accept,restored,targetAt} from "./cup-session.js";

icons();
const key="throw-again-cup-sim-v1";
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const fmt=x=>Number(x.toFixed(1)).toString();
const buttons=s=>Array.from(document.querySelectorAll(s));
let s=start(),values=readDimensions(),bench,scene,motion,busy=false,auto=false,all=false,view="desk",problem="",sessionOnly=false;
const quick=Q("quick");
quick.checked=matchMedia("(prefers-reduced-motion: reduce)").matches;
function warn(msg){
 Q("notice").hidden=!msg;
 Q("notice").querySelector("span").textContent=msg||"";
}
Q("notice").querySelector("button").onclick=()=>warn("");
function save(){
 try {localStorage.setItem(key,JSON.stringify(s));}
 catch { sessionOnly=true; }
}
try{
 const record=localStorage.getItem(key);if(record)s=restored(JSON.parse(record));
}catch {warn("The saved cup session could not be restored. Starting a new scorecard.");}
function setView(next){
 view=next;
 for(const b of buttons("[data-view]"))b.setAttribute("aria-pressed",String(b.dataset.view===view));
 scene?.view(view);
 Q("drag-tip").textContent=view==="wrist"?"Virtual wrist · uncalibrated":view==="desk"||view==="top"?"Drag cup or orbit":"Drag to orbit";
}
function loadBench(restore=false){
 problem="";motion=null;
 try{
    const b=setup(values,s.centred);
    align(s,b);
    bench=b;scene.set(bench,s.target);
    const prev=current(s).at(-1);
    if(restore&&prev)motion=trial(bench,prev.target,prev.plan,prev.index);
    if(motion)seek(1);
 }catch(e){
    bench=null;problem=e.message;warn(problem);
 }
}
function crossingText(r){
 if(!r)return "";
 const end=r.outcome==="Entry" ? "Cleared the opening" : r.outcome==="Rim" ? "Touched the lip" : r.outcome==="Wall" ? "Hit the outside wall" : r.outcome==="Low" ? "Fell below rim height" : "Missed the cup";
 if(!r.point)return end+".";
 const part=(n,positive,negative)=>Math.abs(n)<.5?"":Math.round(Math.abs(n))+" mm "+(n>0?positive:negative);
 const delta=[part(r.dx,"long","short"),part(r.dy,"left","right")].filter(Boolean).join(", ");
 return end+". Projected crossing "+(delta||"on centre")+".";
}
function render(){
 const round=current(s),last=round.at(-1),hits=round.filter(t=>t.hit).length,
   done=round.length>=10,place=s.exercise==="place";
 const d=bench?.d||geometry(values);
 const n=Object.keys(values).length;
 const plan=recommend(s);
 const status=busy ? "Playing" : problem?"Check setup":done?"Round complete":place?"Pick & place":"Simulated toss";
 if(!busy)Q("status").textContent="Virtual SO-101";
 Q("stage").textContent=status;
 Q("next-title").textContent=problem?"Check dimensions":done?hits+" of 10 entries":(place?"Place ":"Toss ")+n2(round.length+1);
 Q("next-note").textContent=problem || (done ? "A clean entry clears the entire lip. Replay the last attempt or move the cup for a new round." :
 last?crossingText(last):place?"Lift the pill from the lid, carry it over the cup and release it from rest.":"Lift the pill from the recessed lid and toss it through the opening. The whole pill has to clear the lip.");
 Q("pill-mm").textContent=fmt(d.length);Q("height-mm").textContent=fmt(d.height);Q("cup-mm").textContent=fmt(d.inside);
 Q("advice").textContent=(s.override?"Manual · ":"")+describe(plan)+".";
 Q("basis").textContent=(s.layout==="earlier"?"Earlier desk estimate · ":"Custom layout · ")+(n===fields.length?"Entered dimensions":n?"Mixed scale · "+n+" of "+fields.length+" entered":"Assumed scale · 60 mm lid, 76 mm cup")+
 " · "+(s.centred?"Centred pill":fmt(d.lidOffset)+" mm off-centre")+(sessionOnly?" · This tab only":"");
 for(const b of buttons("[data-exercise]")){
   b.setAttribute("aria-pressed",String(s.exercise===b.dataset.exercise));b.disabled=busy;
 }
 for(const id of ["dimensions","edit-profile","edit-cup","edit-plan","reset","export","replay","scrub","at-grip","at-rim"])Q(id).disabled=busy;
 Q("edit-plan").disabled=busy||!bench;
 Q("primary").disabled=busy||!bench||!scene;
 Q("auto").disabled=(!auto&&busy)||!bench||!scene;
 label(Q("primary"),done?"reset":"play",busy?"Simulating…":done?"Next round":place?"Simulate placement":"Simulate toss");
 label(Q("auto"),auto?"pause":"fast",auto?"Pause after attempt":done?"Run another round":"Run a round");
 Q("film").hidden=!motion;
 Q("drag-tip").hidden=!!motion;
 Q("at-rim").disabled=busy||!motion||motion.flight.cross===null;
 metrics({...s,mode:"cup",target:d,hits,drops:0},all);
 if(problem)Q("result").textContent="Setup changed";
}
function move(t){
 if(busy)return;
 try{
   const target=targetAt(t);
   if(target.x===s.target.x&&target.y===s.target.y)return;
   if(bench&&Math.hypot(bench.lid.x-target.x,bench.lid.y-target.y)<(bench.d.lid+bench.d.outside)/2+2)throw Error("The cup and lid overlap.");
   newRound(s);s.target=target;s.layout=bench?.earlier.x===target.x&&bench.earlier.y===target.y?"earlier":"manual";motion=null;
   if(bench)scene.set(bench,target);
   save();render();warn("");
 }catch(e){if(bench)scene.set(bench,s.target);warn(e.message);}
}
function seek(u,lock=false){
 if(!motion)return;
 const unit=Math.max(0,Math.min(1,u));
 Q("scrub").value=Math.round(unit*1000);
 const stage=scene.show(motion,unit*motion.endTime,lock);
 Q("status").textContent=stage;
 Q("scrub").setAttribute("aria-valuetext",stage+" · "+(unit*motion.endTime).toFixed(2)+" s");
}
function runFilm(fast=false){
 if(fast||quick.checked&&auto){seek(1,true);return wait(115)}
 const wallStart=performance.now(),approach=motion.releaseAt/(auto?3.5:1.6),air=auto?.49:1.05;
 return new Promise((resolve,reject)=>{
   function tick(now){
    try{
     const dt=(now-wallStart)/1000;
     const t=dt<=approach?motion.releaseAt*dt/approach:motion.releaseAt+motion.flight.stop*(dt-approach)/air;
     seek(t/motion.endTime,true);
     if(t<motion.endTime) requestAnimationFrame(tick);
     else resolve();
    }catch(e){reject(e)}
   }
   requestAnimationFrame(tick);
 });
}
async function run(round=false,replay=false){
 if(busy||!bench||!scene)return;
 warn("");busy=true;auto=round;
 try{
   if(replay){
     render();await runFilm();return;
   }
   if(current(s).length>=10){
     newRound(s);motion=null;scene.set(bench,s.target);save();
     if(!round)return;
   }
   do{
     const attempt=simulate(s,bench,values);
     motion=attempt.motion;render();
     await runFilm(quick.checked&&!auto);
     accept(s,attempt.row);save();render();
     if(!auto||current(s).length>=10)break;
     await wait(quick.checked?20:320);
   }while(auto);
 }catch(e){
   warn(e.message);motion=null;scene.set(bench,s.target);
 }finally{
   auto=false;busy=false;render();
   if(motion)seek(1);
 }
}
Q("primary").onclick=()=>run();
Q("auto").onclick=()=>{if(auto){auto=false;render()}else run(true)};
Q("replay").onclick=()=>run(false,true);
Q("scrub").oninput=e=>seek(e.target.valueAsNumber/1000);
Q("at-grip").onclick=()=>{setView("lid");seek(motion.gripAt/motion.endTime)};
Q("at-rim").onclick=()=>{setView("rim");seek((motion.releaseAt+motion.flight.cross)/motion.endTime)};
for(const b of buttons("[data-view]"))b.onclick=()=>setView(b.dataset.view);
for(const b of buttons("[data-exercise]"))b.onclick=()=>{
 if(busy||b.dataset.exercise===s.exercise)return;
 newRound(s);s.exercise=b.dataset.exercise;motion=null;
 if(bench)scene.set(bench,s.target);
 save();render();
};
Q("all-records").onclick=()=>{all=!all;render()};
function modal(title,html,apply,caption="Apply"){
 const dialog=Q("modal");
 Q("dialog-title").textContent=title;
 Q("dialog-body").innerHTML=html;
 Q("form-error").hidden=true;
 Q("accept").textContent=caption;
 Q("edit-form").onsubmit=e=>{
   e.preventDefault();
   try{
    apply(new FormData(e.currentTarget));
    dialog.close();save();render();
   }catch(e){Q("form-error").textContent=e.message;Q("form-error").hidden=false;}
 };
 dialog.showModal();
}
Q("cancel").onclick=Q("close-dialog").onclick=()=>Q("modal").close();
const input=([name,title,min,max],value,placeholder="")=>`<label>${title}<input type="number" name="${name}" step="any" min="${min}" max="${max}" value="${value??""}" placeholder="${placeholder}" ${placeholder?"":"required"}></label>`;
Q("edit-cup").onclick=()=>{
 modal("Move the cup",`<p>Coordinates on the virtual desk, in millimetres. Positive lateral values move the cup left. A new position starts a fresh scorecard and retains feedback.</p>
 <div class="pair"><button type="button" class="thin" id="earlier">Earlier desk</button><button type="button" class="thin" id="farther">Longer toss</button></div>
 <small>The earlier layout estimates spacing from the lower paper edge and the lid in three clear USB frames. The origin and heading are illustrative.</small>
 <div class="pair">${input(["x","Range",300,450],s.target.x)}${input(["y","Lateral",-80,80],s.target.y)}</div>`,
 f=>move({x:+f.get("x"),y:+f.get("y")}),"Move cup");
 const fill=t=>{for(const k of ["x","y"]) Q("edit-form").elements.namedItem(k).value=t[k]};
 Q("earlier").disabled=!bench||bench.earlier.x<300||bench.earlier.x>450||Math.abs(bench.earlier.y)>80;
 Q("earlier").onclick=()=>fill(bench.earlier);
 Q("farther").onclick=()=>fill({x:408,y:-22});
};
Q("edit-plan").onclick=()=>{
 const plan=recommend(s),spec=bounds(s.exercise);
 modal("Adjust this simulation","<p>These values affect one virtual attempt. The next attempt uses its result.</p>"+
 spec.map(v=>input(v,plan[v[0]])).join(""),f=>{
   s.override=parameters(s.exercise,Object.fromEntries(spec.map(([k])=>[k,Number(f.get(k))])));
 },"Use once");
};
Q("reset").onclick=()=>modal("Start fresh?","<p>Archive this round and reset the simulated feedback. Earlier attempts remain available in the export.</p>",()=>{
 newRound(s,true);motion=null;if(bench)scene.set(bench,s.target);
},"Start fresh");
Q("edit-profile").onclick=Q("dimensions").onclick=()=>{
 const d=geometry(values);
 modal("Dimensions · mm",`<p>Enter only measured values. Grey placeholders are simulation assumptions. Heights start at the table. The offset is the distance between pill and lid centres.</p>
 <div class="dim-grid">${fields.map(spec=>input(spec,values[spec[0]],fmt(d[spec[0]]))).join("")}</div>
 <label class="check"><input name="centred" type="checkbox" ${s.centred?"checked":""}>Centre the pill for this simulation only</label>
 <p>Measurements are shared with the object study in this browser. Changing geometry starts a fresh simulation round.</p>`,
 f=>{
   const next=validate(Object.fromEntries(fields.filter(([k])=>f.get(k)!=="").map(([k])=>[k,+f.get(k)])));
   const centred=f.has("centred");
   setup(next,centred);
   values=next;s.centred=centred;
   try{localStorage.setItem(storageKey,JSON.stringify(values));}catch{sessionOnly=true}
   warn("");loadBench(true);
 },"Apply dimensions");
};
Q("export").onclick=()=>{
 const a=document.createElement("a");
 const data={kind:"throw-again/cup-simulation/1",units:"mm",note:"Virtual desk only. No hardware measurements, motion commands, poses or calibration. Points and pill sections are free-flight projections at rim height. Section heading is in radians. Impact is the simulated first contact. Entry does not predict retention.",
 measured:values,model:bench?.d,centreOverride:s.centred,virtualCup:s.target,records:s.records};
 a.download="cup-simulation.json";
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
new ResizeObserver(()=>chart(current(s),true)).observe(Q("graph"));
async function init(){
 try{
   scene=await cupScene(Q("scene"),move);
   loadBench(true);save();render();
   if(motion)seek(1);
 }catch(e){warn(e.message);}
}
init();
