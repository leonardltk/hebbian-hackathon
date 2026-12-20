import { clamp } from "./cup-physics.js";
import { trial, setup } from "./cup-motion.js";

export const initialTarget=setup().earlier;
const range=(n,lo,hi)=>Number.isFinite(n)&&n>=lo&&n<=hi;
const round=(n,places=1)=>+n.toFixed(places);
export const exercises=["throw","place"];
export function targetAt({x,y}){
  if(!range(x,300,450)||!range(y,-80,80)) throw Error("Keep the cup centre within the virtual desk.");
  return {x,y};
}
export function start(){
 return {v:1,exercise:"throw",round:1,epoch:1,records:[],key:null,centred:false,layout:"earlier",
         target:{...initialTarget},override:null};
}
export function current(s){return s.records.filter(t=>t.round===s.round)}
export function newRound(s,reset=false){
 if(current(s).length)s.round++;
 if(reset)s.epoch++;
 s.override=null;
}
export function align(s,bench) {
 const key=JSON.stringify([bench.d,bench.centred]);
 if(s.key!==key){
   newRound(s,true);
   s.key=key;s.centred=bench.centred;
   if(s.layout==="earlier"){
     const {x,y}=bench.earlier;
     if(range(x,300,450)&&range(y,-80,80))s.target={x,y};
     else s.layout="manual";
   }
 }
}
export function bounds(exercise){
 return exercise==="place" ? [["trimX","Range correction · mm",-40,40],["trimY","Lateral correction · mm",-35,35]]
 : [["speed","Virtual swing · rad/s",.35,1.8],["release","Opening starts · % of swing",25,68],["aim","Virtual pan · °",-12,12]];
}
export function parameters(exercise,raw){
 if(!exercises.includes(exercise))throw Error("Select an exercise.");
 const plan={exercise,kind:exercise};
 for(const [key,label,lo,hi] of bounds(exercise)){
   if(!range(raw[key],lo,hi))throw Error("Check "+label+".");
   plan[key]=raw[key];
 }
 return plan;
}
export function restored(s){
 if(!s||s.v!==1||!Number.isSafeInteger(s.round)||s.round<1||!Number.isSafeInteger(s.epoch)
    ||!exercises.includes(s.exercise)||!Array.isArray(s.records)||typeof s.centred!=="boolean")throw Error("Invalid saved simulation.");
 s.target=targetAt(s.target);
 if(s.override)s.override=parameters(s.exercise,s.override);
 for(const r of s.records){
   if(!r?.target||!r.plan||!Number.isSafeInteger(r.round)||!Number.isSafeInteger(r.epoch)||
      typeof r.hit!=="boolean" || !Number.isFinite(r.target.inside) || !Number.isFinite(r.target.height)
      ||r.point!==null&&(!Array.isArray(r.point)||r.point.length!==2||!r.point.every(Number.isFinite)||![r.error,r.dx,r.dy].every(Number.isFinite)))throw Error("Invalid saved attempt.");
   parameters(r.plan.exercise,r.plan);
 }
 if(current(s).length>10)throw Error("Invalid scorecard.");
 return s;
}
// The feedback loop sees only the completed attempt's projected rim-plane
// error. The simulated release function never receives the cup to steer a toss.
export function recommend(s){
 const exercise=s.exercise;
 if(s.override)return parameters(exercise,s.override);
 const history=s.records.filter(r=>r.epoch===s.epoch&&r.plan.exercise===exercise);
 const last=history.at(-1);
 if(!last)return parameters(exercise,exercise==="place"?{trimX:0,trimY:0}:{speed:.68,release:32,aim:0});
 const p=last.plan;
 const step=(value,bound)=>clamp(value,-bound,bound);
 if(!last.point)return parameters(exercise,exercise==="place"?p:{...p,release:Math.min(68,p.release+5)});
 const same=history.slice(-4).filter(r=>r.point && bounds(exercise).every(([k])=>r.plan[k]===p[k]));
 const mean=(k,i)=>same.reduce((a,r)=>a+r.point[i]-r.target[k],0)/same.length;
 if(exercise==="place"){
   const dx=mean("x",0),dy=mean("y",1);
   if(Math.hypot(dx,dy)<3) return parameters(exercise,p);
   return parameters(exercise,{
     trimX:round(clamp(p.trimX-step(.8*dx,12),-40,40)),
     trimY:round(clamp(p.trimY-step(.8*dy,12),-35,35))});
 }
 const dx=mean("x",0)+same.reduce((a,r)=>a+r.target.x,0)/same.length-s.target.x;
 const dy=mean("y",1)+same.reduce((a,r)=>a+r.target.y,0)/same.length-s.target.y;
 if(Math.hypot(dx,dy)<4 && last.hit)return parameters(exercise,p);
 return parameters(exercise,{
   speed:round(clamp(p.speed-step(dx*.006,.20),.35,1.8),3),
   release:round(clamp(p.release-step(dx*.16,4),25,68)),
   aim:round(clamp(p.aim+step(dy*.12,2),-12,12))});
}
export function describe(p){
 return p.exercise==="place" ? "Drop correction "+p.trimX+" mm forward · "+p.trimY+" mm left"
 : p.speed.toFixed(2)+" rad/s · "+p.release+"% release · "+p.aim+"° pan";
}
export function simulate(s,bench,measured){
 if(current(s).length>=10) throw Error("Start a new round first.");
 const plan=recommend(s);
 const index=s.records.filter(r=>r.epoch===s.epoch&&r.plan.exercise===s.exercise).length+1;
 const motion=trial(bench,s.target,plan,index),f=motion.flight;
 const point=f.point?.map(x=>round(x,3))??null;
 const dx=point?round(point[0]-s.target.x):null,dy=point?round(point[1]-s.target.y):null;
 const {height,inside,outside}=bench.d;
 const row={round:s.round,epoch:s.epoch,index,source:"browser simulation",layout:s.layout,plan,
   target:{...s.target,height,inside,outside},measured:{...measured},model:{...bench.d},centred:bench.centred,
   point,section:f.section,dx,dy,error:point?round(Math.hypot(dx,dy)):null,
   hit:f.hit,outcome:f.outcome,contact:f.contact,
   sampledGap:f.margin===null?null:round(f.margin),impact:f.impact.map(n=>round(n,2)),
   summary:describe(plan),time:new Date().toISOString()};
 return {row,motion};
}
export function accept(s,row){
 if(row.epoch!==s.epoch||row.round!==s.round||row.plan.exercise!==s.exercise||
   current(s).length>=10||s.records.some(t=>t.epoch===row.epoch&&t.index===row.index&&t.plan.exercise===row.plan.exercise))throw Error("This attempt is already recorded or belongs to another round.");
 s.records.push(row);s.override=null;
}
