// Display-only model. All coordinates are in an invented virtual desk frame.
// Nothing here reads a robot, emits jobs, or consumes measured joint state.
import {airborne,clamp,evaluateFlight} from "./cup-physics.js";
import {geometry,appearance,earlierSpacing} from "./object-profile.js";
const {sin,cos,atan2,hypot,acos,sqrt,PI,abs}=Math;
const rad=PI/180;
const ease=t=>{const a=clamp(t,0,1);return a*a*(3-2*a)};
const mix=(a,b,t)=>a.map((x,i)=>x+(b[i]-x)*t);
const profile=appearance();
// Nominal SO-101 geometry reduced to the swing plane, using the soft
// assembly's tool origin. Wrist roll is set to level the crosswise pill.
const BASE=38.8353,SHOULDER=30.3992,Z=116.6,DISTAL=61.1+106.683131,
 HEIGHT=-.777061,SIDE=-18.2778+18.1+.848136,LEVEL=.0486795;
const l1=hypot(28,112.57),l2=hypot(134.9,5.2);
const phi1=atan2(112.57,28),phi2=atan2(5.2,134.9);
export function heldPose(q){
 const [pan,a,b,c]=q,pitch=a+b+c;
 const r=SHOULDER+l1*cos(phi1-a)+l2*cos(phi2-a-b)+DISTAL*cos(pitch)+HEIGHT*sin(pitch);
 return { x:BASE+cos(pan)*r+sin(pan)*SIDE, y:-sin(pan)*r+cos(pan)*SIDE,
 z:Z+l1*sin(phi1-a)+l2*sin(phi2-a-b)-DISTAL*sin(pitch)+HEIGHT*cos(pitch), heading:-pan,roll:pitch-PI/2 };
}
function visualPose(x,y,z,pitch){
 const r=sqrt((x-BASE)**2+y*y-SIDE*SIDE),pan=atan2(SIDE,r)-atan2(y,x-BASE);
 const u=r-SHOULDER-DISTAL*cos(pitch)-HEIGHT*sin(pitch);
 const v=z-Z+DISTAL*sin(pitch)-HEIGHT*cos(pitch);
 const bend=acos((u*u+v*v-l1*l1-l2*l2)/(2*l1*l2));
 const angle=atan2(v,u)+atan2(l2*sin(bend),l1+l2*cos(bend));
 const a=phi1-angle,b=phi2-a-angle+bend,c=pitch-a-b;
 if(![a,b,c,pan].every(Number.isFinite)||abs(a)>1.7453||abs(b)>1.69||abs(c)>1.658||abs(pan)>1.91)return null;
 return [pan,a,b,c,LEVEL];
}
function reach(x,y,z){
 for(let i=0;i<84;i++){
   const q=visualPose(x,y,z,1.48-i*.02);
   if(q && abs(q[3])<1.55)return q;
 }
 throw Error("That cup position or height is out of reach in this model.");
}
export function setup(values={},centred=false){
 const d=geometry(values);
 if(d.height<12 || d.height>180 || d.outside>160 || d.lid>125 || d.inside<d.outside*.66||d.width>36||d.thickness>35||d.lidRim>38||d.length>70)throw Error("These dimensions exceed the range of this virtual desk. Check the model in millimetres.");
 const pickup={x:230,y:SIDE,z:d.deck+d.thickness/2};
 const offset=centred?0:d.lidOffset;
 const angle=atan2(profile.offY,profile.offX);
 const lid={x:pickup.x-offset*cos(angle),y:pickup.y-offset*sin(angle)};
 const [dx,dy]=earlierSpacing();
 const earlier={x:Math.round(lid.x+dx*d.lid),y:Math.round(lid.y+dy*d.lid)};
 const gap=d.lidInner/2-hypot(pickup.x-lid.x,abs(pickup.y-lid.y)+(d.length-d.width)/2)-d.width/2;
 if(gap<0)throw Error("The pill overlaps the raised edge. Centre it in the simulation or check the lid dimensions.");
 const qPick=visualPose(pickup.x,pickup.y,pickup.z,PI/2);
 const qReady=visualPose(pickup.x,pickup.y,Math.max(49,pickup.z+22),PI/2);
 if(!qPick||!qReady)throw Error("The lid is too high for the model’s pickup pose.");
 return {d,lid,pickup,gap,qPick,qReady,centred,earlier};
}
function noise(n){
 let state=(13797+Math.imul(n,19583))>>>0;
 const rand=()=>((state=(Math.imul(1664525,state)+1013904223)>>>0)+.5)/4294967296;
 return ()=>sqrt(-2*Math.log(rand()))*cos(2*PI*rand());
}

export function trial(bench,target,plan,index){
 const g=noise(index),{d,lid,pickup,qReady,qPick}=bench;
 const drop=plan.exercise==="place";
 if(hypot(lid.x-target.x,lid.y-target.y)<(d.lid+d.outside)/2+2)throw Error("The cup and lid overlap. Move the cup farther from the lid.");
 let start,end,duration,open;
 if(drop){
    // A stationary release and a simulated mounting bias for the learner.
    const z=d.height+Math.max(49,d.length*.75+18);
    const x=target.x+plan.trimX-13+g()*2.5,y=target.y+plan.trimY+16+g()*2.4;
    start=reach(253,0,z+18);
    end=reach(x,y,z);
    duration=1.05;
    open=duration+.09;
 }else{
    const pan=(plan.aim-3.7+g()*.68)*rad;
    start=[pan,-.39,.36,1.21,LEVEL];
    end=[pan,.47,-.8,.15,LEVEL];
    duration=1.5*1.16/plan.speed;
    let lo=0,hi=1;
    for(let i=0;i<24;i++){
      const m=(lo+hi)/2;
      if(ease(m)<plan.release/100)lo=m;else hi=m;
    }
    open=(lo+hi)/2*duration;
 }
 const delay=drop?.065:clamp(.046+g()*.009,.019,.079);
 const detach=open+delay;
 const swing=t=>mix(start,end,ease(t/duration));
 const sample=t=>heldPose(swing(t));
 const p=sample(detach),before=sample(detach-.001),after=sample(detach+.001);
 const gain=drop?0:clamp(.91+g()*.017,.83,.99);
 const release={origin:[p.x,p.y,p.z],velocity:["x","y","z"].map(k=>gain*(after[k]-before[k])/.002),
   heading:p.heading,roll:p.roll,spin:gain*(after.roll-before.roll)/.002};
 const flight=evaluateFlight(d,target,release);
 const down=.42,close=.21,up=.42,carry=drop?.72:.49;
 const swingAt=down+close+up+carry,releaseAt=swingAt+detach;
 const rest=heldPose(qPick);
 function frame(time){
   let q,stage,gap=d.width,body;
   const wide=d.width+11;
   if(time<down){
     stage="Approach";gap=wide;
     const z=heldPose(qReady).z*(1-ease(time/down))+pickup.z*ease(time/down);
     q=visualPose(pickup.x,pickup.y,z,PI/2);
     body=rest;
   }else if(time<down+close){
     stage="Grip";q=qPick;gap=wide-11*ease((time-down)/close);body=rest;
   }else if(time<down+close+up){
     stage="Lift";
     const z=pickup.z+(heldPose(qReady).z-pickup.z)*ease((time-down-close)/up);
     q=visualPose(pickup.x,pickup.y,z,PI/2);
   }else if(time<swingAt){
     stage=drop?"Raise":"Wind-up";
     q=mix(qReady,start,ease((time-down-close-up)/carry));
   }else{
     const t=time-swingAt;
     q=swing(t);
     gap+=21*ease((t-detach)/.105);
     stage=drop?"Transfer":"Swing";
     if(t>=detach-1e-9){
       const elapsed=clamp(t-detach,0,flight.stop);
       stage=elapsed>=flight.stop-1e-8 ? flight.outcome : "In flight";
       body=airborne(release,elapsed);
     }
   }
   return {q,gap,stage,body:body||heldPose(q)};
 }
 const endTime=releaseAt+flight.stop;
 return {flight,frame,releaseAt,swingAt,endTime,release,drop,delay,gripAt:down+close-.002};
}
