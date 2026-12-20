import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {Group,Vector3} from "../web/assets/three.js";
import {setup,trial,heldPose} from "../web/cup-motion.js";
import {airborne,evaluateFlight,radialExtent,slice,opening} from "../web/cup-physics.js";
import {start,simulate,align,newRound,recommend,current,restored,accept,parameters,targetAt} from "../web/cup-session.js";
import {earlierSpacing} from "../web/object-profile.js";
const d={height:90,inside:60,outside:66,base:45,width:10,length:22,thickness:8};
const t={x:0,y:0};
const release=(x,y,z=152,heading=0,vx=0,vz=0)=>({origin:[x,y,z],velocity:[vx,0,vz],heading,roll:0,spin:0});
const fly=(...args)=>evaluateFlight(d,t,release(...args));
const near=(actual,expected,tolerance=1e-6)=>assert.ok(Math.abs(actual-expected)<tolerance,actual+" differs from "+expected);
test("a point inside the old square can hit a circular lip, as can an end of the pill",()=>{
 const centred=fly(0,0);
 assert.equal(centred.outcome,"Entry");
 assert.equal(centred.contact,"cup floor");
 assert.ok(centred.cross<centred.clearTime && centred.clearTime<centred.stop);
 near(centred.margin,19);
 assert.equal(fly(23,23).outcome,"Rim");
 assert.equal(fly(0,24).outcome,"Rim");
 assert.equal(fly(0,19).outcome,"Rim");
 assert.equal(fly(0,18.9).outcome,"Entry");
 assert.equal(fly(24,0).outcome,"Entry");
 assert.equal(fly(24,0,152,Math.PI/2).outcome,"Rim");
 assert.equal(fly(0,0,8).hit,false);
 assert.equal(fly(80,0).outcome,"Miss");
 assert.equal(fly(80,0,20).outcome,"Low");
 assert.equal(fly(80,0,20).point,null);
 const wall=fly(-56,0,75,0,373);
 assert.equal(wall.outcome,"Wall");
 assert.equal(wall.hit,false);
 assert.equal(wall.point,null);
 assert.equal(evaluateFlight({...d,inside:19},t,release(0,0)).hit,false);
});
test("the learner sees a projected crossing even when the lip intercepts flight",()=>{
 const f=fly(0,24);
 assert.ok(f.stop<f.cross);
 assert.ok(f.impact[2]>d.height);
 assert.deepEqual(f.point,[0,24]);
 assert.equal(f.clearTime,null);
 assert.equal(opening(d,t,{x:0,y:0,z:d.height+4.1,heading:0,roll:0}),null);
});
test("swept section bounds agree with a numerical capsule perimeter",()=>{
 for(const roll of [0,.35,-1.16,Math.PI/2]){
  for(const [x,y] of [[9,10],[-19,4],[4,0],[0,0],[22,30]]){
   const p={x,y,z:89,roll,heading:0},sec=slice(d,p,90);
   const actual=radialExtent(sec,x,y);
   const a=Math.abs(x+sec.shift),b=Math.abs(y);
   let far=0,nearBound=Infinity;
   for(let i=0;i<=5000;i++){
    const theta=i*Math.PI/10000;
    far=Math.max(far,Math.hypot(a+Math.cos(theta)*sec.rx,b+sec.half+Math.sin(theta)*sec.ry));
    nearBound=Math.min(nearBound,Math.hypot(Math.max(0,a-Math.cos(theta)*sec.rx),Math.max(0,b-sec.half-Math.sin(theta)*sec.ry)));
   }
   near(actual.near,nearBound,.001);near(actual.far,far,.001);
  }
 }
});
test("model estimates use the original lower edge and keep the two heights independent",()=>{
 const bench=setup(),c=setup({},true);
 near(Math.hypot(...earlierSpacing()),2.18,.02);
 near(Math.hypot(bench.lid.x-bench.pickup.x,bench.lid.y-bench.pickup.y),bench.d.lidOffset);
 assert.ok(bench.gap>0 && bench.gap<c.gap);
 assert.deepEqual(bench.earlier,{x:361,y:-34});
 assert.deepEqual(setup({height:119}).earlier,bench.earlier);
 assert.notDeepEqual(setup({lid:66}).earlier,bench.earlier);
 assert.throws(()=>setup({lidInner:36,lidOffset:14,length:22,width:10}));
 assert.throws(()=>setup({height:260}));
 const z=setup({deck:6,lidRim:14,thickness:9}).pickup.z;
 assert.equal(z,10.5);
});
test("ballistic release is independent of where the cup is placed",()=>{
 const b=setup(),p=recommend(start()),a=trial(b,{x:345,y:30},p,3),c=trial(b,{x:435,y:-48},p,3);
 assert.deepEqual(a.release,c.release);
 assert.deepEqual(a.flight.point,c.flight.point);
 assert.ok(a.release.velocity[0]>0 && a.release.velocity[2]>0);
 const drop=trial(b,b.earlier,parameters("place",{trimX:0,trimY:0}),1);
 assert.ok(drop.release.velocity.every(n=>n===0));
 const moved=trial(b,{x:402,y:20},parameters("place",{trimX:0,trimY:0}),1);
 near(moved.release.origin[0]-drop.release.origin[0],402-b.earlier.x);
 near(moved.release.origin[1]-drop.release.origin[1],20-b.earlier.y);
});
test("the rendered joint chain matches the virtual tool throughout both exercises",()=>{
 const parts=JSON.parse(readFileSync(new URL("../web/assets/arm.json",import.meta.url),"utf8"));
 const root=new Group(),rotors=[];
 let link=root;
 for(const part of parts.slice(1,6)){
  const axis=new Group();link.add(axis);axis.position.set(...part.xyz);
  axis.rotation.set(...part.rpy,"ZYX");
  link=new Group();axis.add(link);rotors.push(link);
 }
 for(const exercise of ["throw","place"]){
  const b=setup(),s=start();s.exercise=exercise;
  const m=trial(b,b.earlier,recommend(s),1);
  for(let i=0;i<=72;i++){
    const time=m.endTime*i/72;
    const f=m.frame(time);
    f.q.forEach((angle,i)=>{
      const [low,high]=parts[i+1].limits;
      assert.ok(angle>=low&&angle<=high);
      rotors[i].rotation.z=angle;
    });
    const world=link.localToWorld(new Vector3(-.000777061,.000848136,-.106683131)).multiplyScalar(1000);
    const p=heldPose(f.q);
    for(const k of ["x","y","z"])near(p[k],world[k],.012);
    if(time>=.63 && time<=m.releaseAt)assert.deepEqual(f.body,p);
  }
  const pick=m.frame(.63);
  near(pick.body.z,b.pickup.z);near(pick.gap,b.d.width);
  const before=m.frame(m.releaseAt-.000001);
  const at=airborne(m.release,0);
  for(const k of ["x","y","z"])near(before.body[k],at[k],.002);
  const end=m.frame(m.endTime);
  assert.ok(end.body.z>=0);
  assert.deepEqual([end.body.x,end.body.y,end.body.z].map(Math.round),m.flight.impact.map(Math.round));
 }
});
test("independent history, moving cup, reset, invalid parameters and full rounds",()=>{
 const b=setup(),s=start();align(s,b);
 const first=recommend(s);
 for(let i=0;i<10;i++){
  const result=simulate(s,b,{});
  assert.equal(current(s).length,i);
  accept(s,result.row);
  assert.throws(()=>accept(s,result.row));
 }
 assert.equal(current(s).length,10);
 assert.ok(s.records[0].error>s.records.at(-1).error);
 assert.equal(s.records.filter(r=>r.hit).length,7);
 assert.throws(()=>simulate(s,b,{}));
 assert.deepEqual(restored(JSON.parse(JSON.stringify(s))),s);
 newRound(s);s.exercise="place";
 assert.equal(recommend(s).trimX,0);
 accept(s,simulate(s,b,{}).row);
 assert.notEqual(recommend(s).trimX,0);
 newRound(s);s.exercise="throw";
 assert.notDeepEqual(recommend(s),first);
 s.target={x:435,y:26};
 assert.notDeepEqual(recommend(s),first);
 const record=simulate(s,b,{});
 accept(s,record.row);
 align(s,setup({height:99}));
 assert.deepEqual(recommend(s),first);
 assert.equal(current(s).length,0);
 assert.equal(s.records.length,12);
 assert.throws(()=>parameters("throw",{speed:4}));
 assert.throws(()=>targetAt({x:430,y:Infinity}));
 assert.throws(()=>restored({}));
});

