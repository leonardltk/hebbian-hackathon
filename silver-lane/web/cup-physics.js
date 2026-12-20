// Browser-only ballistic model. Distances in mm, time in seconds, angles in radians.
// The prop is the same stretched capsule as the display mesh. Its long axis
// lies across the swing. Rotation about that axis changes the slice at the lip.
const {hypot,cos,sin,sqrt,abs,max,min}=Math;
const G=9810;
export const clamp=(v,a,b)=>max(a,min(b,v));
export function airborne(release,t) {
  const {origin,velocity,heading,roll,spin}=release;
  return {
    x:origin[0]+t*velocity[0], y:origin[1]+t*velocity[1],
    z:origin[2]+t*(velocity[2]-G*t/2),
    heading,roll:roll+t*spin,
  };
}

// Section of a scaled capsule at a horizontal plane. A rolled ellipsoid
// cuts an ellipse whose centre also moves along the swing as the cut rises.
export function slice(d,p,z){
  const r=d.width/2,h=d.thickness/2,c=cos(p.roll),s=sin(p.roll);
  const zz=(r*s)**2+(h*c)**2;
  const dz=z-p.z;
  if(dz*dz>zz+1e-9) return null;
  const q=sqrt(max(0,1-dz*dz/zz));
  return {half:(d.length-d.width)/2,shift:(h*h-r*r)*s*c*dz/zz,
    rx:r*h/sqrt(zz)*q,ry:r*q};
}

// The spine is parallel to local Y. Compute the furthest and nearest distance
// from cup centre to any point of the horizontal section, including its ends.
export function radialExtent(section,u,v){
  const {half,shift,rx,ry}=section;
  const a=abs(u+shift),b=abs(v);
  const nearY=max(0,b-half),farY=b+half;
  if(abs(rx-ry)<1e-8)
    return {near:max(0,hypot(a,nearY)-rx),far:hypot(a,farY)+rx};
  // Search a quadrant of the elliptical cap. Distance squared to the
  // farthest point is concave in cos(theta) when rx<=ry and in sin(theta)
  // otherwise. Distance squared to the nearest point is convex in the same
  // variable when clamped to the filled ellipse's bounding coordinates.
  const flip=rx>ry;
  function squared(t,outer){
    const other=sqrt(max(0,1-t*t));
    const x=rx*(flip?other:t),y=ry*(flip?t:other);
    return outer ? (a+x)**2+(farY+y)**2 : max(0,a-x)**2+max(0,nearY-y)**2;
  }
  function extremum(outer){
    let lo=0,hi=1;
    for(let i=0;i<24;i++){
      const m=lo+(hi-lo)/3,n=hi-(hi-lo)/3;
      if((squared(m,outer)<squared(n,outer))===outer) lo=m;
      else hi=n;
    }
    const pick=outer?max:min;
    return sqrt(pick(squared(0,outer),squared(1,outer),squared((lo+hi)/2,outer)));
  }
  return {near:extremum(false),far:extremum(true)};
}

export function verticalRadius(d,p){
  return hypot(d.width*sin(p.roll),d.thickness*cos(p.roll))/2;
}
function local(p,t){
  const c=cos(p.heading),s=sin(p.heading),x=p.x-t.x,y=p.y-t.y;
  return [x*c+y*s,-x*s+y*c];
}
export function opening(d,target,p) {
  const plane=slice(d,p,d.height);
  if(!plane)return null;
  const {near,far}=radialExtent(plane,...local(p,target));
  return {near,far,margin:d.inside/2-far,contact:far>=d.inside/2-1e-6 && near<=d.outside/2+1e-6};
}

// Detect a hit on the outside of the paper before a side-on approach could
// be mistaken for an entry. Below the lip, use a tapered, thin paper wall.
function wall(d,p,u,v,zRadius,entered) {
  const roll=(d.outside-d.inside)/4;
  const top=d.height-roll;
  const foot=.062*d.height;
  const low=max(0,p.z-zRadius),high=min(top,p.z+zRadius);
  if(low>high)return null;
  const centre=hypot(u,v);
  if(centre-max(d.length,d.thickness)/2>d.outside/2+1)return null;
  if(entered && centre+d.length/2<min(d.base,d.inside)/2-1)return null;
  const paper=min(.7,roll*.54,d.base*.06);
  for(let i=0;i<=10;i++){
    const z=low+(high-low)*i/10;
    const radius=d.base/2+clamp((z-foot)/max(.01,top-foot),0,1)*((d.inside+d.outside)/4-d.base/2);
    const cut=slice(d,p,z);
    if(!cut)continue;
    const {near,far}=radialExtent(cut,u,v);
    if(near<=radius && far>=radius-paper) return entered?"inside wall":"outer wall";
  }
  return null;
}

// An entry requires the entire falling pill to pass the opening. Never count
// a centre point alone. Stop at the first contact, without inventing a bounce.
export function evaluateFlight(d,target,release){
  const [,,z0]=release.origin,[,,vz]=release.velocity;
  const disc=vz*vz+2*G*(z0-d.height);
  const cross=disc>=0 ? (vz+sqrt(disc))/G:null;
  const projected=cross!==null && cross>=0?airborne(release,cross):null;
  const until=(vz+sqrt(vz*vz+2*G*max(z0,0)))/G+.002;
  let margin=Infinity, crossing=false, entered=false, clearTime=null;
  let stop=0, contact="table", p;
  const interval=.0005;
  function result(){
    const outcome=entered?"Entry":contact==="lip"?"Rim":contact==="outer wall"?"Wall":!projected?"Low":"Miss";
    return {outcome,hit:entered,stop,contact,clearTime,cross:projected?cross:null,
      point:projected?[projected.x,projected.y]:null,
      section:projected?{...slice(d,projected,d.height),heading:projected.heading}:null,
      margin:Number.isFinite(margin)?margin:null,impact:[p.x,p.y,p.z]};
  }
  if(!Number.isFinite(until)||until>3||z0<0)throw Error("This release is outside the simulated scene.");
  const timeline=Array.from({length:Math.ceil(until/interval)+1},(_,i)=>i*interval);
  // Include the analytic crossing between ticks. A pill exactly tangent
  // at its widest section must not pass by rounding the timestamp.
  if(projected)timeline.splice(Math.ceil(cross/interval),0,cross);
  let above=false;
  for(const t of timeline){
    stop=t;
    p=airborne(release,stop);
    const r=verticalRadius(d,p);
    if(p.z-r>d.height){above=true; continue;}
    const test=opening(d,target,p);
    const [u,v]=local(p,target);
    if(test){
      margin=min(margin,test.margin);
      if(test.contact){contact="lip";return result()}
      if(test.margin>0 && vz-G*stop<0 && above) crossing=true;
      if(test.near>d.outside/2)crossing=false;
    }
    if(crossing&&!entered && p.z+r<d.height) {
      entered=true;
      clearTime=stop;
    }
    // The rolled lip extends below its top and has a round cross-section.
    const bead=(d.outside-d.inside)/4,lipZ=d.height-bead;
    if(p.z+r>=lipZ-bead && p.z-r<=d.height && hypot(u,v)<(d.outside+d.length)/2+1){
      for(let j=1;j<=8;j++){
        const z=d.height-2*bead*j/8,cut=slice(d,p,z);
        if(!cut)continue;
        const band=sqrt(max(0,bead*bead-(z-lipZ)**2));
        const mid=(d.outside+d.inside)/4,ext=radialExtent(cut,u,v);
        if(ext.far>=mid-band && ext.near<=mid+band){
          contact="lip"; entered=false;clearTime=null;return result();
        }
      }
    }
    const touched=wall(d,p,u,v,r,entered);
    if(touched){contact=touched;return result()}
    if(entered && p.z-r<=d.height*.062){contact="cup floor";return result()}
    if(p.z-r<=0)return result();
  }
  throw Error("The simulated flight did not terminate.");
}
