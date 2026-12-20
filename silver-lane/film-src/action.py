"""A toy optical-feedback sequence. All distances refer to first contact on the mat."""
from studio import *
def lerp(a,b,s):return (1-s)*np.array(a)+s*np.array(b)
def clamp(a):return min(1.,max(0.,a))
def ease(t):
 x=clamp(t);return x*x*(3-2*x)
def ramp(t,a,b):return ease((t-a)/(b-a))
def rise(t,a,b):return 1-(1-clamp((t-a)/(b-a)))**3
G=9.81
class Throw:
 def __init__(self,num,pan,speed=0,timing=0):
  self.num=num;self.speed=speed;self.pan=pan;self.timing=timing
  if num<=3:
   s=[[-.58,.56,.35],[-.66,.53,.38],[-.47,.45,.45]][num-1]
   self.home=np.r_[pan,s,-1.44,.31];self.vel=np.zeros(6)
  else:
   self.vel=np.array([0,1.,.82,1.,0,0])*speed
   self.home=np.array([pan,-.48,-.94,-.37,-1.52,.31])+self.vel*timing
  self.p=grip(pose(self.home))
  self.v=(grip(pose(self.home+.0001*self.vel))-grip(pose(self.home-.0001*self.vel)))*5000
  self.duration=(self.v[2]+np.sqrt(self.v[2]**2+2*G*(self.p[2]-R)))/G
  self.land=self.air(self.duration)
  # Project a first contact into a rectified 960 px view of a metre-wide lane.
  self.measured=np.round(960*(self.land[:2]-C[:2]))/960
  self.err=np.linalg.norm(self.measured)
 def air(self,t):
  return self.p+self.v*t-np.array([0,0,G*t*t/2])
 def ball(self,t):
  if t<0:return grip(self.arm(t))
  if t<=self.duration:return self.air(t)
  d=t-self.duration
  vz=(G*self.duration-self.v[2])*.148
  z=0
  for k in range(3):
   if d<2*vz/G:z=max(0,d*(vz-G*d/2));break
   d-=2*vz/G;vz*=.32
  return self.land+np.r_[self.v[:2]*.012*(1-np.exp(-16*(t-self.duration))),z]
 def arm(self,t):
  if self.num<=3:
   a=self.home.copy()
   a[1]-=.095*(1-ramp(t,-.41,-.10));a[2]+=.108*(1-ramp(t,-.41,-.10))
   a[3]-=.17*(1-ramp(t,-.45,-.06))+.15*ramp(t,.08,.40)
   a[5]+=.052*(1-ramp(t,-.43,-.28))+.61*ramp(t,-.024,.121)
  else:
   # Smooth backswing through the instant of release, with an eased follow-through.
   tau=.48 if t<0 else (.29 if self.num==4 else .50)
   u=clamp(abs(t)/tau)
   a=self.home+self.vel*(1 if t>0 else -1)*tau*(u-u**2+u**3/3.)
   a[5]+=.63*ramp(t,-.028,.125)
   pre=np.r_[self.pan,-.82,.51,.22,-1.14,.31]
   a=lerp(pre,a,ramp(t,-1.31,-.43))
   a[3]-=.09*ramp(t,.44,.86)
  return pose(a)
def develop():
 series=[Throw(1,.006),Throw(2,-.11),Throw(3,-.19)]
 speed=1.44; pan=-.17;timing=-.032
 for n in range(4,10):
  throw=Throw(n,pan,speed,timing)
  series.append(throw)
  # A deliberately imperfect sensitivity estimate. Overshoot, then damp the correction.
  dx,dy=throw.measured
  gain={4:.65,5:1.5,6:1.55,7:.86,8:.67,9:.5}[n]
  speed=min(2.47,speed-gain*dx/.31)
  timing=timing-dx*.135
  pan=pan+.79*dy/max(.22,throw.land[0]-.039)
 return [None]+series
T=develop()
if __name__=='__main__':
 for a in T[1:]:
  print(a.num,'speed %.3f timing %.3f'%(a.speed,a.timing),a.home.round(3),a.p.round(3),a.v.round(3),a.land.round(4),a.measured.round(4),round(a.err*100,2),'cm')
  if a.num>=4:
   print('arc start',a.ball(-.45).round(3),'after',grip(a.arm(.44)).round(3))
