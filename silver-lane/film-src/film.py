from action import *
import sys
FPS=30;LENGTH=36;W=1920;H=1080
def offset(camera,dx,dy):
 delta=(-dx*camera.right+dy*camera.up)*camera.width
 camera.at+=delta
 camera.eye+=delta
 return camera
def point(cam,w,a,e,d,dx=0.,dy=0.,dof=0.,focus=None,roll=0.):
 return offset(orbit(cam,w,a,e,d,focus=focus,dof=dof,roll=roll),dx,dy)
def move(t,keys):
 return np.interp(t,[k[0] for k in keys],[k[1] for k in keys])
def flight(t,s,release,impact,end,a):
 if t<release:
  return -s*(release-t)
 if t<impact:
  return (t-release)/(impact-release)*a.duration
 return a.duration+(t-impact)*end
def frame(t):
 if t<3.5:
  x=t/3.5
  m=pose([-.10,-.64,.63,.36-.12*ramp(t,.3,3.8),-.96-.24*ramp(t,.12,3.6),.31+.05*(1-ramp(t,.15,.76))])
  p=grip(m)
  cam=point(p,.259-.057*x,128+19*x,16-7*x,.43,.204+.011*x,.025+.02*x,85,focus=p+np.array([-.06,0,.008])*(1-ramp(t,-.05,1.18)),roll=.045-.045*x)
  return 'open',0,t,View(cam,m,spin=-.21*x)
 if t<7.5:
  n=1 if t<5 else 2 if t<6.25 else 3
  a=T[n]
  start=[0,3.5,5.,6.25][n]
  rel=[0,4.23,5.48,6.73][n]
  hit=[0,4.64,5.86,7.10][n]
  u=flight(t,.62 if n==1 else .9,rel,hit,.92,a)
  angle=[0,15,1,-13][n]
  cam=point([.333,0,.137],1.038-.029*(t-start),angle-3*(t-start),17 if n!=2 else 11,1.76,dof=9)
  return 'drop',n,u,View(cam,a.arm(u),a.ball(u),.7*n+max(0,u)*2)
 if t<11.2:
  a=T[3];x=(t-7.5)/3.7;u=.54+.7*x
  cam=point([.464,0,0],.955-.105*rise(t,7.44,11.8),0,89.999,2.6,dy=.005)
  return 'webcam',3,u,View(cam,a.arm(u),a.land,3.44)
 if t<15.5:
  x=(t-11.2)/4.3
  m=pose([-.14,-.76,.66-.59*ramp(t,11.2,15.85),.28-.32*x,-.82-.57*x,.31])
  p=grip(m)
  cam=point(p,.324-.039*x,156-39*x,10+18*x,.51,.236-.016*x,.057-.056*x,54,focus=p,roll=.055-.08*x)
  return 'edit',4,t,View(cam,m,spin=2.41-1.45*x)
 if t<19.5:
  n=4;a=T[n];u=flight(t,.82,17.05,18.38,.244,a)
  x=(t-15.5)*.25
  cam=point([.24+x*.021,0,.238],1.357-.071*x,-12+18*x,12+4*x,2.18,dof=9)
  return 'first',n,u,View(cam,a.arm(u),a.ball(u),1.0+max(u,-.25)*7.5)
 if t<25.5:
  n=5+int((t-19.5)//2)
  x=(t-19.5)%2
  a=T[n]
  u=flight(x,.82,.52,1.21,.10,a)
  if n==5:cam=point([.254,0,.245],1.34-.042*x,-11+x*4,15.2,2.65,dof=6)
  if n==6:cam=point([.264,0,.25],1.35-.038*x,8-x*4,15.,2.34,dof=5)
  if n==7:cam=point([.272,0,.249],1.35-.038*x,-3+x*4,13,2.68,dof=5)
  return 'iterate',n,u,View(cam,a.arm(u),a.ball(u),1.0+max(u,-.25)*7.7)
 if t<27:
  n=8;a=T[n];x=(t-25.5)/1.5
  u=-.54+.47*x
  p=a.ball(u)
  cam=point(p,.253+.09*x,33-16*x,8-10*x,.49,.19-.165*x,.029,47,focus=p,roll=-.095+.088*x)
  return 'wind',n,u,View(cam,a.arm(u),p,1+u*5)
 if t<30.5:
  n=8;a=T[n]
  u=flight(t,.235,27.3,29.5,.124,a)
  if t<29.20:
   x=(t-27.)/2.
   cam=point([.221+.089*x,0,.25],1.296-.086*x,13-22*x,12+4*x,2.05,dof=7)
   return 'hero',n,u,View(cam,a.arm(u),a.ball(u),1+u*7.7)
  x=(t-29.2)
  cam=point([.639,0,.053-.021*ramp(t,29,30.25)],.432-.054*x,18-8*x,16+11*x,.67,dof=53,focus=C)
  pulse=np.exp(-((t-29.61)/.17)**2)*.92
  return 'hit',n,u,View(cam,a.arm(u),a.ball(u),1+u*7.7,flash=pulse)
 if t<33.5:
  n=8;a=T[n];x=(t-30.5)/3
  cam=point([.64,0,.015],.574-.031*x,0,79+10*x,1.2,.215,.0,9,focus=C)
  return 'score',n,a.duration,View(cam,a.arm(.7),a.land,1+a.duration*7.7)
 x=(t-33.5)/2.5
 m=pose([-.11,-.71,.72,.33-.16*ramp(t,33.44,35.62),-1.01-.07*x,.31])
 p=grip(m)
 cam=point([.167,0,.142],.678-.029*x,147+12*x,10.2,.98,.178,.001,25,focus=p)
 return 'end',0,t,View(cam,m,spin=-.65*x)
KEYS=[.3,2.3,3.95,4.83,5.75,6.6,7.38,8.76,10.8,11.5,13.4,15.25,15.56,16.43,17.18,17.82,18.9,20.18,20.92,22.89,24.98,25.59,26.63,27.33,28.2,28.93,29.07,29.54,30.34,31.82,33.25,34.94]
if __name__=='__main__':
 name=sys.argv[1] if len(sys.argv)>1 else 'keys'
 times=KEYS if name=='keys' else np.arange(FPS*LENGTH)/FPS
 res=1 if name=='master' else .5
 views=[frame(t)[3] for t in times]
 write(views,int(W*res),int(H*res),int(sys.argv[2]) if len(sys.argv)>2 else 10,name)
 for t in KEYS:
  shot,n,u,v=frame(t);print(t,shot,n,'ball',v.cam.project(grip(v.m) if v.ball is None else v.ball).astype(int),'target',v.cam.project(C).astype(int))
