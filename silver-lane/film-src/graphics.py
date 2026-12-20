"""Titles, draw-on trajectories and measurement graphics in 1920 x 1080."""
from film import *
from PIL import Image, ImageDraw, ImageFont,ImageFilter
from functools import lru_cache
import subprocess, math
WHITE=(249,249,244); ICE=(189,211,223); ORANGE=(255,123,51); DARK=(7,15,24); COOL=(137,226,226)
@lru_cache(None)
def typeface(size,style):
 return ImageFont.truetype('/System/Library/Fonts/'+('Menlo.ttc' if style.startswith('mono') else 'HelveticaNeue.ttc'),size,{'bold':1,'med':10,'reg':0,'mono':0,'monob':1,'ital':3}[style])
@lru_cache(1024)
def setting(s,size,style,track):
 f=typeface(size,style)
 xs=[0.]
 for c in s:xs.append(xs[-1]+f.getlength(c)+track)
 return f,xs
def rgba(col,alpha=1.):return (*col,int(255*clamp(alpha)))
def txt(d,x,y,s,size=42,col=WHITE,alpha=1.,style='bold',track=None,align='left'):
 if not s or alpha<.003:return x
 if track is None:track=-.045*size if style=='bold' else (-.015*size if style=='med' else 0)
 f,xs=setting(s,size,style,track)
 width=xs[-1]-track
 if align=='center':x-=width*.5
 if align=='right':x-=width
 for xx,c in zip(xs,s):
  d.text((round(x+xx),round(y)),c,font=f,anchor='ls',fill=rgba(col,alpha))
 return x+width
def rub(d,x,y,s,a=1.,size=29,col=ORANGE,align='left'):
 return txt(d,x,y,s,size,col,a,'monob',size*.072,align)
def dot(d,x,y,r,col,a=1):
 d.ellipse((x-r,y-r,x+r,y+r),fill=rgba(col,a))
def ring(d,x,y,r,col,a=1,width=3):
 d.ellipse((x-r,y-r,x+r,y+r),outline=rgba(col,a),width=width)
def mark(d,x,y,a):
 for j in range(3):
  q=x+18*j
  d.polygon([(q,y),(q+11,y),(q+28,y-32),(q+17,y-32)],fill=rgba(ORANGE if j==2 else WHITE,a))
 txt(d,x+84,y,'SILVER LANE',31,WHITE,a,'bold',3)
def tag(d,txt1,txt2,x,y,a=1):
 q=rub(d,x,y,txt1,a)
 q=txt(d,q+18,y,'/',29,ICE,a*.6,'mono')
 rub(d,q+20,y,txt2,a,col=WHITE)
def titles(d,x,y,lines,sz,t,start,fade=1.,dy=None,accent=False):
 for j,s in enumerate(lines):
  u=rise(t,start+.085*j,start+.085*j+.51)
  baseline=y+(sz*.965 if dy is None else dy)*j+40*(1-u)
  last=accent and s.endswith('.')
  xx=txt(d,x,baseline,s[:-1] if last else s,sz,WHITE,fade*u)
  if last:dot(d,xx+sz*.13,baseline-sz*.076,sz*.079,ORANGE,u*fade)
def dashed(d,p,q,pa,lb,sp,th,color,alpha):
 p=np.array(p);q=np.array(q);delta=q-p;dist=np.linalg.norm(delta)
 if dist<.01:return
 u=delta/dist
 for s in np.arange(pa,dist,lb+sp):
  a=p+u*max(0,s);b=p+u*min(s+lb,dist)
  d.line([tuple(a),tuple(b)],fill=rgba(color,alpha),width=th)
def bracket(d,p,r,col,a,width=3,len1=.45):
 for i in [-1,1]:
  for j in [-1,1]:
   x,y=p[0]+i*r,p[1]+j*r
   d.line([(x-i*len1*r,y),(x,y),(x,y-j*len1*r)],fill=rgba(col,a),width=width)
def pulse(d,v,center,age,scale=.09,alpha=1.):
 if not 0<=age<.56:return
 q=rise(age,0,.56)
 r=.02+scale*q
 pts=np.linspace(0,pi*2,97)
 xyz=np.c_[center[0]+r*np.cos(pts),center[1]+r*np.sin(pts),np.zeros_like(pts)+.0001]
 d.line(list(map(tuple,v.cam.project(xyz))),fill=rgba(ORANGE,alpha*(1-ramp(age,.05,.56))),width=4,joint='curve')
def trail(d,cam,a,u,fade=1.,ghost=False):
 frac=clamp(u/a.duration)
 if frac<.015:return
 st=np.linspace(0,frac*a.duration,max(6,int(frac*100)))
 pts=cam.project(a.p+st[:,None]*a.v-np.c_[st*0,st*0,st*st*G*.5])
 if ghost:
  for j in range(0,len(pts)-2,4):
   d.line([tuple(pts[j]),tuple(pts[j+2])],fill=rgba(ICE,.37*fade),width=3)
  p=cam.project(a.land)
  ring(d,*p,10,ICE,.9*fade,2)
  dot(d,*p,3,ICE,.9*fade)
  return
 # Keep the measured path behind the visible leading edge of the moving ball.
 dist=np.linalg.norm(pts[-1]-pts,axis=1)
 pts=pts[dist>26]
 if len(pts)<2:return
 for w,alpha,color in [(15,.095,ORANGE),(8,.24,ORANGE),(4,.93,ORANGE)]:
  d.line(list(map(tuple,pts)),fill=rgba(color,alpha*fade),width=w,joint='curve')
 for j,p in enumerate(pts):
  if j%10==0:dot(d,*p,4.7,WHITE,fade*.95)
def readout(d,n,x,y,age,alpha=1.):
 a=T[n];f=rise(age,-.04,.19)*alpha
 if f<.001:return
 s='%.1f'%(100*a.err)
 xx=txt(d,x,y+22*(1-f),s,113,WHITE,f)
 txt(d,xx+16,y+22*(1-f),'cm off',53,ICE,f,'med')
@lru_cache(None)
def scrim(direct):
 x=np.linspace(0.,1.,W if direct in ('left','right') else H)
 if direct=='right' or direct=='bottom':x=1-x
 v=np.clip(1-x/(.67 if direct in ('left','right') else .31),0,1)
 f=np.uint8(255*v*v*(3-2*v))
 return Image.fromarray(f[None,:] if direct in ('left','right') else f[:,None]).resize((W,H))
def shade(im,direction,amount):
 if amount>0:im.paste(DARK,(0,0,W,H),scrim(direction).point(lambda p:p*amount))
def subtitle(d,t,where='right'):
 x=1826 if where=='right' else 99
 txt(d,x,1014,'SIMULATED CONCEPT',26,WHITE,.83,'monob',1.8,'right' if where=='right' else 'left')
def compose(im,t):
 shot,n,u,v=frame(t);d=ImageDraw.Draw(im,'RGBA')
 if shot in ('open','edit','end','score','wind'):shade(im,'left',.74 if shot!='score' else .93)
 if shot in ('drop','first','iterate'):shade(im,'right',.24)
 if shot=='webcam':shade(im,'top',.66);shade(im,'bottom',.65)
 if shot=='open':
  mark(d,103,112,1.)
  titles(d,92,448,['Throw','again.'],218,t,-.7,dy=194,accent=True)
  q=1.
  txt(d,104,819+(1-q)*22,'Can Codex teach a robot to throw?',47,WHITE,q,'med',-1.1)
 elif shot=='drop':
  x=1196;tag(d,'SO-101',f'TRY {n:02}',x,182,rise(t,3.5,3.82))
  titles(d,x-4,302,['At first, it','just lets go.'],92,t,3.56,dy=96)
  pulse(d,v,T[n].land,t-[0,4.64,5.86,7.1][n],.048,.79)
 elif shot=='webcam':
  a=T[n]; b=v.cam.project(a.land); g=v.cam.project(np.array([*C[:2],.0002]))
  q=rise(t,7.55,7.9)
  dot(d,114,104,10,ORANGE,q)
  rub(d,142,114,'WEBCAM   /   TRY 03',q,29,WHITE)
  txt(d,97,220+(1-q)*27,'The webcam measures the miss.',79,WHITE,q)
  vis=rise(t,7.78,8.33)
  bracket(d,b,59+56*(1-vis),ORANGE,q,4,.37)
  ring(d,*g,22+12*(1-vis),WHITE,vis,3)
  e=(g-b)/np.linalg.norm(g-b)
  p1=b+e*68;p2=g-e*27
  f=rise(t,8.21,9.07)
  if f>.03:
   tail=lerp(p1,p2,f)
   dashed(d,p1,tail,0,16,10,4,WHITE,.97)
   dot(d,*tail,6,WHITE)
  z=rise(t,8.58,9.31)
  xx=txt(d,96,930,f'{100*a.err*z:.1f}',149,WHITE,z)
  txt(d,xx+24,930,'cm from centre',64,WHITE,z,'med')
 elif shot=='edit':
  x=102;tag(d,'CODEX','ASTRA 6.3',x,169,rise(t,11.2,11.55))
  titles(d,x-5,317,['Codex edits','the throw app.'],111,t,11.27,dy=110)
  q=rise(t,11.68,12.1)
  rub(d,x,554,'PSEUDOCODE',q,25,ICE)
  for j,(s,start) in enumerate([('release()',12.08),('speed, timing = tune(miss)',12.81),('swing(speed)',13.73),('release(at=timing)',14.16)]):
   idx=max(0,min(len(s),int((t-start)*31)+1));yy=635+75*j
   if t<start:continue
   opacity=1. if j>0 else 1.-.51*ramp(t,12.67,12.96)
   color=ORANGE if j==0 else COOL
   txt(d,x,yy,'−' if j==0 else '+',52,color,opacity,'monob')
   x2=txt(d,x+66,yy,s[:idx],48,WHITE,opacity,'mono',-1.3)
   if j==0 and t>12.56:d.line([(x+64,yy-14),(x+64+(x2-x-64)*rise(t,12.56,12.84),yy-14)],fill=rgba(ORANGE,.92),width=4)
   if 0<=t-start<len(s)/31+.06:d.rectangle((x2+6,yy-43,x2+10,yy+4),fill=rgba(color))
 elif shot in ('first','iterate'):
  x=1195 if n==4 else 1314
  start=15.5 if n==4 else 19.5+(n-5)*2
  age=t-(18.38 if n==4 else start+1.21)
  if n>4:
   for prev in range(4,n):trail(d,v.cam,T[prev],T[prev].duration,.46,True)
  trail(d,v.cam,T[n],u,.92)
  pulse(d,v,T[n].land,age,.066)
  q=rise(t,start,start+.24)
  if n==4:
   tag(d,'HEBBIAN RUA SDK','TRY 04',x,142,q)
   titles(d,x-3,251,['The arm takes','its first swing.'],77,t,start+.05,dy=82)
  else:
   tag(d,'CODEX',f'TRY {n:02}',x,142,q)
   titles(d,x-4,254,[{5:'Faster swing.',6:'Later release.',7:'Less speed.'}[n]],74,t,start+.015)
  readout(d,n,x-3,491 if n==4 else 390,age)
 elif shot=='wind':
  rub(d,102,298,'TRY 08',rise(t,25.5,25.76),32)
  titles(d,96,476,['One more.'],136,t,25.51,1-ramp(t,26.76,26.97),accent=True)
 elif shot=='hero':
  for prev in range(4,8):trail(d,v.cam,T[prev],T[prev].duration,.79*rise(t,27.,27.36)*(1-ramp(t,28.5,29.2)),True)
  trail(d,v.cam,T[8],u,1.)
 elif shot=='hit':
  pulse(d,v,T[8].land,t-29.5,.11)
 elif shot=='score':
  p=v.cam.project(T[n].land)
  k=rise(t,30.5,30.91)
  tag(d,'TRY 08','FIRST CONTACT',104,268,k)
  z=rise(t,30.57,31.14)
  x2=txt(d,90,546+36*(1-z),str(round(T[8].err*1000)),270,ORANGE,z)
  txt(d,x2+22,546+36*(1-z),'mm',201,ORANGE,z,'bold',-9)
  txt(d,99,688+26*(1-z),'from centre.',104,WHITE,z)
  bracket(d,p,95+66*(1-k),WHITE,k*.95,4,.25)
 elif shot=='end':
  mark(d,103,112,1.)
  titles(d,97,438,['Every miss','is feedback.'],137,t,33.5,dy=142,accent=True)
  z=rise(t,33.8,34.25)
  txt(d,105,771,'Codex  /  Astra 6.3  /  Hebbian RUA',42,ICE,z,'med')
 if shot!='end':shade(im,'bottom',.23)
 subtitle(d,t,'left' if shot in ('end','open','score','edit','wind') else 'right')
 if t>35.63:
  opacity=ramp(t,35.63,36)
  im=Image.blend(im,Image.new('RGB',im.size,(5,9,13)),opacity)
 return im
def load():
 return np.memmap(OUT/'master.rgb',dtype=np.uint8,mode='r',shape=(LENGTH*FPS,H,W,3))
def frame_at(raw,t):
 i=min(len(raw)-1,round(t*FPS));return compose(Image.fromarray(raw[i]),i/FPS)
if __name__=='__main__':
 from sheet import sheet
 raw=load()
 keys=[1.5,3.97,5.8,7.27,8.1,10.37,11.95,14.82,16.54,17.97,19.19,20.35,21.21,22.99,25.18,26.34,27.7,28.75,29.55,30.16,31.45,33.36,34.45,35.43]
 sheet((frame_at(raw,t) for t in keys),keys,'type',3,576)
 for i in (0,5,7,10,12,17,20,22):frame_at(raw,keys[i]).save(OUT/('frame'+str(i)+'.jpg'),quality=95)
