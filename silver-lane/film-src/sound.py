"""Original score and Foley for Throw Again. 120 BPM, 48 kHz stereo."""
import numpy as np,wave
from pathlib import Path
from arm import OUT
sr=48000
rng=np.random.default_rng(101)
dur=36
S=np.zeros((sr*dur,2)); fx=S.copy()
pi=np.pi
def timeof(s):return np.arange(round(s*sr))/sr
def hz(mid):return 440*2**((mid-69)/12.)
def sn(x):return np.sin(2*pi*x)
def env(t,a,d,r=.05):
 return (1-np.exp(-t/a))*np.exp(-t/d)*np.minimum(1,(t[-1]-t)/r)
def smooth(x):
 u=np.minimum(1,np.maximum(0,x));return u*u*(3.-2.*u)
def noise(t,low,hi):
 fr=np.fft.rfftfreq(len(t),1/sr)
 F=np.fft.rfft(rng.normal(size=len(t)))
 lo=1.-np.exp(-(fr/low)**4) if low>0 else 1.
 a=np.fft.irfft(F*lo*np.exp(-(fr/hi)**4),n=len(t))
 return a/a.std()
def add(start,a,gain=1,p=0,track=S):
 i=round(start*sr);j=min(i+len(a),len(track));a=a[max(0,-i):j-i];i=max(i,0)
 if j<=i:return
 a=a*gain
 if np.ndim(p):track[i:j,0]+=a*np.sqrt(.5-.5*p);track[i:j,1]+=a*np.sqrt(.5+.5*p)
 else:track[i:j]+=a[:,None]*np.sqrt([.5-.5*p,.5+.5*p])
def bell(at,n,amp=.08,pan=0,soft=.4,sustain=.52):
 t=timeof(sustain*4.7);f=hz(n)
 w=2*pi*(f*t+.003*sn(4.6*t))+.43*sn(t*2.003*f)*np.exp(-t*13)
 a=np.sin(w)+.36*np.sin(w*2.005)*np.exp(-t*6)+.24*np.sin(w*3.005)*np.exp(-t*12)+.14*np.sin(w*5.01)*np.exp(-t*22)
 a+=.18*np.sin(w*1.004+.05)
 a*=env(t,.002+soft*.009,sustain)
 add(at,a,amp,pan)
 add(at+.375,a,.152*amp,-.6*pan)
 add(at+.75,a,.064*amp,pan)
def pad(at,notes,d,amp):
 t=timeof(d+1.16)
 fade=smooth(t/.72)*smooth((t[-1]-t)/1.27)
 for i,n in enumerate(notes):
  for spread,pan in [(-.003,-.75),(.0035,.78)]:
   f=hz(n)*(1+spread)
   a=t*f+rng.random()+.027*sn(t*.23+rng.random())+.0035*sn(t*.9)
   sig=sn(a)+.25*sn(2*a)+.093*sn(3*a)+.034*sn(4*a)
   add(at,sig*fade*(.75+.22*sn(.31*t+.21*i)),amp/(1+.1*i),pan)
def bass(at,n,d,amp):
 t=timeof(d)
 ph=t*hz(n)
 a=(sn(ph)+.39*sn(2*ph)*np.exp(-t*.96)+.17*sn(3*ph)*np.exp(-t*4)+.08*sn(4*ph)*np.exp(-t*7))
 add(at,a*(.66+.34*np.exp(-t*3))*smooth(t/.028)*smooth((d-t)/.12),amp)
def kick(at,amp):
 t=timeof(.47)
 a=sn(t*51+2.4*(1.-np.exp(-t*38))+.28*(1-np.exp(-t*310)))
 a+=.2*noise(t,1200,3500)*np.exp(-t*220)
 add(at,a*env(t,.0008,.121),amp)
def tick(at,amp=.018,pan=.18,long=False):
 t=timeof(.17 if long else .096)
 a=.45*noise(t,5500,10700)+.23*sn(6330*t)+.18*sn(7823*t)+.06*sn(11636*t)
 add(at,a*env(t,.0006,.039 if long else .012,.015),amp,pan)
def clap(at,g):
 t=timeof(.26);a=noise(t,760,7600);b=noise(t,1100,2400)
 e=(np.exp(-50*t)+.62*np.exp(-70*np.abs(t-.012))+.52*np.exp(-34*np.abs(t-.026)))
 add(at,(a*.35+b*.5)*e*smooth(t/.001)+.29*sn(189*t)*env(t,.001,.039),g,.12)
def sweep(at,d,level,p1,p2,bright=3400):
 t=timeof(d);e=np.sin(pi*t/d)**2.45
 a=noise(t,375,bright)*.35+noise(t,160,770)*.7
 add(at,a*e,level,p1+(p2-p1)*t/d,fx)
def tap(at,p,g=1):
 t=timeof(.18);z=(sn(842*t)+.37*sn(1517*t)+.5*sn(399*t))*np.exp(-t*143)
 z+=.64*noise(t,770,5210)*np.exp(-t*195)
 add(at,z*smooth(t/.001),.061*g,p,fx)
def servo(at,d,p,up=True,g=1.):
 t=timeof(d);v=np.sin(pi*t/d)**.7
 base=214+124*v+72*(t/d if up else 1-t/d)
 ph=np.cumsum(base+5*sn(8.2*t)+noise(t,0,180)*7)/sr
 a=(sn(ph)+.51*sn(2.016*ph)+.32*sn(3.01*ph)+.17*sn(5.04*ph))
 a+=.5*noise(t,490,2680)
 add(at,a*v*(.88+.12*sn(48*t)),.023*g,p,fx)
 tap(at+d-.012,p,.6*g)
def thud(at,p,amp):
 t=timeof(.28)
 a=sn(t*123+1.5*(1-np.exp(-t*63)))*env(t,.00064,.041)
 a+=.53*sn(t*327)*env(t,.001,.024)
 a+=.42*noise(t,120,1400)*env(t,.0002,.022)
 a+=.33*noise(t,1220,3700)*env(t,.0002,.008)
 add(at,a,amp,p,fx)
def drop(at,p,amp=.28,lag=.131):
 thud(at,p,amp)
 thud(at+lag,p,.267*amp)
 thud(at+lag*1.43,p,.093*amp)
def key(at):
 t=timeof(.045);a=noise(t,650,5900)*.5+sn(t*rng.uniform(400,890))
 add(at,a*env(t,.00022,.006,.01),rng.uniform(.021,.043),rng.uniform(-.43,-.06),fx)
# Harmonic bed and its evolving ostinato.
chords=[
 (38,[50,57,61,64,69]),(33,[45,52,59,61,64]),
 (30,[42,49,57,61,64]),(28,[40,47,54,56,61]),
 (38,[50,57,61,64,69]),(33,[45,52,59,61,64]),
 (30,[42,49,57,61,64]),(28,[40,47,54,56,61]),
 (38,[50,57,61,64,69]),(33,[45,52,59,61,64]),
 (30,[42,49,57,61,64]),(28,[40,47,54,56,61]),
 (38,[50,57,61,64,69]),(40,[52,59,64,66,68]),
 (33,[45,52,57,61,64]),(38,[50,57,61,64,69]),
 (33,[45,52,57,61,64])]
for k,(low,notes) in enumerate(chords):
 a=-.5+2*k
 if k==14:continue
 if k==13:
  pad(a-.31,notes,1.34,.014)
  continue
 if k==16:continue
 if k==15:continue
 pad(a-.34,notes,2.,.019 if k<4 else .024)
 v=.073 if k<4 else (.096 if k<8 else .112)
 bass(a+.024,low,1.64 if k<8 else 1.33,v)
 if k>=8:bass(a+1.45,low+12,.43,.061)
 if 4<=k<=12:
  pat=[2,4,3,1,2,4,3,4]
  for i in range(8):
   if k<6 and i%2:continue
   if k==12 and i>5:continue
   m=notes[pat[i]]+(12 if i in [1,5,7] else 0)
   bell(a+i*.25,m,[.061,.03,.04,.025,.047,.039,.05,.023][i],-.34 if i%2 else .4,.26,.245)
 if 6<=k<=12:
  for i in range(8):tick(a+i*.25,.053 if i%2 else .024,.3 if i%2 else -.28,i==5)
  kick(a,.17 if k<8 else .254)
  kick(a+.759,.133 if k<8 else .164)
  if k>7:
   clap(a+.5,.079);clap(a+1.5,.084)
   kick(a+1.239,.145);tick(a+1.873,.043,-.25)
# Four-note signature shared by the launch and resolution.
for tm,n,g,p in [(0,45,.14,0),(.095,64,.121,-.2),(.5,69,.086,.26),(.875,73,.052,.44),(1.5,76,.092,.2),(2.5,71,.061,-.4),(3.,64,.052,-.1),(3.5,57,.069,.2),(5.,61,.073,-.4),(6.25,64,.067,.12),(7.5,69,.125,.31),(8.,73,.069,.16),(9.25,76,.062,.2),(10.5,71,.06,-.2),(11.5,69,.048,.3),(15.5,76,.083,-.16),(17.,73,.054,.42),(19.5,73,.08,-.32),(21.5,76,.084,.3),(23.5,81,.071,-.33),(25.5,76,.10,.2),(27.,81,.075,-.2)]:
 bell(tm,n,g,p,.47,.61)
pad(29.19,[45,52,57,61,64,71],3.62,.031)
pad(32.99,[38,45,50,57,61,64],2.10,.021)
bass(29.5,33,2.42,.14);bass(33.48,38,2.24,.107)
for tm,n,g,p in [(29.5,57,.17,-.2),(29.62,64,.12,.16),(29.75,69,.11,.3),(30.0,73,.101,-.36),(30.5,76,.117,.19),(31.25,81,.078,.14),(32.5,71,.06,-.34),(33.5,57,.13,0),(33.57,64,.09,-.16),(33.75,69,.085,.17),(34.,73,.083,.3),(34.5,76,.05,-.22)]:
 bell(tm,n,g,p,.4,1.12)
# Perspective-matched Foley.
servo(.1,.58,.39,g=.62)
sweep(2.98,.91,.029,-.51,.21)
for n,(start,rel,hit) in enumerate([(3.5,4.23,4.64),(5,5.48,5.86),(6.25,6.73,7.1)]):
 servo(start+.028,.25,-.13,g=.98);servo(rel-.083,.197,-.08,False,.77);tap(rel,-.047)
 drop(hit,-.041,.28,lag=.11)
sweep(7.16,.67,.033,-.14,.19)
tap(7.79,-.29)
bell(8.28,81,.052,-.36,.08,.135);bell(9.046,85,.051,.3,.05,.184)
for t0,l in [(12.08,9),(12.81,26),(13.73,12),(14.16,18)]:
 for i in range(l):key(t0+i/31+rng.uniform(-.013,.013))
sweep(10.87,.68,.028,.53,-.4)
servo(11.7,2.68,.45,g=.36)
sweep(14.6,1.18,.041,-.4,.3)
for num,(rel,impact,p) in enumerate([(17.05,18.38,.17),(20.02,20.71,.51),(22.02,22.71,.61),(24.02,24.71,.54),(27.30,29.50,.0)]):
 servo(rel-(1.44 if num==0 else .53),.78 if num==0 else .425,-.35,False,.75)
 servo(rel-.23,.49,-.35,True,1.05);tap(rel,-.28,.86)
 sweep(rel-.168,.56 if num<4 else .965,.054,-.36,.42)
 sweep(rel,impact-rel,.017 if num<4 else .011,-.52,p,1300)
 drop(impact,p,.247 if num<4 else .35,.192 if num<4 else .69)
 if num<4:bell(impact+.058,[69,73,76,80][num],.077,p,.17,.25)
servo(25.54,.92,.41,False,.7);sweep(26.35,.88,.021,.29,-.33)
sweep(29.25,.47,.038,-.3,.03);kick(29.5,.205)
tap(30.57,.46,.8);sweep(33.16,.67,.026,.25,-.32);servo(33.82,1.46,.15,g=.46)
# Dark short-room reflections and stereo tail.
def room(a,m):
 for delay,gain in [(.031,.115),(.057,.084),(.086,.062),(.127,.048),(.189,.031),(.247,.022),(.329,.018),(.404,.014)]:
  n=int(sr*delay);a[n:]+=gain*m*a[:-n,::-1]
room(S,.91);room(fx,.76)
mix=S+fx
t=timeof(dur);mix*=(smooth(t/.034)*smooth((dur-t)/.76))[:,None]
mix=np.tanh(mix*1.86)
mix*=.89/np.abs(mix).max()
print('stereo peak',np.abs(mix).max(),'RMS',20*np.log10(np.sqrt(np.mean(mix**2))))
with wave.open(str(OUT/'score.wav'),'wb') as f:
 f.setparams((2,2,sr,len(mix),'NONE','not compressed'))
 f.writeframes((mix*32767.).astype('<i2').tobytes())
