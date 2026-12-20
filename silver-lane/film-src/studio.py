from arm import *
import struct
from dataclasses import dataclass
def unit(x):
 return x/np.maximum(1e-14,np.linalg.norm(x,axis=-1,keepdims=True))
def bake():
 pieces=[]
 for idx,name,v in meshes():
  matid=2 if name.startswith('sts') else 1
  if name.startswith('waveshare'): matid=2
  fn=unit(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]))
  verts=v.reshape(-1,3)
  n=fn.repeat(3,axis=0)
  # Smooth only across shallow facet boundaries and preserve milled edges.
  _,inv=np.unique(np.rint(verts*1e6).astype(int),axis=0,return_inverse=True)
  inv=inv.reshape(-1)
  order=inv.argsort(); ids=inv[order]
  starts=np.flatnonzero(np.r_[True,np.diff(ids)>0])
  weights=np.zeros_like(n)
  for k in range(min(36,np.diff(np.r_[starts,len(ids)]).max())):
   x=np.minimum(starts[inv]+k,len(ids)-1)
   m=n[order[x]]
   ok=((m*n).sum(1)>.83)&(ids[x]==inv)
   weights[ok]+=m[ok]
  weights=unit(weights)
  pieces.append(np.c_[verts,np.full(len(n),idx),weights,np.full(len(n),matid)])
 arr=np.concatenate(pieces).astype('<f4')
 with open(OUT/'arm.dat','wb') as f:
  f.write(struct.pack('<i',len(arr)));arr.tofile(f)
 print('geometry',arr.shape,arr.min(0),arr.max(0))
R=.019
C=np.array([.64,0,R])
GF=np.array([.011,0,-.096,1])
def grip(m):return (m[5]@GF)[:3]
@dataclass
class Camera:
 eye:object
 at:object
 width:float
 focus:object=None
 dof:float=0
 roll:float=0
 def __post_init__(self):
  self.eye=np.array(self.eye,dtype=float);self.at=np.array(self.at,dtype=float)
  self.front=unit(self.at-self.eye)
  x=unit(np.cross(self.front,[0.,0,1.]));y=np.cross(x,self.front)
  self.right=cos(self.roll)*x+sin(self.roll)*y
  self.up=-sin(self.roll)*x+cos(self.roll)*y
  self.dist=np.linalg.norm(self.eye-self.at)
  self.focal=self.dist/self.width
  self.fd=self.dist if self.focus is None else np.dot(self.front,np.array(self.focus)-self.eye)
 def project(self,pt,width=1920,height=1080):
  v=np.array(pt)-self.eye
  return np.array([width/2,height/2])+np.stack([v@self.right,-v@self.up],axis=-1)*(self.focal*width/np.maximum(.005,v@self.front))[...,None]
def orbit(at,width,az,el,distance=1.,**kw):
 a,e=np.radians([az,el])
 return Camera(np.array(at)+distance*np.array([sin(a)*cos(e),-cos(a)*cos(e),sin(e)]),at,width,**kw)
@dataclass
class View:
 cam:Camera
 m:object
 ball:object=None
 spin:float=0.
 flash:float=0.
 exposure:float=1.
 style:float=0.
 mat:float=0.
 def params(self,w,h,samples,frame):
  c=self.cam
  dat=np.zeros((12,4),'<f4')
  dat[0]=[*c.eye,c.focal]
  dat[1]=[*c.front,c.fd];dat[2]=[*c.right,c.dof];dat[3]=[*c.up,self.spin]
  dat[4]=[*(grip(self.m) if self.ball is None else self.ball),R]
  dat[5]=[*C[:2],self.flash,self.exposure]
  dat[6]=[w,h,samples,frame];dat[7]=[self.style,self.mat,0,0]
  return self.m.transpose(0,2,1).astype('<f4').tobytes()+dat.tobytes()
def write(views,w=960,h=540,samples=4,name='test'):
 with open(OUT/(name+'.dat'),'wb') as f:
  f.write(struct.pack('<3i',w,h,len(views)))
  for i,v in enumerate(views):f.write(v.params(w,h,samples,i))
def tests():
 a=pose([-.11,-.64,.63,.36,-.95,.306])
 b=pose([-.03,-.35,-1.08,-.17,-1.51,.32])
 p=grip(a)
 return [View(orbit(p,.215,36,12,.41,focus=p,dof=72),a),
  View(orbit([.19,0,.135],.64,26,16,1.18,dof=32),a),
  View(orbit([.32,0,.23],1.19,10,10,1.86,dof=15),b),
  View(orbit([.44,0,0],.88,0,89.99,1.6),a,[.31,-.04,R]),
  View(orbit([.56,0,.035],.45,28,28,.65,focus=C,dof=48),a,C),
  View(orbit([.22,0,.165],.38,58,-1,.76,focus=p,dof=45),a)]
if __name__=='__main__':
 import sys
 if not (OUT/'arm.dat').exists() or 'bake' in sys.argv:bake()
 if 'read' in sys.argv:
  from PIL import Image
  a=np.memmap(OUT/'test.rgb','uint8','r').reshape(-1,540,960,3)
  for i,img in enumerate(a):Image.fromarray(img).save(OUT/f't{i}.png')
 else:write(tests(),samples=8)
