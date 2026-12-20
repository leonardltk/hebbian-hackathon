"""Compare projected contact marks in an extra 3D overhead pass with the rendered captions."""
from action import *
from PIL import Image,ImageDraw
import sys
w,h=1920,1080
cam=orbit([.42,0,R],.92,0,89.999,2.20)
if len(sys.argv)==1:
 write([View(cam,a.arm(a.duration),a.land) for a in T[1:9]],w,h,8,'verify')
else:
 data=np.memmap(OUT/'verify.rgb',dtype='uint8',mode='r').reshape(-1,h,w,3)
 raw=np.empty((8,3))
 for i,im in enumerate(data):
  # Separate high-chroma orange foam from the flat scoring ink by connected span.
  r,g,b=im.transpose(2,0,1).astype(float)
  mask=(r>214)&(g>67)&(g<204)&(b<103)&(r>1.38*g)
  score=mask.sum(0)
  best=np.convolve(score,np.ones(72),mode='same').argmax()
  row=np.arange(w);good=(np.abs(row-best)<47)
  col=mask[:,good].sum(1)
  v=(np.arange(h)+.5);u=(np.arange(w)+.5)
  my=(col*v).sum()/col.sum()
  # Strip distant paint, then find the centroid in the marked region.
  mask &= good[None,:] & (np.abs(v-my)<46)[:,None]
  xy=np.array([np.dot(u,mask.sum(0)),np.dot(v,mask.sum(1))])/mask.sum()
  estimate=(xy-cam.project(C))*.92/w
  d=1000*np.linalg.norm(estimate)
  raw[i]=[i+1,d,1000*T[i+1].err]
  print('try %d  segmented %.2f mm  caption source %.2f mm'%tuple(raw[i]))
 print('largest caption distance discrepancy',max(abs(raw[:,1]-raw[:,2])),'mm')
 assert np.max(abs(raw[:,1]-raw[:,2]))<2.
