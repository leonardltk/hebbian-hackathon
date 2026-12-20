"""Offline art rig. Read the stock model geometry only. No device access."""
from pathlib import Path
import os, xml.etree.ElementTree as ET
from math import pi,cos,sin
import numpy as np
OUT=Path(os.getenv('SL_WORK','/private/tmp/silver-lane-film'))
OUT.mkdir(exist_ok=True,parents=True)
FOLDER=Path(__file__).resolve().parents[1]/'.rua-tools/rua/robots/so101'
xml=ET.parse(FOLDER/'robot.urdf')
def vec(s):return np.fromstring(s,sep=' ')
def rz(q):
 c,s=cos(q),sin(q)
 return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1.]])
def mat(xyz,rpy=(0,0,0)):
 a,b,c=rpy
 m=rz(c)@np.array([[cos(b),0,sin(b),0],[0,1,0,0],[-sin(b),0,cos(b),0],[0,0,0,1]])@np.array([[1,0,0,0],[0,cos(a),-sin(a),0],[0,sin(a),cos(a),0],[0,0,0,1]])
 m[:3,3]=xyz
 return m
def orig(obj):
 o=obj.find('origin')
 return mat(vec(o.get('xyz')),vec(o.get('rpy')))
joints=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper','gripper_frame_joint']
nodes=[xml.find(f"./joint[@name='{n}']") for n in joints]
links=['base_link']+[j.find('child').get('link') for j in nodes]
rig=[(links.index(j.find('parent').get('link')),orig(j)) for j in nodes]
def pose(q):
 matrices=[mat([0,0,.0024])]
 for (p,m),a in zip(rig,(*q,0.)):
  matrices.append(matrices[p]@m@rz(a))
 return np.array(matrices)
def meshes():
 for idx,name in enumerate(links):
  for visual in xml.find(f"./link[@name='{name}']").findall("visual"):
   fn=visual.find('geometry/mesh').get('filename')
   rows=np.fromfile(FOLDER/fn,dtype=[('n','3f'),('v','(3,3)f'),('a','u2')],offset=84)
   m=orig(visual)
   v=rows['v'].astype(float)@m[:3,:3].T+m[:3,3]
   yield idx,fn,v
if __name__=='__main__':
 for q in [[0,0,0,0,0,.4],[0,-.5,.5,.4,-1.57,.4],[0,-.8,.9,-.4,0,.4]]:
  m=pose(q)
  print(q,np.round(m[:,:3,3].T,4),np.round(m[5],3))
 for idx,name,v in meshes():
  print(idx,name,len(v),v.min((0,1)).round(4),v.max((0,1)).round(4))
  if idx in [5,6]:
   for aj in ([0] if idx==5 else [0,.3,.5,.65]):
    p=(np.linalg.inv(m[5])@pose(q[:5]+[aj])[idx])
    a=(v.reshape(-1,3)@p[:3,:3].T+p[:3,3])*1000
    for z in (-85,-92,-100,-108):
     b=a[np.abs(a[:,2]-z)<5,0]
     if len(b)>0:print(aj,z,b.min().round(1),b.max().round(1))
