from film import *
from PIL import Image,ImageDraw
def sheet(imgs,times,fn='contact',cols=4,width=480):
 h=int(width*9/16)
 out=Image.new('RGB',(width*cols,h*((len(times)+cols-1)//cols)))
 for i,im in enumerate(imgs):
  im=im.resize((width,h),Image.Resampling.LANCZOS)
  d=ImageDraw.Draw(im)
  d.rectangle((0,0,31,14),'black');d.text((1,0),f'{times[i]:.1f}','white')
  out.paste(im,(i%cols*width,i//cols*h))
 out.save(OUT/(fn+'.jpg'),quality=94)
if __name__=='__main__':
 a=np.memmap(OUT/'keys.rgb','uint8','r').reshape(-1,540,960,3)
 sheet((Image.fromarray(x) for x in a),KEYS)
