from graphics import *
from pathlib import Path
root=Path(__file__).resolve().parents[1]
raw=load()
cover=frame_at(raw,1.95)
cover.save(root/'Throw Again - Cover.jpg',quality=95,subsampling=0,optimize=True)
# Share as sRGB artwork converted to HD matrix YUV. Web-safe fast start.
args=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0','-i',str(OUT/'score.wav'),'-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-threads','8','-preset','fast','-crf','16.6','-profile:v','high','-level','4.1','-maxrate','12M','-bufsize','24M','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','-metadata','title=Throw Again | Silver Lane','-metadata','artist=Silver Lane','-metadata','comment=Simulated concept. SO-101 display geometry by The Robot Studio, via Hebbian RUA. Illustrative feedback and first-contact estimates.','-t','36',str(OUT/'throw-final.mp4')]
p=subprocess.Popen(args,stdin=subprocess.PIPE)
for i in range(len(raw)):
 im=compose(Image.fromarray(raw[i]),i/FPS)
 p.stdin.write(im.tobytes())
 if i%150==0:print(i,flush=True)
p.stdin.close()
if p.wait():raise SystemExit('encoding failed')
print('Done')
