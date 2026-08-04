from __future__ import annotations
import subprocess,tempfile
from pathlib import Path
import cv2,torch

def save_h264_mp4(video_bcthw:torch.Tensor,path:Path,fps=6):
 frames=((video_bcthw[0].float().clamp(-1,1).permute(1,2,3,0)+1)*127.5).round().clamp(0,255).byte().cpu().numpy()
 if frames.shape!=(16,320,512,3): raise ValueError(f'competition output must be (16,320,512,3), got {frames.shape}')
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='dreamzero_h264_') as td:
  raw=Path(td)/'raw.mp4'; w=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),float(fps),(512,320))
  if not w.isOpened(): raise RuntimeError('OpenCV intermediate writer failed')
  for f in frames: w.write(cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
  w.release()
  subprocess.run(['ffmpeg','-y','-v','error','-i',str(raw),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','-r',str(fps),str(path)],check=True)
