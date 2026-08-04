import numpy as np,torch
import torch.nn.functional as F
from dreamzero_inha.geometry import BASELINE_PAD_VERSION,baseline_geometry_spec,preprocess_rgb_frame,preprocess_rgb_video

def reference_baseline(video):
 x=torch.from_numpy(video).float().permute(0,3,1,2)/255
 h,w=video.shape[1:3]; scale=min(320/h,512/w); rh=max(1,round(h*scale)); rw=max(1,round(w*scale))
 x=F.interpolate(x,size=(rh,rw),mode='bilinear',align_corners=False)
 pt=(320-rh)//2; pb=320-rh-pt; pl=(512-rw)//2; pr=512-rw-pl
 return ((F.pad(x,(pl,pr,pt,pb),value=0)-.5)*2).permute(1,0,2,3).contiguous()

def test_a_640x480_geometry_and_baseline_parity():
 spec=baseline_geometry_spec(480,640)
 assert (spec.resized_height,spec.resized_width)==(320,427)
 assert (spec.pad_left,spec.pad_right,spec.pad_top,spec.pad_bottom)==(42,43,0,0)
 x=np.arange(2*480*640*3,dtype=np.uint8).reshape(2,480,640,3)
 actual=preprocess_rgb_video(x)
 assert actual.shape==(3,2,320,512)
 assert torch.equal(actual,reference_baseline(x))
 assert torch.all(actual[:,:,:, :42]==-1) and torch.all(actual[:,:,:,469:]==-1)

def test_b_no_crop_all_edge_markers_survive():
 x=np.zeros((480,640,3),np.uint8)
 x[:12,:,0]=255; x[-12:,:,1]=255; x[:,:12,2]=255; x[:,-12:,0:2]=255
 y=((preprocess_rgb_frame(x)[:,0]+1)*127.5)
 assert y[0,0,256]>200
 assert y[1,-1,256]>200
 assert y[2,160,42]>100
 assert y[0,160,468]>100 and y[1,160,468]>100

def test_c_temporal_geometry_is_deterministic_and_shared():
 frame=np.random.default_rng(7).integers(0,256,(480,640,3),dtype=np.uint8)
 clip=np.stack([frame,frame,frame])
 video=preprocess_rgb_video(clip)
 assert torch.equal(video[:,0],video[:,1]) and torch.equal(video[:,1],video[:,2])
 assert torch.equal(video[:,:1],preprocess_rgb_frame(frame))
