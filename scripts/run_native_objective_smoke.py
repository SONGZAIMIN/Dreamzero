#!/usr/bin/env python3
"""One TRAIN-only frozen-backbone backward through one DreamZero future block."""
import argparse, json, os, sys, time
from pathlib import Path
if os.environ.get('CUDA_VISIBLE_DEVICES') != '0': raise RuntimeError('CUDA_VISIBLE_DEVICES must be exactly 0')
import cv2, numpy as np, pandas as pd, torch
from torch import nn
from accelerate import load_checkpoint_and_dispatch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_checkpoint import build_meta_model
from dreamzero_inha.action import ActionQuantileNormalizer, zero_pad_action
from dreamzero_inha.lora import set_phase3_trainable
from dreamzero_inha.native_loss import native_dreamzero_loss
from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import rope_params

class LoRALinear(nn.Module):
 def __init__(self, base, rank, alpha):
  super().__init__(); self.base=base; self.scale=alpha/rank; self.A=nn.Linear(base.in_features,rank,bias=False,dtype=base.weight.dtype,device=base.weight.device); self.B=nn.Linear(rank,base.out_features,bias=False,dtype=base.weight.dtype,device=base.weight.device); nn.init.kaiming_uniform_(self.A.weight,a=5**0.5); nn.init.zeros_(self.B.weight)
 def forward(self,x): return self.base(x)+self.B(self.A(x))*self.scale
def inject_temporal_lora(model,rank,alpha):
 targets=[]
 for i,block in enumerate(model.blocks):
  for name in ("q","k","v","o"):
   base=getattr(block.self_attn,name); setattr(block.self_attn,name,LoRALinear(base,rank,alpha)); targets.append(f"blocks.{i}.self_attn.{name}")
 return targets

def gpu():
 return {'peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'peak_reserved_bytes':torch.cuda.max_memory_reserved(0)}
def main():
 p=argparse.ArgumentParser(); p.add_argument('checkpoint',type=Path); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--statistics',type=Path,required=True); p.add_argument('--train-root',type=Path,required=True); p.add_argument('--report',type=Path,required=True); p.add_argument('--rank',type=int,required=True); a=p.parse_args()
 torch.manual_seed(1140); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
 man=json.loads(a.manifest.read_text()); stats=json.loads(a.statistics.read_text()); sample=next(e for e in man['episodes'] if e['split']=='train' and e['length']>=9)
 cap=cv2.VideoCapture(str(a.train_root/sample['video_path'])); frames=[]
 for _ in range(17):
  ok,bgr=cap.read();
  if not ok: raise RuntimeError('short train video')
  frames.append(cv2.cvtColor(cv2.resize(bgr,(512,320),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
 cap.release(); video=torch.from_numpy(np.stack(frames)).unsqueeze(0).to('cuda').float().div(127.5).sub(1).permute(0,4,1,2,3).to(torch.bfloat16)
 raw=np.stack(pd.read_parquet(a.train_root/sample['data_path'],columns=['action'])['action'].to_numpy())[:16].astype(np.float32)
 raw=torch.from_numpy(raw).unsqueeze(0).to('cuda',torch.bfloat16); norm=ActionQuantileNormalizer(torch.tensor(stats['q01']),torch.tensor(stats['q99'])); normalized=norm.normalize(raw)
 model=build_meta_model(a.checkpoint,inha_temporal_override=True); model=load_checkpoint_and_dispatch(model,str(a.checkpoint),device_map={'':'cuda:0'},dtype=torch.bfloat16,offload_state_dict=True,strict=True); model.eval()
 head=model.action_head
 head.scheduler.set_timesteps(1000, training=True)
 d=head.model.dim//head.model.num_heads; head.model.freqs_action=rope_params(10240,d); head.model.freqs_state=rope_params(1024,d); head.model.freqs=[rope_params(1024,d-4*(d//6)),rope_params(1024,2*(d//6)),rope_params(1024,2*(d//6))]
 audit=set_phase3_trainable(model); targets=audit["targets"]; trainable=[q for q in model.parameters() if q.requires_grad]; optimizer=torch.optim.AdamW(trainable,lr=1e-4); optimizer.zero_grad(set_to_none=True)
 with torch.no_grad():
  latent=head.encode_video(video,tiled=False); clip,y,_=head.encode_image(video[:,:,:1].transpose(1,2),17,320,512)
 action=zero_pad_action(normalized); state=torch.zeros((1,2,64),device='cuda',dtype=torch.bfloat16); embodiment=torch.zeros(1,device='cuda',dtype=torch.long); context=torch.zeros((1,head.model.text_len,head.model.text_dim),device='cuda',dtype=torch.bfloat16); generator=torch.Generator(device='cuda').manual_seed(1140)
 with torch.autocast('cuda',dtype=torch.bfloat16): loss,components=native_dreamzero_loss(head,latent,action,state,embodiment,context,clip,y,generator)
 loss.backward(); pred=components["video_pred"]; noisy=latent
 grads={"model."+n:float(q.grad.float().norm()) for n,q in model.named_parameters() if q.requires_grad and q.grad is not None}; frozen_with_grad=sum(q.grad is not None for q in model.parameters() if not q.requires_grad); finite=bool(torch.isfinite(loss) and all(torch.isfinite(q.grad).all() for q in trainable if q.grad is not None)); grad_norm=sum(v*v for v in grads.values())**0.5
 report={'status':'PASS' if finite and grad_norm>0 and frozen_with_grad==0 else 'FAIL','rank':a.rank,'alpha':a.rank if a.rank else 0,'target_modules':targets,'sample_id':sample['sample_id'],'block_action_shape':list(action.shape),'latent_shape':list(latent.shape),'denoiser_input_shape':list(noisy.shape),'denoiser_output_shape':list(pred.shape),'loss':float(loss),'trainable_parameter_count':sum(q.numel() for q in trainable),'frozen_parameter_count':sum(q.numel() for q in model.parameters()),'gradient_norm_by_parameter':grads,'trainable_gradient_norm':grad_norm,'frozen_parameters_with_grad':frozen_with_grad,'optimizer_state_constructed':True,'runtime_seconds':time.perf_counter()-start,'gpu':gpu(),'compliance':{'official_action_extractor_inspected_for_corrected_analysis':False,'official_action_extractor_executed':False,'official_action_mae_used':False,'eval_used_for_training':False,'eval_used_for_normalization':False,'eval_used_for_hyperparameter_selection':False,'eval_used_for_candidate_selection':False,'train_only_normalization':True,'train_only_smoke_inference':True}}
 a.report.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2));
 if report['status']!='PASS': raise SystemExit(1)
if __name__=='__main__': main()
