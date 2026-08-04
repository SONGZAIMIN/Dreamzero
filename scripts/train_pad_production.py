#!/usr/bin/env python3
"""TRAIN-only DreamZero-INHA trainer with baseline full-frame pad geometry."""
from __future__ import annotations
import argparse,hashlib,json,math,os,random,sys,time
from pathlib import Path
if os.environ.get('CUDA_VISIBLE_DEVICES')!='0': raise RuntimeError("production trainer requires CUDA_VISIBLE_DEVICES exactly '0'")
import numpy as np,torch
from torch.utils.data import DataLoader,Subset
from accelerate import load_checkpoint_and_dispatch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_checkpoint import build_meta_model
from dreamzero_inha.action import zero_pad_action
from dreamzero_inha.lora import set_phase3_trainable
from dreamzero_inha.native_loss import native_dreamzero_loss
from dreamzero_inha.runtime import initialize_runtime_tables
from dreamzero_inha.production_data import ProductionWindowDataset
from dreamzero_inha.geometry import BASELINE_PAD_VERSION, baseline_geometry_spec

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def norms(params):
 v=[p.grad.detach().float().norm() for p in params if p.grad is not None]
 return float(torch.stack(v).norm()) if v else 0.0
def mem():
 return {'allocated':torch.cuda.memory_allocated(0),'reserved':torch.cuda.memory_reserved(0),'peak_allocated':torch.cuda.max_memory_allocated(0),'peak_reserved':torch.cuda.max_memory_reserved(0)}
def metadata(a,manifest_hash,eligible):
 spec=baseline_geometry_spec(480,640).as_dict()
 return {"base_checkpoint":str(a.checkpoint.resolve()),"manifest_sha256":manifest_hash,"normalization_path":str(a.statistics.resolve()),"normalization_sha256":sha(a.statistics),"eligible_trajectories":eligible,"data_policy":{"training_source":"TRAIN ONLY","normalization_source":"TRAIN ONLY","validation_source":"TRAIN split only","eval_used_for_training":False},"condition_frames":1,"future_frames":16,"internal_rgb_frames":17,"latent_frames":5,"future_blocks":2,"actions_per_block":8,"action_shape":[16,6],"geometry":{"version":BASELINE_PAD_VERSION,"policy":"full-frame aspect-ratio-preserving bilinear resize then centered zero pad",**spec,"model_hw":[320,512],"decoded_hw":[320,512],"output_hw":[320,512]},"video":{"codec":"h264/libx264","pixel_format":"yuv420p","fps":6,"frames":16,"condition_included":True,"frame_selection":"condition + predicted future [0:15]"},"lora":{"targets":"blocks.0..39.self_attn.{q,k,v,o}","rank":4,"alpha":4},"action_input":{"raw_dim":6,"model_dim":32,"layout":"[6 normalized real | 26 exact zeros]"},"git":{"available":False,"reason":"repository has no .git directory"},"worker_rng":"window schedule is a pure function of seed, epoch and sample_id; worker execution order does not affect selection"}
def save_ck(path,model,opt,sched,step,a,audit,stats,manifest_hash,eligible,loader_gen):
 payload={'format':'dreamzero_inha_pad_official_action_v2','global_step':step,'epoch':step//eligible,'sampler_position':step%eligible,'next_global_index':step,'model_trainable':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'python_rng_state':random.getstate(),'numpy_rng_state':np.random.get_state(),'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state(0),'train_cuda_generator_state':a.cuda_gen.get_state(),'dataloader_generator_state':loader_gen.get_state(),'normalization':stats,'metadata':metadata(a,manifest_hash,eligible),'config':vars(a.snapshot),'parameter_audit':audit}
 path.parent.mkdir(parents=True,exist_ok=True); torch.save(payload,path)
def load_ck(path,model,opt,sched,a,manifest_hash,eligible,loader_gen):
 p=torch.load(path,map_location='cpu',weights_only=False)
 if p.get('format')!='dreamzero_inha_pad_official_action_v2': raise RuntimeError('resume checkpoint is not a corrected official-action experiment')
 if p['metadata']['manifest_sha256']!=manifest_hash or p['metadata']['eligible_trajectories']!=eligible: raise RuntimeError('resume data identity mismatch')
 if p['metadata']['geometry']['version']!=BASELINE_PAD_VERSION: raise RuntimeError('resume geometry mismatch')
 named=dict(model.named_parameters()); expected={n for n,q in model.named_parameters() if q.requires_grad}
 if set(p['model_trainable'])!=expected: raise RuntimeError('resume trainable key mismatch')
 with torch.no_grad():
  for n,v in p['model_trainable'].items(): named[n].copy_(v.to(named[n].device,named[n].dtype))
 opt.load_state_dict(p['optimizer'])
 for st in opt.state.values():
  for k,v in st.items():
   if torch.is_tensor(v): st[k]=v.cuda()
 sched.load_state_dict(p['scheduler']); random.setstate(p['python_rng_state']); np.random.set_state(p['numpy_rng_state']); torch.set_rng_state(p['torch_rng_state']); torch.cuda.set_rng_state(p['cuda_rng_state'],0); a.cuda_gen.set_state(p['train_cuda_generator_state']); loader_gen.set_state(p['dataloader_generator_state'])
 return int(p['global_step'])
def main():
 p=argparse.ArgumentParser(); p.add_argument('checkpoint',type=Path); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--statistics',type=Path,required=True); p.add_argument('--train-root',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--report',type=Path,required=True); p.add_argument('--steps',type=int,required=True); p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--warmup',type=int,default=50); p.add_argument('--weight-decay',type=float,default=.01); p.add_argument('--grad-clip',type=float,default=1.0); p.add_argument('--seed',type=int,default=1140); p.add_argument('--num-workers',type=int,default=4); p.add_argument('--prefetch-factor',type=int,default=2); p.add_argument('--checkpoint-interval',type=int,default=250); p.add_argument('--resume',type=Path)
 a=p.parse_args()
 if torch.cuda.device_count()!=1: raise RuntimeError(f'expected exactly one visible CUDA device, got {torch.cuda.device_count()}')
 random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0); a.cuda_gen=torch.Generator(device='cuda').manual_seed(a.seed)
 manifest_hash=sha(a.manifest); stats=json.loads(a.statistics.read_text()); ds=ProductionWindowDataset(a.manifest,a.statistics,a.train_root,a.seed,a.steps,BASELINE_PAD_VERSION)
 print("DATA POLICY:\ntraining source: TRAIN ONLY\nnormalization source: TRAIN ONLY\nvalidation source: TRAIN split only\nEVAL used for training: NO",flush=True)
 eligible=len(ds.entries)
 model=build_meta_model(a.checkpoint,inha_temporal_override=True); model=load_checkpoint_and_dispatch(model,str(a.checkpoint),device_map={'':'cuda:0'},dtype=torch.bfloat16,offload_state_dict=True,strict=True); head=model.action_head; initialize_runtime_tables(head)
 audit=set_phase3_trainable(model); trainable=[q for q in model.parameters() if q.requires_grad]
 opt=torch.optim.AdamW(trainable,lr=a.lr,weight_decay=a.weight_decay)
 def lrfn(step): return (step+1)/a.warmup if step<a.warmup else 1.
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lrfn)
 from types import SimpleNamespace
 a.snapshot=SimpleNamespace(steps=a.steps,lr=a.lr,warmup=a.warmup,weight_decay=a.weight_decay,grad_clip=a.grad_clip,seed=a.seed,num_workers=a.num_workers,prefetch_factor=a.prefetch_factor,checkpoint_interval=a.checkpoint_interval,geometry=BASELINE_PAD_VERSION,physical_batch=1,gradient_accumulation=1,bf16=True,gradient_checkpointing=True,flash_attention=True)
 loader_gen=torch.Generator().manual_seed(a.seed+999); start=0
 if a.resume: start=load_ck(a.resume,model,opt,sched,a,manifest_hash,eligible,loader_gen)
 indices=range(start,a.steps); subset=Subset(ds,indices)
 kwargs={'batch_size':None,'num_workers':a.num_workers,'pin_memory':True,'generator':loader_gen}
 if a.num_workers: kwargs.update(prefetch_factor=a.prefetch_factor,persistent_workers=True)
 loader=DataLoader(subset,**kwargs)
 context=torch.zeros((1,head.model.text_len,head.model.text_dim),device='cuda',dtype=torch.bfloat16); state=torch.zeros((1,2,64),device='cuda',dtype=torch.bfloat16); embodiment=torch.zeros(1,device='cuda',dtype=torch.long)
 a.output_dir.mkdir(parents=True,exist_ok=True); metrics=[]; wall=time.perf_counter(); last=time.perf_counter(); head.model.train()
 for batch in loader:
  data_wait=time.perf_counter()-last; step=int(batch['global_index'])+1
  video=batch['video'].unsqueeze(0).cuda(non_blocking=True).to(torch.bfloat16); raw=batch['raw_action'].unsqueeze(0).cuda(non_blocking=True).to(torch.bfloat16); normalized=batch['normalized_action'].unsqueeze(0).cuda(non_blocking=True).to(torch.bfloat16)
  if video.shape!=(1,3,17,320,512) or raw.shape!=(1,16,6): raise RuntimeError(f'contract mismatch {video.shape} {raw.shape}')
  enc0=time.perf_counter()
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   latent=head.encode_video(video,tiled=False); clip,y,_=head.encode_image(video[:,:,:1].transpose(1,2),17,320,512)
  torch.cuda.synchronize(); encode_time=time.perf_counter()-enc0; del video
  opt.zero_grad(set_to_none=True); action=zero_pad_action(normalized); train0=time.perf_counter()
  with torch.autocast('cuda',dtype=torch.bfloat16): loss,parts=native_dreamzero_loss(head,latent,action,state,embodiment,context,clip,y,a.cuda_gen)
  if not torch.isfinite(loss): raise RuntimeError(f'nonfinite loss step {step}')
  loss.backward(); lg=norms(q for n,q in model.named_parameters() if 'lora_' in n); wg=norms(head.model.action_encoder.W1.parameters())
  if min(lg,wg)<=0: raise RuntimeError(f'zero gradient step {step}: {lg} {wg}')
  total=float(torch.nn.utils.clip_grad_norm_(trainable,a.grad_clip)); opt.step(); sched.step(); torch.cuda.synchronize(); train_time=time.perf_counter()-train0
  row={'step':step,'epoch':int(batch['epoch']),'position':int(batch['position']),'sample_id':batch['sample_id'],'window_start':int(batch['start']),'loss':float(loss.detach()),'dynamics_loss':float(parts['dynamics_loss']),'action_loss':float(parts['action_loss']),'lora_grad_norm':lg,'action_w1_grad_norm':wg,'total_grad_norm_before_clip':total,'lr':sched.get_last_lr()[0],'data_wait_seconds':data_wait,'encode_seconds':encode_time,'train_seconds':train_time,'step_seconds':data_wait+encode_time+train_time,**mem()}; metrics.append(row)
  if step==1 or step%10==0: print(json.dumps(row),flush=True)
  if step%a.checkpoint_interval==0 or step==a.steps: save_ck(a.output_dir/'checkpoints'/f'step_{step:06d}.pt',model,opt,sched,step,a,audit,stats,manifest_hash,eligible,loader_gen)
  del latent,clip,y,raw,normalized,action,loss; last=time.perf_counter()
 final=a.output_dir/'checkpoints'/f'step_{a.steps:06d}.pt'
 report={'status':'PASS','start_step':start,'final_step':a.steps,'eligible_trajectories':eligible,'epoch_steps':eligible,'metrics':metrics,'wall_seconds':time.perf_counter()-wall,'gpu':mem(),'loader':{'num_workers':a.num_workers,'prefetch_factor':a.prefetch_factor,'persistent_workers':bool(a.num_workers),'pin_memory':True,'bounded_prefetch_windows':a.num_workers*a.prefetch_factor},'checkpoint':str(final),'parameter_audit':audit,'compliance':{'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'visible_cuda_devices':torch.cuda.device_count(),'gpu1_used':False,'eval_touched':False,'official_extractor_used':False}}
 a.report.parent.mkdir(parents=True,exist_ok=True); a.report.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='metrics'},indent=2))
if __name__=='__main__': main()
