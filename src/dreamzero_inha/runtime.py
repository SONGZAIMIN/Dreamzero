from __future__ import annotations
import json
from pathlib import Path
from types import MethodType
import cv2, numpy as np, pandas as pd, torch
from .action import ActionQuantileNormalizer
from .geometry import preprocess_rgb_video
from groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf import FlowUniPCMultistepScheduler
from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import rope_params


def initialize_runtime_tables(head) -> None:
    head.scheduler.set_timesteps(1000, training=True)
    head.trt_engine = None
    d=head.model.dim//head.model.num_heads
    head.model.freqs_action=rope_params(10240,d); head.model.freqs_state=rope_params(1024,d)
    head.model.freqs=[rope_params(1024,d-4*(d//6)),rope_params(1024,2*(d//6)),rope_params(1024,2*(d//6))]


def load_train_episode(entry, train_root: Path, statistics: dict, device="cuda:0") -> dict:
    cap=cv2.VideoCapture(str(train_root/entry["video_path"])); frames=[]
    for _ in range(17):
        ok,bgr=cap.read()
        if not ok: cap.release(); raise RuntimeError(f"short video: {entry['sample_id']}")
        frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    cap.release()
    video=preprocess_rgb_video(np.stack(frames)).unsqueeze(0).to(device=device,dtype=torch.bfloat16)
    raw=np.stack(pd.read_parquet(train_root/entry["data_path"],columns=["action"])["action"].to_numpy())[:16].astype(np.float32)
    raw=torch.from_numpy(raw).unsqueeze(0).to(device,torch.bfloat16)
    normalizer=ActionQuantileNormalizer(torch.tensor(statistics["q01"]),torch.tensor(statistics["q99"]))
    return {"sample_id":entry["sample_id"],"video":video,"raw_action":raw,"normalized_action":normalizer.normalize(raw)}


def encode_episode(head, sample: dict) -> dict:
    with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
        sample["latent"]=head.encode_video(sample.pop("video"),tiled=False)
        # Reconstruct condition pixels from latent source is impossible; load_train_episode callers
        # retain condition explicitly before pop when generation is requested.
    return sample


def save_mp4(video_bcthw: torch.Tensor, path: Path, fps: float=6.0) -> None:
    frames=((video_bcthw[0].float().clamp(-1,1).permute(1,2,3,0)+1)*127.5).round().clamp(0,255).byte().cpu().numpy()
    path.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(frames.shape[2],frames.shape[1]))
    for frame in frames: writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
    writer.release()


def known_action_generate(head, condition_bcthw, model_actions, seed=1140, steps=16):
    head.eval(); device=condition_bcthw.device; dtype=torch.bfloat16
    condition_btchw=condition_bcthw.transpose(1,2)
    context=torch.zeros((1,head.model.text_len,head.model.text_dim),device=device,dtype=dtype)
    with torch.inference_mode(), torch.autocast("cuda",dtype=dtype):
        clip,y,condition_latent=head.encode_image(condition_btchw,17,320,512)
        h,w=condition_latent.shape[-2:]; frame_seqlen=(h//2)*(w//2)
        kv,_=head._create_kv_caches(1,dtype,device,frame_seqlen); cross,_=head._create_crossattn_caches(1,dtype,device)
        head._run_diffusion_steps(condition_latent,torch.zeros((1,1),device=device,dtype=torch.int64),None,None,None,None,[context],frame_seqlen,y[:,:,:1],clip,[kv],[cross],{"start_frame":0,"update_kv_cache":True})
        generated=[]
        for block in range(2):
            scheduler=FlowUniPCMultistepScheduler(num_train_timesteps=head.scheduler.num_train_timesteps,shift=1,use_dynamic_shifting=False)
            for name in ("multistep_uni_p_bh_update","multistep_uni_c_bh_update"):
                compiled=getattr(scheduler,name); setattr(scheduler,name,MethodType(compiled.__wrapped__,scheduler))
            scheduler.set_timesteps(steps,device=device,shift=head.sigma_shift)
            latent=torch.randn((1,2,16,h,w),device=device,dtype=dtype,generator=torch.Generator(device=device).manual_seed(seed+block))
            action=model_actions[:,block*8:(block+1)*8]; state=torch.zeros((1,1,64),device=device,dtype=dtype); embodiment=torch.zeros(1,device=device,dtype=torch.long)
            for index,ts in enumerate(scheduler.timesteps):
                timestep=torch.full((1,2),int(ts.item()),device=device,dtype=torch.int64); action_t=torch.zeros((1,8),device=device,dtype=torch.int64)
                pred=head._run_diffusion_steps(latent.transpose(1,2),timestep,action,action_t,state,embodiment,[context],2*frame_seqlen,y[:,:,1+2*block:3+2*block],clip,[kv],[cross],{"start_frame":1+2*block,"update_kv_cache":False})[0][0]
                latent=scheduler.step(pred.transpose(1,2),ts,latent,step_index=index,return_dict=False)[0]
            generated.append(latent.transpose(1,2))
            if block==0:
                head._run_diffusion_steps(generated[-1],torch.zeros((1,2),device=device,dtype=torch.int64),None,None,None,None,[context],2*frame_seqlen,y[:,:,1:3],clip,[kv],[cross],{"start_frame":1,"update_kv_cache":True})
        internal=torch.cat([condition_latent,*generated],dim=2); decoded=head.vae.decode(internal); future=decoded[:,:,1:17].float()
    return future,internal
