from __future__ import annotations
import hashlib, json
from dataclasses import dataclass
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from .action import ActionQuantileNormalizer
from .geometry import BASELINE_PAD_VERSION, LEGACY_CROP_VERSION, preprocess_rgb_video

TARGET_HW=(320,512)

def center_crop_resize_rgb(rgb: np.ndarray, target_hw=TARGET_HW) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected HWC RGB, got {rgb.shape}")
    th,tw=target_hw; h,w=rgb.shape[:2]; target=tw/th; source=w/h
    if source > target:
        crop_w=max(1,round(h*target)); left=(w-crop_w)//2; rgb=rgb[:,left:left+crop_w]
    elif source < target:
        crop_h=max(1,round(w/target)); top=(h-crop_h)//2; rgb=rgb[top:top+crop_h]
    return cv2.resize(rgb,(tw,th),interpolation=cv2.INTER_AREA)

@dataclass(frozen=True)
class WindowSpec:
    global_index:int; epoch:int; position:int; sample_id:str; start:int; frame_indices:tuple; action_indices:tuple

class DeterministicWindowSchedule:
    def __init__(self, entries:list[dict], seed:int):
        self.entries=entries; self.seed=int(seed); self._epoch=None; self._order=None
    def __len__(self): return len(self.entries)
    def _permutation(self,epoch:int):
        if self._epoch!=epoch:
            g=torch.Generator().manual_seed(self.seed+epoch)
            self._order=torch.randperm(len(self.entries),generator=g).tolist(); self._epoch=epoch
        return self._order
    def spec(self,global_index:int)->WindowSpec:
        n=len(self.entries); epoch=global_index//n; pos=global_index%n
        entry=self.entries[self._permutation(epoch)[pos]]
        max_start=int(entry['length'])-17
        digest=hashlib.sha256(f"{self.seed}:{epoch}:{entry['sample_id']}".encode()).digest()
        start=int.from_bytes(digest[:8],'big')%(max_start+1)
        return WindowSpec(global_index,epoch,pos,entry['sample_id'],start,tuple(range(start,start+17)),tuple(range(start,start+16)))

class ProductionWindowDataset(Dataset):
    def __init__(self,manifest_path:Path,statistics_path:Path,train_root:Path,seed=1140,total_steps=None,geometry=LEGACY_CROP_VERSION):
        self.manifest_path=Path(manifest_path); self.statistics_path=Path(statistics_path); self.train_root=Path(train_root)
        self.manifest=json.loads(self.manifest_path.read_text()); self.statistics=json.loads(self.statistics_path.read_text())
        digest=hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
        if self.statistics['manifest_sha256']!=digest: raise RuntimeError('normalization manifest hash mismatch')
        if self.manifest.get('eval_used') is not False: raise RuntimeError('manifest eval firewall failed')
        self.entries=[e for e in self.manifest['episodes'] if e['split']=='train' and int(e['length'])>=17]
        if any('eval' in (e['video_path']+' '+e['data_path']).lower() for e in self.entries): raise RuntimeError('eval path in TRAIN dataset')
        root_parts={part.lower() for part in self.train_root.resolve().parts}
        if 'eval' in root_parts or 'test' in root_parts: raise RuntimeError(f'training root rejected by EVAL firewall: {self.train_root}')
        if geometry not in {LEGACY_CROP_VERSION,BASELINE_PAD_VERSION}: raise ValueError(f'unknown geometry: {geometry}')
        self.geometry=geometry
        self.by_id={e['sample_id']:e for e in self.entries}; self.schedule=DeterministicWindowSchedule(self.entries,seed)
        self.total_steps=total_steps or len(self.entries)
        self.normalizer=ActionQuantileNormalizer(torch.tensor(self.statistics['q01']),torch.tensor(self.statistics['q99']))
    def __len__(self): return self.total_steps
    def spec(self,index): return self.schedule.spec(index)
    def __getitem__(self,index):
        spec=self.spec(int(index)); e=self.by_id[spec.sample_id]
        cap=cv2.VideoCapture(str(self.train_root/e['video_path'])); cap.set(cv2.CAP_PROP_POS_FRAMES,spec.start); frames=[]
        for expected in spec.frame_indices:
            ok,bgr=cap.read()
            if not ok: cap.release(); raise RuntimeError(f"short video {spec.sample_id} at frame {expected}")
            frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        cap.release()
        table=pd.read_parquet(self.train_root/e['data_path'],columns=['action','frame_index'])
        frame_index=table['frame_index'].to_numpy()
        expected=np.arange(len(table))
        if not np.array_equal(frame_index,expected): raise RuntimeError(f"non-contiguous frame_index: {spec.sample_id}")
        raw=np.stack(table['action'].iloc[spec.start:spec.start+16].to_numpy()).astype(np.float32)
        if raw.shape!=(16,6) or not np.isfinite(raw).all(): raise RuntimeError(f"bad action {spec.sample_id}: {raw.shape}")
        if self.geometry==BASELINE_PAD_VERSION:
            video=preprocess_rgb_video(np.stack(frames))
        else:
            processed=np.stack([center_crop_resize_rgb(frame) for frame in frames])
            video=torch.from_numpy(processed).permute(3,0,1,2).float().div(127.5).sub(1)
        raw_t=torch.from_numpy(raw); normalized=self.normalizer.normalize(raw_t)
        return {'video':video,'raw_action':raw_t,'normalized_action':normalized,'sample_id':spec.sample_id,'global_index':spec.global_index,'epoch':spec.epoch,'position':spec.position,'start':spec.start,'frame_indices':torch.tensor(spec.frame_indices),'action_indices':torch.tensor(spec.action_indices)}
