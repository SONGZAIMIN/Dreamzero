#!/usr/bin/env python3
"""Export TRAIN-only original/legacy-crop/baseline-pad geometry evidence."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import cv2,numpy as np
from dreamzero_inha.geometry import baseline_geometry_spec,legacy_center_crop_resize_rgb,preprocess_rgb_frame

p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--train-root',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); a=p.parse_args()
if 'eval' in {part.lower() for part in a.train_root.resolve().parts}: raise RuntimeError('EVAL root rejected')
manifest=json.loads(a.manifest.read_text()); assert manifest.get('eval_used') is False
entry=next(x for x in manifest['episodes'] if x['split']=='train' and int(x['length'])>=17)
cap=cv2.VideoCapture(str(a.train_root/entry['video_path'])); ok,bgr=cap.read(); cap.release()
if not ok: raise RuntimeError('failed to read TRAIN frame')
rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); old=legacy_center_crop_resize_rgb(rgb)
new_tensor=preprocess_rgb_frame(rgb)[:,0]
new=((new_tensor.permute(1,2,0)+1)*127.5).round().clamp(0,255).byte().numpy()
a.output_dir.mkdir(parents=True,exist_ok=True)
for name,image in [('A_original_640x480.png',rgb),('B_legacy_crop_512x320.png',old),('C_full_frame_pad_512x320.png',new)]: cv2.imwrite(str(a.output_dir/name),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
canvas=np.full((520,1664,3),255,np.uint8)
canvas[40:520,0:640]=rgb
canvas[120:440,640:1152]=old
canvas[120:440,1152:1664]=new
for text,x in [('A original TRAIN 640x480',8),('B old crop',648),('C new full-frame pad',1160)]: cv2.putText(canvas,text,(x,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2,cv2.LINE_AA)
cv2.imwrite(str(a.output_dir/'comparison.png'),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
report={'status':'PASS','data_policy':'TRAIN ONLY','eval_used':False,'sample_id':entry['sample_id'],'source_video':entry['video_path'],'source_shape':list(rgb.shape),'legacy_shape':list(old.shape),'new_shape':list(new.shape),'new_geometry':baseline_geometry_spec(*rgb.shape[:2]).as_dict()}
(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
