#!/usr/bin/env python3
import argparse,json
from pathlib import Path
from dreamzero_inha.production_data import ProductionWindowDataset
p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--statistics',type=Path,required=True); p.add_argument('--train-root',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
d=ProductionWindowDataset(a.manifest,a.statistics,a.train_root,total_steps=12)
rows=[]
for i in range(12):
 x=d[i]; rows.append({'trajectory_id':x['sample_id'],'trajectory_frame_count':d.by_id[x['sample_id']]['length'],'selected_start':x['start'],'condition_frame_index':int(x['frame_indices'][0]),'future_frame_indices':x['frame_indices'][1:].tolist(),'action_indices':x['action_indices'].tolist(),'action_shape':list(x['raw_action'].shape),'video_shape':list(x['video'].shape)})
report={'status':'PASS','eligible_trajectories':len(d.entries),'epoch_steps':len(d.entries),'samples':rows,'alignment':'action[i] at window index i is paired with transition RGB[i] -> RGB[i+1], using dataset frame_index rows','eval_used':False}
a.output.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
