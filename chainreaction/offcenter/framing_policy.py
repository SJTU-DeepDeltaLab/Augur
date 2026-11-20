"""Frozen off-center framing sequence: direction -> reduced amplitude -> increased fill -> other mechanism candidates; only
initial geometry. Compact plans store all random directions, amplitudes and fills of every candidate, so iterating
draws no random numbers and reads no trajectories.
"""
from __future__ import annotations
import hashlib
from collections import Counter
import numpy as np
from chainreaction.offcenter.camera_math import project_envelope
from chainreaction.offcenter.size_geometry import object_corners, project_boxes
from chainreaction.offcenter import keepout_layout as LAYOUT
DIRECTIONS=[('right',1,0),('up_right',1,-1),('up',0,-1),('up_left',-1,-1),('left',-1,0),('down_left',-1,1),('down',0,1),('down_right',1,1)]

def candidates(it,sp,stats=None,check_props=True):
    """Only removes candidates that fail on static geometry; every kept candidate is still decided by the full Blender visibility check."""
    stats=stats if stats is not None else Counter();ids,corners=object_corners(sp);env=it['framing_envelope'];policy=it['framing_policy']
    for cp,source in enumerate(it['cands']):
        ci=source['candidate_id'];frozen=source['frozen_fallback']
        for fi,fill in enumerate(frozen['fill_levels']):
            camera={k:source[k] for k in ('azimuth_deg','delta_deg','elevation_deg','lens_mm','candidate_id')};camera['target_fill']=fill
            _,sizes=project_boxes(corners,env,camera)
            if float(min(sizes))<policy['minimum_object_px']:
                stats['initial_size_levels_rejected']+=1;continue
            b=project_envelope(env,camera)['bbox']
            for ai,amp in enumerate(frozen['amplitudes']):
                for di,direction in enumerate(frozen['direction_order'] if amp else frozen['direction_order'][:1]):
                    _,dx,dy=DIRECTIONS[direction];du,dv=amp*dx,amp*dy;box=[b[0]+du,1-b[3]+dv,b[2]+du,1-b[1]+dv]
                    if min(box[:2])<.025-1e-8 or max(box[2:])>.975+1e-8:stats['envelope_border_rejected']+=1;continue
                    sx,sy=-du,dv*360/640;offset=max(abs(sx),abs(sy*640/360));bboxoffset=max(abs((box[0]+box[2])/2-.5),abs((box[1]+box[3])/2-.5))
                    if offset<policy['minimum_offset'] or bboxoffset<policy['bbox_offset_safety_minimum']:
                        stats['dual_center_rejected']+=1;continue
                    c={**camera,'shift_x':sx,'shift_y':sy,'envelope_bbox2d':box,'envelope_bbox2d_convention':'normalized_top_left',
                       'attempt_id':f'c{ci}_f{fi}_a{ai}_d{di}','fallback_stage':fi,'candidate_position':cp,'fill_step':fi,'amplitude_step':ai,'direction_step':di,
                       'offset_direction':DIRECTIONS[direction][0],'offset_uv':[du,dv],'offset_max':offset,'offset_bbox_max':bboxoffset,'predicted_minimum_object_px':float(min(sizes))}
                    if check_props:
                        okay,reason,_=LAYOUT.placement(it,sp,c)
                        if not okay:stats['static_props_'+reason]+=1;continue
                    stats['yielded_candidates']+=1;yield c
