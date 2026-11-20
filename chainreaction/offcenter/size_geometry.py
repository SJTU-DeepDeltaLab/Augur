"""Static first-frame projection of object boxes; reads only the initial spec (no trajectories, outcomes or evaluation data)."""
from __future__ import annotations
import math
import numpy as np
from chainreaction.offcenter.camera_math import project_envelope

_CORNERS=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],float)

def rotation(q):
    w,x,y,z=np.asarray(q,float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])

def object_corners(spec):
    """Same eight-corner bound_box convention as the rendered tracks_2d; added props and static parts are not included."""
    objects=list(spec['objects']);tr=spec.get('trigger') or {};kind=tr.get('kind')
    if kind in ('pendulum','sliding_block','rolling_ball','wheeled_sled'):
        shape='sphere' if kind in ('pendulum','rolling_ball') else tr.get('shape','box')
        objects=objects+[dict(tr,logical_id='trigger',shape=shape,body_kind='dynamic')]
    result=[];ids=[]
    for o in objects:
        if o.get('body_kind','dynamic')!='dynamic':continue
        if o.get('shape')=='sphere':size=np.repeat(float(o['radius_m'])*2,3)
        elif o.get('shape')=='cylinder':size=np.array([float(o['radius_m'])*2,float(o['radius_m'])*2,float(o.get('length_m',(o.get('size_xyz_m') or [0,0,2*o['radius_m']])[2]))])
        else:size=np.asarray(o['size_xyz_m'],float)
        q=o.get('quaternion_wxyz',[1.,0.,0.,0.]);xyz=np.asarray(o['position_m'],float)
        result.append((_CORNERS*size/2)@rotation(q).T+xyz);ids.append(o['logical_id'])
    return ids,np.asarray(result,float)

def camera_RT(envelope,camera):
    p=project_envelope(envelope,camera);center=(np.array(envelope['min'])+np.array(envelope['max']))/2
    az,el=map(math.radians,(camera['azimuth_deg'],camera['elevation_deg']))
    back=np.array([math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)])
    right=np.array([-math.sin(az),math.cos(az),0.]);up=np.cross(back,right)
    R=np.stack([right,-up,-back]);C=center+p['distance']*back
    return R,C

def project_boxes(corners,envelope,camera,width=640,height=360):
    R,C=camera_RT(envelope,camera);p=(corners-C)@R.T
    f=camera['lens_mm']/36*width;cx=width/2-camera.get('shift_x',0)*width;cy=height/2+camera.get('shift_y',0)*width
    u=(f*p[...,0]/p[...,2]+cx)/width;v=(f*p[...,1]/p[...,2]+cy)/height
    boxes=np.stack([u.min(1),v.min(1),u.max(1),v.max(1),p[...,2].min(1)],-1)
    sizes=np.sqrt(np.maximum(0,(boxes[:,2]-boxes[:,0])*width*(boxes[:,3]-boxes[:,1])*height))
    return boxes,sizes

def quantiles(sizes):
    return {f'p{q}':float(np.percentile(sizes,q)) for q in (10,25,50,75,90)}
