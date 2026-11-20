"""Camera math of the fixed cameras (same as the scene builder), plus the off-center lens shift; uses only the frozen
per-mechanism design envelope, never per-item trajectories.
"""
from __future__ import annotations
import math
import numpy as np


def project_envelope(envelope, camera, width=1280, height=720):
    """Projection of the eight envelope corners, consistent with Blender's AUTO/HORIZONTAL sensor fit and 36 mm sensor."""
    lo, hi = np.asarray(envelope['min'], float), np.asarray(envelope['max'], float)
    center = (lo + hi) / 2
    points = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - center
    az, el = math.radians(camera['azimuth_deg']), math.radians(camera['elevation_deg'])
    back = np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
    right = np.array([-math.sin(az), math.cos(az), 0.])
    up = np.cross(back, right)
    factor = float(camera['lens_mm']) / 36.
    aspect = width / height
    span = float(max(hi-lo))
    def project(dist):
        depth = dist - points @ back
        uv = np.stack((.5 + points @ right / depth * factor, .5 + points @ up / depth * factor * aspect), -1)
        return uv
    dist = span * 2.2
    for _ in range(28):
        uv = project(dist)
        ext = np.ptp(uv, axis=0)
        env_max = float(max(ext))
        if env_max > .94:
            dist *= (env_max/.90)**.9
            continue
        ratio = env_max / float(camera['target_fill'])
        if abs(ratio-1.) < .01:
            break
        if ratio < 1. and env_max/max(ratio,1e-6) > .94:
            break
        dist = max(dist * ratio**.85, span*.1)
    uv = project(dist)
    return {'bbox': [float(uv[:,0].min()),float(uv[:,1].min()),float(uv[:,0].max()),float(uv[:,1].max())],
            'location': (center+dist*back).tolist(), 'distance':dist, 'aspect':aspect}


def shift_for_envelope(envelope, camera, rng, width=1280, height=720, border=.025):
    """Pick a random image side, then an offset within 45-95% of the admissible margin in that direction."""
    p=project_envelope(envelope,camera,width,height)
    x0,y0,x1,y1=p['bbox']; aspect=p['aspect']
    base=np.array([(x0+x1)/2-.5, (y0+y1)/2-.5])
    lower=np.array([x1-(1-border), y1-(1-border)])
    upper=np.array([x0-border, y0-border])
    if np.any(lower>upper):
        raise ValueError('the design envelope does not fit into the frame')
    signed=rng.uniform(-.45,.45,2)
    axis=int(rng.integers(2)); signed[axis]=float(rng.choice([-1,1]))*float(rng.uniform(.45,.95))
    shift=base+np.where(signed>=0, (upper-base)*signed, (base-lower)*signed)
    sx,sy=float(shift[0]),float(shift[1]/aspect)
    bbox=[x0-sx,y0-sy*aspect,x1-sx,y1-sy*aspect]
    assert min(bbox[:2])>=border-1e-9 and max(bbox[2:])<=1-border+1e-9
    return {'shift_x':round(sx,9),'shift_y':round(sy,9), 'envelope_bbox2d':[bbox[0],1-bbox[3],bbox[2],1-bbox[1]], 'envelope_bbox2d_convention':'normalized_top_left',
            'shift_axis':axis, 'shift_fraction':signed.tolist()}
