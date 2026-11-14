"""Shared CPU pinhole observation primitives: intrinsics, raster, visibility."""
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
import trimesh


def intrinsics(spec: dict) -> np.ndarray:
    width, height = spec['resolution_px']
    focal = width / (2 * np.tan(np.deg2rad(spec['horizontal_fov_deg']) / 2))
    return np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1.]])


def rod(a: np.ndarray, b: np.ndarray, radius: float) -> trimesh.Trimesh:
    mesh = trimesh.creation.cylinder(radius=radius, height=np.linalg.norm(b-a), sections=10)
    mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], b-a))
    mesh.apply_translation((a+b)/2)
    return mesh


def clip_depth(triangle: np.ndarray, near: float, far: float) -> list:
    """Clip only rare triangles crossing the camera near/far planes."""
    polygon = list(triangle)
    for plane, sign in [(near, 1), (far, -1)]:
        clipped = []
        for i, current in enumerate(polygon):
            previous = polygon[i-1]
            inside = sign*(current[2]-plane) >= 0
            previous_inside = sign*(previous[2]-plane) >= 0
            if inside != previous_inside:
                ratio = (plane-previous[2])/(current[2]-previous[2])
                clipped.append(previous+ratio*(current-previous))
            if inside:
                clipped.append(current)
        polygon = clipped
        if not polygon:
            return []
    return [np.array([polygon[0],polygon[i],polygon[i+1]]) for i in range(1,len(polygon)-1)]


@njit(cache=True)
def pinhole_raster(triangles, inverse_z, colors, identifiers, width, height):
    rgb = np.full((height, width, 3), 242, dtype=np.uint8)
    depth = np.full((height, width), np.inf)
    actor = np.zeros((height, width), dtype=np.int32)
    for k in range(len(triangles)):
        t = triangles[k]
        x0,y0=t[0]; x1,y1=t[1]; x2,y2=t[2]
        det=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(det)<1e-8:
            continue
        left=max(0,int(np.floor(min(x0,x1,x2)))); right=min(width-1,int(np.ceil(max(x0,x1,x2))))
        top=max(0,int(np.floor(min(y0,y1,y2)))); bottom=min(height-1,int(np.ceil(max(y0,y1,y2))))
        for y in range(top,bottom+1):
            for x in range(left,right+1):
                a=((y1-y2)*(x+.5-x2)+(x2-x1)*(y+.5-y2))/det
                b=((y2-y0)*(x+.5-x2)+(x0-x2)*(y+.5-y2))/det
                c=1-a-b
                if a>=-1e-7 and b>=-1e-7 and c>=-1e-7:
                    # Perspective-correct camera depth is reciprocal-linear in screen space.
                    z=1/(a*inverse_z[k,0]+b*inverse_z[k,1]+c*inverse_z[k,2])
                    if z<depth[y,x]:
                        depth[y,x]=z;rgb[y,x]=colors[k];actor[y,x]=identifiers[k]
    return rgb,actor


def observe(meshes: list, pose: np.ndarray, spec: dict) -> tuple:
    width,height=spec['resolution_px']; k=intrinsics(spec)
    screen,z,colors,ids=[],[],[],[]
    light=np.array([-.3,-.4,.86]);light/=np.linalg.norm(light)
    names={index+1:name for index,(name,_,_) in enumerate(meshes)}
    for index,(name,mesh,color) in enumerate(meshes):
        vertices=(mesh.vertices-pose[:3,3])@pose[:3,:3]
        triangles=vertices[mesh.faces]
        low=triangles[:,:,2].min(1);high=triangles[:,:,2].max(1)
        inside=(low>=spec['near_m'])&(high<=spec['far_m'])
        crossing=(high>=spec['near_m'])&(low<=spec['far_m'])&~inside
        selected=triangles[inside]
        normals=mesh.face_normals[inside]
        if crossing.any():
            extras=[];extra_normals=[]
            for face in np.flatnonzero(crossing):
                clipped=clip_depth(triangles[face],spec['near_m'],spec['far_m'])
                extras.extend(clipped);extra_normals.extend([mesh.face_normals[face]]*len(clipped))
            if extras:
                selected=np.concatenate([selected,np.array(extras)])
                normals=np.concatenate([normals,np.array(extra_normals)])
        if len(selected)==0:
            continue
        projected=selected[:,:,:2]/selected[:,:,2:3]*k[0,0]+np.array([width/2,height/2])
        visible=(projected[:,:,0].max(1)>=0)&(projected[:,:,0].min(1)<width)&(projected[:,:,1].max(1)>=0)&(projected[:,:,1].min(1)<height)
        screen.append(projected[visible]);z.append(1/selected[visible,:,2])
        shade=.38+.57*np.maximum(0,normals@light)+.12*np.maximum(0,-normals[:,0])
        shaded=np.clip(np.array(color)[None,:]*shade[:,None],0,255).astype(np.uint8)
        if name.startswith('shadow/'):
            shaded[:]=[172,166,149]
        colors.append(shaded[visible]);ids.append(np.full(np.count_nonzero(visible),index+1,dtype=np.int32))
    rgb,actors=pinhole_raster(np.concatenate(screen),np.concatenate(z),np.concatenate(colors),np.concatenate(ids),width,height)
    return rgb,actors,names


def visibility(meshes: list, pose: np.ndarray, spec: dict, actors: np.ndarray, names: dict) -> dict:
    target=[m for m in meshes if m[0]=='temporary_carrot']
    _,silhouette,_=observe(target,pose,spec)
    mask=silhouette>0; denominator=int(mask.sum())
    target_id=next(i for i,n in names.items() if n=='temporary_carrot')
    visible=int((actors==target_id).sum())
    occluders={}
    for actor,count in zip(*np.unique(actors[mask & (actors!=target_id)],return_counts=True)):
        occluders[names.get(int(actor),'background')]=int(count)
    vertices=(target[0][1].vertices-pose[:3,3])@pose[:3,:3]
    k=intrinsics(spec); uv=vertices[:,:2]/vertices[:,2:3]*k[0,0]+k[:2,2]
    width,height=spec['resolution_px']
    in_frame=bool((vertices[:,2]>spec['near_m']).all() and (vertices[:,2]<spec['far_m']).all()
                  and (uv>=0).all() and (uv[:,0]<width).all() and (uv[:,1]<height).all())
    return {'carrot_entirely_in_frustum':in_frame,'projected_carrot_bounds_px':[uv.min(0).tolist(),uv.max(0).tolist()],
            'carrot_alone_pixels':denominator,'visible_carrot_pixels':visible,
            'visible_fraction':visible/max(1,denominator),'occluder_pixel_counts':occluders}


def save_sensor(rgb: np.ndarray, spec: dict, font: Path, path: Path) -> None:
    # Preserve the configured sensor resolution and pinhole viewport. Only an annotation overlay is added.
    image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
    draw.rectangle((0,0,image.width,67),fill='#f2f2f2')
    draw.text((20,5),spec['name']+' · 透视投影',font=ImageFont.truetype(str(font),23),fill='#172c40')
    draw.text((20,36),'CPU 静态预览，Isaac 相机出帧尚未验证',font=ImageFont.truetype(str(font),20),fill='#9f4628')
    image.save(path)
