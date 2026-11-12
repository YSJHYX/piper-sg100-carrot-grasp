"""CPU pinhole observations, camera placement overview, and rigid-mount checks."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
import trimesh

from geometry import points, transform
from preview import ROOT, render, scene

CAMERA_KEYS = ('fixed_head', 'wrist')


def camera_poses(cfg: dict, flange: np.ndarray) -> dict:
    poses = {}
    for key in CAMERA_KEYS:
        spec = cfg['observation_cameras'][key]
        parent = np.eye(4) if spec['parent_frame'] == 'world' else flange
        if spec['parent_frame'] not in ['world', 'piper/link6']:
            raise ValueError('Unsupported camera parent: ' + spec['parent_frame'])
        poses[key] = parent @ transform(spec['xyz_m'], spec['rpy_rad'])
    return poses


def intrinsics(spec: dict) -> np.ndarray:
    width, height = spec['resolution_px']
    focal = width / (2 * np.tan(np.deg2rad(spec['horizontal_fov_deg']) / 2))
    return np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1.]])


def rod(a: np.ndarray, b: np.ndarray, radius: float) -> trimesh.Trimesh:
    mesh = trimesh.creation.cylinder(radius=radius, height=np.linalg.norm(b-a), sections=10)
    mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], b-a))
    mesh.apply_translation((a+b)/2)
    return mesh


def camera_geometry(cfg: dict, poses: dict, flange: np.ndarray, frusta: bool) -> list:
    result = []
    for key in CAMERA_KEYS:
        spec = cfg['observation_cameras'][key]
        pose = poses[key]; color = spec['color_rgb']
        body = trimesh.creation.box(extents=spec['housing_size_m'])
        body.apply_translation([0, 0, -.023])
        body.apply_transform(pose)
        result.append(('camera/'+key+'/housing', body, color))
        lens = trimesh.creation.cylinder(radius=.012, height=.010, sections=32)
        lens.apply_translation([0, 0, -.008]); lens.apply_transform(pose)
        result.append(('camera/'+key+'/lens', lens, [32, 43, 50]))
        if 'bracket_anchor_in_parent_m' in spec:
            anchor = points(flange, np.array([spec['bracket_anchor_in_parent_m']]))[0]
            result.append(('camera/'+key+'/bracket', rod(anchor, pose[:3, 3], .006), [65, 84, 96]))
        if not frusta:
            continue
        # Frustum geometry is a visualization aid, never present in sensor views.
        w, h = spec['resolution_px']; d = spec['frustum_display_depth_m']
        half_w = d*np.tan(np.deg2rad(spec['horizontal_fov_deg'])/2)
        half_h = half_w*h/w
        corners = points(pose, np.array([[-half_w,-half_h,d], [half_w,-half_h,d],
                                         [half_w,half_h,d], [-half_w,half_h,d]]))
        for i, corner in enumerate(corners):
            result.append(('frustum/'+key, rod(pose[:3, 3], corner, .0012), color))
            result.append(('frustum/'+key, rod(corner, corners[(i+1)%4], .0012), color))
    return result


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


def overview(meshes: list, poses: dict, cfg: dict, font: Path) -> None:
    path=ROOT/'previews/camera_overview.png'
    display=cfg['display_views']['camera_overview']
    render(meshes,display,cfg,font,'双观测相机 / 安装位置与视锥',path)
    image=Image.open(path);draw=ImageDraw.Draw(image)
    draw.rectangle((0,80,image.width,135),fill='#f2f2f2')
    draw.text((55,86),'CPU 静态预览，Isaac 相机出帧尚未验证',font=ImageFont.truetype(str(font),27),fill='#9f4628')
    draw.rectangle((0,image.height-85,image.width,image.height),fill='#f2f2f2')
    draw.text((55,image.height-71),'蓝色：固定头部相机（世界系）    绿色：腕部相机（法兰系）    相机外壳 / 支架为简化几何体',font=ImageFont.truetype(str(font),23),fill='#29415a')
    draw.text((55,image.height-35),'线框表示有限长度的透视视锥；原有主图与腕部近景仍只作为展示视角。',font=ImageFont.truetype(str(font),20),fill='#526270')
    eye=np.array(display['eye_m']);target=np.array(display['target_m']);f=target-eye;f/=np.linalg.norm(f)
    right=np.cross(f,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,f)
    pixel=image.width/display['horizontal_span_m']
    for key in CAMERA_KEYS:
        delta=poses[key][:3,3]-target
        anchor=(float(delta@right*pixel+image.width/2),float(-delta@up*pixel+(image.height-230)/2+145))
        offset=(75,-65) if key=='fixed_head' else (-370,-45)
        label=(anchor[0]+offset[0],anchor[1]+offset[1])
        color=tuple(cfg['observation_cameras'][key]['color_rgb'])
        draw.line([anchor,label],fill=color,width=3);draw.ellipse((anchor[0]-5,anchor[1]-5,anchor[0]+5,anchor[1]+5),fill=color)
        text=cfg['observation_cameras'][key]['name'];label_font=ImageFont.truetype(str(font),25)
        box=draw.textbbox(label,text,font=label_font);draw.rectangle((box[0]-8,box[1]-6,box[2]+8,box[3]+6),fill='#f2f2f2')
        draw.text(label,text,font=label_font,fill=color)
    image.save(path)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,default=ROOT/'config/scene.json')
    parser.add_argument('--local',type=Path,default=ROOT/'config/local.json')
    args=parser.parse_args();cfg=json.loads(args.scene.read_text());local=json.loads(args.local.read_text())
    font=(ROOT/local['font']).resolve();meshes,_,flange=scene(cfg,local);poses=camera_poses(cfg,flange)
    physical=meshes+camera_geometry(cfg,poses,flange,False)
    overview(meshes+camera_geometry(cfg,poses,flange,True),poses,cfg,font)
    report={'status':'CPU static preview; Isaac camera frames NOT verified','optical_axes':'+X right, +Y down, +Z forward',
            'baseline':{},'alternate':{},'follow_check':{}}
    for key,filename in [('fixed_head','fixed_camera_view.png'),('wrist','wrist_camera_view.png')]:
        spec=cfg['observation_cameras'][key];rgb,actors,names=observe(physical,poses[key],spec)
        report['baseline'][key]={'T_world_optical':poses[key].tolist(),'K_px':intrinsics(spec).tolist(),
                                 **visibility(physical,poses[key],spec,actors,names)}
        save_sensor(rgb,spec,font,ROOT/'previews'/filename)
    alternate=deepcopy(cfg)
    alternate['piper']['joint_positions_rad'].update(cfg['observation_cameras']['validation_pose']['joint_overrides_rad'])
    meshes_b,_,flange_b=scene(alternate,local);poses_b=camera_poses(alternate,flange_b)
    physical_b=meshes_b+camera_geometry(alternate,poses_b,flange_b,False)
    report['alternate_joint_positions_rad']=alternate['piper']['joint_positions_rad']
    for key in CAMERA_KEYS:
        spec=cfg['observation_cameras'][key];_,actors,names=observe(physical_b,poses_b[key],spec)
        report['alternate'][key]={'T_world_optical':poses_b[key].tolist(),**visibility(physical_b,poses_b[key],spec,actors,names)}
        report['follow_check'][key]={'translation_change_m':float(np.linalg.norm(poses_b[key][:3,3]-poses[key][:3,3])),
            'rotation_change_rad':float(Rotation.from_matrix(poses[key][:3,:3].T@poses_b[key][:3,:3]).magnitude())}
    mounted=transform(cfg['observation_cameras']['wrist']['xyz_m'],cfg['observation_cameras']['wrist']['rpy_rad'])
    relative_errors=[float(np.max(np.abs(np.linalg.inv(f)@p['wrist']-mounted))) for f,p in [(flange,poses),(flange_b,poses_b)]]
    report['follow_check']['wrist_parent_transform_max_error']=max(relative_errors)
    assert np.array_equal(poses['fixed_head'],poses_b['fixed_head'])
    assert report['follow_check']['wrist']['translation_change_m']>.01
    assert report['follow_check']['wrist']['rotation_change_rad']>.1
    assert max(relative_errors)<1e-10
    for pose in ['baseline','alternate']:
        for key in CAMERA_KEYS:
            check=report[pose][key]
            assert check['carrot_entirely_in_frustum'],(pose,key,check)
            assert check['visible_fraction']>.75,(pose,key,check)
    (ROOT/'docs/CAMERA_CHECK.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
