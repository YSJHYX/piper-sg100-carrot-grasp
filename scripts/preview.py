"""Render actual PiPER/SG100 triangles and FK using a CPU software z-buffer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
import trimesh

from geometry import hand_fk, piper_fk, transform

ROOT = Path(__file__).resolve().parents[1]


@njit(cache=True)
def rasterize(triangles, depths, colors, width, height):
    """Orthographic barycentric z-buffer, compiled for the CPU only."""
    rgb = np.full((height, width, 3), 242, dtype=np.uint8)
    zbuffer = np.full((height, width), np.inf)
    for k in range(len(triangles)):
        t = triangles[k]
        x0, y0 = t[0]; x1, y1 = t[1]; x2, y2 = t[2]
        determinant = (y1-y2)*(x0-x2) + (x2-x1)*(y0-y2)
        if abs(determinant) < 1e-8:
            continue
        left = max(0, int(np.floor(min(x0, x1, x2))))
        right = min(width-1, int(np.ceil(max(x0, x1, x2))))
        top = max(0, int(np.floor(min(y0, y1, y2))))
        bottom = min(height-1, int(np.ceil(max(y0, y1, y2))))
        for y in range(top, bottom+1):
            for x in range(left, right+1):
                a = ((y1-y2)*(x+.5-x2) + (x2-x1)*(y+.5-y2))/determinant
                b = ((y2-y0)*(x+.5-x2) + (x0-x2)*(y+.5-y2))/determinant
                c = 1-a-b
                if a >= -1e-7 and b >= -1e-7 and c >= -1e-7:
                    z = a*depths[k, 0]+b*depths[k, 1]+c*depths[k, 2]
                    if z < zbuffer[y, x]:
                        zbuffer[y, x] = z
                        rgb[y, x] = colors[k]
    return rgb


def make_carrot(spec: dict, table_z: float) -> trimesh.Trimesh:
    vertices, faces = [], []
    segments = 48
    # Six rings form a simple carrot-like, convex tapered solid, axis world +Y.
    for y, r in [(-.5, .80), (-.40, 1.0), (-.12, .90), (.15, .67), (.39, .38), (.5, spec["tip_radius_m"]/spec["base_radius_m"])]:
        for angle in np.arange(segments)*2*np.pi/segments:
            vertices.append([r*spec["base_radius_m"]*np.cos(angle), y*spec["length_m"], r*spec["base_radius_m"]*np.sin(angle)])
    for ring in range(5):
        for j in range(segments):
            a=ring*segments+j; b=ring*segments+(j+1)%segments
            faces.extend([[a,b,b+segments],[a,b+segments,a+segments]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).convex_hull
    mesh.apply_translation([*spec["center_xy_m"], table_z-mesh.bounds[0,2]])
    return mesh


def scene(cfg: dict, local: dict) -> tuple:
    package = (ROOT/local["piper_package"]).resolve()
    hand_source = (ROOT/local["sg100_right"]).resolve()
    base = transform(cfg["piper"]["base_xyz_m"], cfg["piper"]["base_rpy_rad"])
    arm, arm_meshes = piper_fk(package, cfg["piper"]["joint_positions_rad"], base)
    flange = arm[cfg["piper"]["flange_link"]]
    mount = transform(cfg["mount"]["xyz_m"], cfg["mount"]["rpy_rad"])
    hand, hand_meshes = hand_fk(hand_source, cfg["sg100"]["joint_positions_rad"], flange @ mount)
    meshes = []
    for i,(name,mesh) in enumerate(arm_meshes):
        meshes.append((name,mesh,[130,151,175] if i%2==0 else [182,192,204]))
    meshes.extend((name,mesh,[131,143,151]) for name,mesh in hand_meshes)
    table = trimesh.creation.box(extents=cfg["table"]["size_m"])
    table.apply_translation(cfg["table"]["center_m"])
    meshes.append(("temporary_table",table,[204,197,177]))
    for x in [-.20,.70]:
        for y in [-.32,.32]:
            leg=trimesh.creation.box(extents=[.035,.035,.67]);leg.apply_translation([x,y,.345])
            meshes.append(("temporary_table_leg",leg,[73,88,100]))
    spacer=trimesh.creation.cylinder(radius=cfg["mount"]["spacer_radius_m"],height=cfg["mount"]["xyz_m"][2],sections=64)
    spacer.apply_translation([0,0,cfg["mount"]["xyz_m"][2]/2]);spacer.apply_transform(flange)
    meshes.append(("temporary_wrist_spacer",spacer,[143,108,181]))
    carrot=make_carrot(cfg["carrot"],cfg["table"]["top_z_m"])
    meshes.append(("temporary_carrot",carrot,[237,112,38]))
    # Small procedural stem cap, also expressly a placeholder.
    cap=trimesh.creation.cylinder(radius=.005,height=.012,sections=16)
    cap.apply_transform(transform([cfg['carrot']['center_xy_m'][0],cfg['carrot']['center_xy_m'][1]-.095,carrot.center_mass[2]], [np.pi/2,0,0]))
    meshes.append(("temporary_carrot_stem",cap,[81,130,74]))
    # Directional geometric shadows on the tabletop, also entirely CPU-generated.
    light=np.array([-.3,-.4,.86]); top=cfg['table']['top_z_m']
    for name,mesh,color in list(meshes):
        if name.startswith('temporary_table'):
            continue
        shadow=mesh.copy()
        shadow.vertices=mesh.vertices-((mesh.vertices[:,2]-top)/light[2])[:,None]*light
        shadow.vertices[:,2]=top+.00005
        meshes.append(('shadow/'+name,shadow,[153,147,132]))
    minimum_hand_z=min(m.bounds[0,2] for _,m in hand_meshes)
    check={
        "status":"CPU static geometry only; physical grasp NOT verified",
        "piper_visual_mesh_count":len(arm_meshes),"sg100_visual_mesh_count":len(hand_meshes),
        "carrot_table_gap_m":float(carrot.bounds[0,2]-cfg['table']['top_z_m']),
        "hand_table_min_clearance_m":float(minimum_hand_z-cfg['table']['top_z_m']),
        "hand_above_carrot_top_m":float(minimum_hand_z-carrot.bounds[1,2]),
        "T_world_flange":flange.tolist(),"T_flange_hand":mount.tolist(),"T_world_hand":(flange@mount).tolist(),
        "mount_translation_closure_error_m":float(np.linalg.norm((np.linalg.inv(flange) @ hand['base_link'])[:3,3]-mount[:3,3])),
        "hand_finger_axis_world":(flange@mount)[:3,2].tolist(),
        "mount_bolt_pattern_validated":False,
        "mesh_bounds_m":{n:m.bounds.tolist() for n,m,_ in meshes},
        "triangles":sum(len(m.faces) for _,m,_ in meshes),
        "sources_sha256":{}
    }
    for p in [package/'urdf/piper_description.urdf',hand_source/'hand.xml',*sorted((hand_source/'meshes').glob('*.STL')),*sorted((package/'meshes').glob('*.STL'))]:
        key=('sg100/' if hand_source in p.parents else 'piper/')+p.name
        check['sources_sha256'][key]=hashlib.sha256(p.read_bytes()).hexdigest()
    if len(arm_meshes)!=7 or len(hand_meshes)!=12 or abs(check['carrot_table_gap_m'])>1e-8:
        raise ValueError('Invalid scene mesh count or carrot placement')
    if check['hand_above_carrot_top_m'] < .005:
        raise ValueError('Open pregrasp requires at least 5 mm global hand/carrot height clearance')
    return meshes,check,flange


def render(meshes: list, camera: dict, cfg: dict, font_path: Path, title: str, output: Path) -> None:
    width,height=cfg['render']['width'],cfg['render']['height']
    render_height=height-230; scale=cfg['render']['supersampling']
    w,h=int(width*scale),int(render_height*scale)
    eye=np.array(camera['eye_m']); target=np.array(camera['target_m']);forward=target-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward)
    basis=np.stack([right,up,forward],axis=1);pixel=w/camera['horizontal_span_m']
    triangles=[];depth=[];colors=[]
    light=np.array([-.3,-.4,.86]);light/=np.linalg.norm(light)
    for name,mesh,color in meshes:
        vertices=(mesh.vertices-target)@basis
        screen=np.column_stack([vertices[:,0]*pixel+w/2,-vertices[:,1]*pixel+h/2])
        tri=screen[mesh.faces]
        visible=(tri[:,:,0].max(1)>=0)&(tri[:,:,0].min(1)<w)&(tri[:,:,1].max(1)>=0)&(tri[:,:,1].min(1)<h)
        triangles.append(tri[visible]);depth.append(vertices[mesh.faces,2][visible])
        normals=mesh.face_normals[visible]
        shade=.38+.57*np.maximum(0,normals@light)+.12*np.maximum(0,-normals[:,0])
        if name.startswith('shadow/'):
            colors.append(np.tile(np.array([172,166,149],dtype=np.uint8),(len(normals),1)))
        else:
            colors.append(np.clip(np.array(color)[None,:]*shade[:,None],0,255).astype(np.uint8))
    rgb=rasterize(np.concatenate(triangles),np.concatenate(depth),np.concatenate(colors),w,h)
    image=Image.new('RGB',(width,height),'#f2f2f2')
    image.paste(Image.fromarray(rgb).resize((width,render_height),Image.Resampling.LANCZOS),(0,145))
    draw=ImageDraw.Draw(image)
    font=lambda size:ImageFont.truetype(str(font_path),size)
    draw.text((55,28),title,font=font(37),fill='#172c40')
    draw.text((55,86),'CPU 静态预览，物理抓取尚未验证',font=font(27),fill='#9f4628')
    draw.rounded_rectangle((width-480,31,width-55,115),12,fill='#e1e6eb')
    draw.text((width-460,47),'真实机器人网格 · 正运动学',font=font(24),fill='#29415a')
    draw.text((width-460,81),'CPU 软件光栅化 / 无仿真运行',font=font(20),fill='#526270')
    y=height-69
    for x,color,label in [(55,'#8d9eae','PiPER + SG100：原始 STL'),(590,'#ed7026','胡萝卜 / 桌面：临时几何体'),(1170,'#8f6cb5','紫色腕部件：临时转接柱')]:
        draw.rounded_rectangle((x,y+4,x+20,y+24),3,fill=color);draw.text((x+32,y),label,font=font(21),fill='#29415a')
    draw.text((55,height-33),'预抓取展示：胡萝卜仍在桌面。腕部转接柱未核验螺孔；不代表真实装配或接触抓取通过。',font=font(18),fill='#5f6871')
    output.parent.mkdir(exist_ok=True,parents=True);image.save(output)
    print(output)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,default=ROOT/'config/scene.json')
    parser.add_argument('--local',type=Path,default=ROOT/'config/local.json')
    parser.add_argument('--copy-to',type=Path,help='Optional user-requested second copy of the main PNG')
    args=parser.parse_args()
    cfg=json.loads(args.scene.read_text());local=json.loads(args.local.read_text())
    font=(ROOT/local['font']).resolve()
    if not font.is_file():raise FileNotFoundError('Configure a local Chinese font in config/local.json')
    meshes,check,flange=scene(cfg,local)
    for key,filename,title in [('main','scene_preview.png','PiPER + SG100  /  胡萝卜预抓取场景'),('wrist','wrist_closeup.png','腕部近景  /  SG100 与 PiPER 法兰')]:
        render(meshes,cfg['display_views'][key],cfg,font,title,ROOT/'previews'/filename)
    (ROOT/'previews/geometry_check.json').write_text(json.dumps(check,indent=2,ensure_ascii=False)+'\n')
    if args.copy_to:
        args.copy_to.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/'previews/scene_preview.png',args.copy_to)
    print(json.dumps({k:v for k,v in check.items() if k not in ['sources_sha256','mesh_bounds_m']},indent=2))


if __name__=='__main__':main()
