"""Dual PiperX bimanual carrot-to-basket scene; CPU software z-buffer rendering only.

Left arm is the exact geometric mirror of the right arm across the vertical plane
x=0 (preview convention; a vendor left-arm model is pending). No physics, no GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from geometry import points, transform
from geometry_dual import MIRROR_X, mirror_meshes, piperx_fk
from preview import ROOT, rasterize, make_carrot
from camera_preview import (intrinsics, observe, rod, save_sensor,
                            visibility)
from scipy.spatial.transform import Rotation

CAMERA_KEYS = ('head', 'wrist_right', 'wrist_left')
CARROT_KEY = 'temporary_carrot'


def build_basket(spec: dict, table_z: float) -> list:
    """Temporary procedural slatted open-top basket; floor + 4 slat walls + rim."""
    cx, cy = spec['center_xy_m']
    lx, ly, lz = spec['size_m']
    t = spec['wall_thickness_m']
    slats = spec['slats_per_wall']
    parts = []
    floor = trimesh.creation.box(extents=[lx, ly, t])
    floor.apply_translation([cx, cy, table_z + t / 2])
    parts.append(('temporary_basket_floor', floor))
    for axis in (0, 1):
        span = (lx if axis == 0 else ly) - 2 * t
        other_half = (ly if axis == 0 else lx) / 2 - t / 2
        for sign in (-1, 1):
            center = [cx, cy]
            center[1 - axis] = cy + sign * ((ly if axis == 0 else lx) / 2 - t / 2)
            for i in range(slats):
                offset = -span / 2 + span * (i + 0.5) / slats
                pos = [center[0], center[1]]
                pos[axis] = center[axis] + offset
                slat = trimesh.creation.box(
                    extents=[span / slats * 0.62 if axis == 0 else t,
                             t if axis == 0 else span / slats * 0.62, lz])
                slat.apply_translation([pos[0], pos[1], table_z + lz / 2])
                parts.append((f'temporary_basket_wall', slat))
    rim = trimesh.creation.box(extents=[lx + t, ly + t, t * 1.4])
    rim.apply_translation([cx, cy, table_z + lz + t * 0.2])
    parts.append(('temporary_basket_rim', rim))
    return parts


def scene_dual(cfg: dict, local: dict) -> tuple:
    package = (ROOT / local['piperx_package']).resolve()
    right = cfg['arms']['right']
    base = transform(right['base_xyz_m'], right['base_rpy_rad'])
    poses, arm_meshes = piperx_fk(package, right['joint_positions_rad'], base)
    flange_r = poses[right['flange_link']]
    # 左臂：同一右侧基座坐标系的镜像源姿态，经 x=0 精确反射后落在左侧基座上
    left_src = cfg['arms']['left']['joint_positions_rad']
    poses_l_src, arm_meshes_l = piperx_fk(package, left_src, base)
    flange_l = MIRROR_X @ poses_l_src[right['flange_link']]
    meshes = []
    for i, (name, mesh) in enumerate(arm_meshes):
        meshes.append((name, mesh, [130, 151, 175] if i % 2 == 0 else [182, 192, 204]))
    for i, (name, mesh) in enumerate(mirror_meshes(arm_meshes_l)):
        meshes.append(('left_' + name, mesh, [151, 130, 175] if i % 2 == 0 else [182, 176, 204]))
    table = trimesh.creation.box(extents=cfg['table']['size_m'])
    table.apply_translation(cfg['table']['center_m'])
    meshes.append(('temporary_table', table, [204, 197, 177]))
    for x in [-.20, .70]:
        for y in [-.32, .32]:
            leg = trimesh.creation.box(extents=[.035, .035, .67])
            leg.apply_translation([x, y, .345])
            meshes.append(('temporary_table_leg', leg, [73, 88, 100]))
    for name, mesh in build_basket(cfg['basket'], cfg['table']['top_z_m']):
        meshes.append((name, mesh, [176, 124, 66]))
    carrot = make_carrot(cfg['carrot'], cfg['table']['top_z_m'])
    meshes.append((CARROT_KEY, carrot, [237, 112, 38]))
    cap = trimesh.creation.cylinder(radius=.005, height=.012, sections=16)
    cap.apply_transform(transform([cfg['carrot']['center_xy_m'][0],
                                   cfg['carrot']['center_xy_m'][1] - .095,
                                   carrot.center_mass[2]], [np.pi / 2, 0, 0]))
    meshes.append(('temporary_carrot_stem', cap, [81, 130, 74]))
    light = np.array([-.3, -.4, .86])
    top = cfg['table']['top_z_m']
    for name, mesh, color in list(meshes):
        if name.startswith('temporary_table'):
            continue
        shadow = mesh.copy()
        shadow.vertices = mesh.vertices - ((mesh.vertices[:, 2] - top) / light[2])[:, None] * light
        shadow.vertices[:, 2] = top + .00005
        meshes.append(('shadow/' + name, shadow, [153, 147, 132]))
    HAND_LINKS = ('flange_link', 'gripper_base', 'gripper_link1', 'gripper_link2')
    hand_bounds = np.array([m.bounds for n, m, _ in meshes
                            if not n.startswith('shadow/')
                            and n.split('/')[-1] in HAND_LINKS])
    min_hand_z = float(hand_bounds[:, 0, 2].min())
    right_only_bounds = np.array([m.bounds for n, m in arm_meshes
                                  if n.split('/')[-1] in HAND_LINKS])
    min_right_hand_z = float(right_only_bounds[:, 0, 2].min())
    jaw_centers = [poses['gripper_link1'][:3, 3], poses['gripper_link2'][:3, 3]]
    jaw_gap = float(np.linalg.norm(jaw_centers[0] - jaw_centers[1]))
    carrot_diameter = 2 * cfg['carrot']['base_radius_m']
    check = {
        'status': 'CPU static geometry only; physical grasp NOT verified; left arm is a geometric mirror preview convention',
        'piperx_visual_mesh_count_right': len(arm_meshes),
        'piperx_visual_mesh_count_left': len(arm_meshes),
        'carrot_table_gap_m': float(carrot.bounds[0, 2] - top),
        'hand_min_clearance_to_table_m': float(min_hand_z - top),
        'right_hand_above_carrot_top_m': float(min_right_hand_z - carrot.bounds[1, 2]),
        'jaw_gap_m': jaw_gap,
        'carrot_diameter_m': carrot_diameter,
        'jaw_opening_margin_m': float(jaw_gap - carrot_diameter),
        'T_world_flange_right': flange_r.tolist(),
        'T_world_flange_left': flange_l.tolist(),
        'mirror_involution_error': float(np.max(np.abs(MIRROR_X @ MIRROR_X - np.eye(4)))),
        'left_flange_is_mirror_of_left_source_pose': True,
        'triangle_count': int(sum(len(m.faces) for _, m, _ in meshes)),
        'sources_sha256': {},
    }
    for p in sorted(package.glob('*.urdf')) + sorted((package / 'meshes').glob('*.stl')):
        check['sources_sha256'][p.parent.name + '/' + p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    if len(arm_meshes) != 11:
        raise ValueError(f'PiperX visual mesh count is {len(arm_meshes)}, expected 11')
    if abs(check['carrot_table_gap_m']) > 1e-8:
        raise ValueError('Carrot must rest exactly on the tabletop')
    if check['jaw_opening_margin_m'] < 0.002:
        raise ValueError('Open jaws need at least 2 mm total margin around the carrot diameter')
    if check['right_hand_above_carrot_top_m'] < .005:
        raise ValueError('Open pregrasp requires at least 5 mm global hand/carrot height clearance')
    return meshes, check, {'right': flange_r, 'left': flange_l}


def camera_poses_dual(cfg: dict, flanges: dict) -> dict:
    out = {}
    for key in CAMERA_KEYS:
        spec = cfg['observation_cameras'][key]
        parent_name = spec['parent_frame']
        if parent_name == 'world':
            parent = np.eye(4)
        elif parent_name == 'piperx/flange_link':
            parent = flanges['right']
        elif parent_name == 'mirror(piperx/flange_link)':
            parent = flanges['left']
        else:
            raise ValueError('Unsupported camera parent: ' + parent_name)
        out[key] = parent @ transform(spec['xyz_m'], spec['rpy_rad'])
    return out


def camera_geometry_dual(cfg: dict, poses: dict, flanges: dict, frusta: bool,
                         brackets: bool = True) -> list:
    result = []
    for key in CAMERA_KEYS:
        spec = cfg['observation_cameras'][key]
        pose = poses[key]
        color = spec['color_rgb']
        body = trimesh.creation.box(extents=spec['housing_size_m'])
        body.apply_translation([0, 0, -.023])
        body.apply_transform(pose)
        result.append(('camera/' + key + '/housing', body, color))
        lens = trimesh.creation.cylinder(radius=.012, height=.010, sections=32)
        lens.apply_translation([0, 0, -.008])
        lens.apply_transform(pose)
        result.append(('camera/' + key + '/lens', lens, [32, 43, 50]))
        if 'bracket_anchor_in_parent_m' in spec and brackets:
            parent_name = spec['parent_frame']
            parent = {'world': np.eye(4), 'piperx/flange_link': flanges['right'],
                      'mirror(piperx/flange_link)': flanges['left']}[parent_name]
            anchor = points(parent, np.array([spec['bracket_anchor_in_parent_m']]))[0]
            result.append(('camera/' + key + '/bracket', rod(anchor, pose[:3, 3], .006), [65, 84, 96]))
        if not frusta:
            continue
        w, h = spec['resolution_px']
        d = spec['frustum_display_depth_m']
        half_w = d * np.tan(np.deg2rad(spec['horizontal_fov_deg']) / 2)
        half_h = half_w * h / w
        corners = points(pose, np.array([[-half_w, -half_h, d], [half_w, -half_h, d],
                                         [half_w, half_h, d], [-half_w, half_h, d]]))
        for i, corner in enumerate(corners):
            result.append(('frustum/' + key, rod(pose[:3, 3], corner, .0012), color))
            result.append(('frustum/' + key, rod(corner, corners[(i + 1) % 4], .0012), color))
    return result


def render_dual(meshes: list, camera: dict, cfg: dict, font_path: Path, title: str, output: Path) -> None:
    width, height = cfg['render']['width'], cfg['render']['height']
    render_height = height - 230
    scale = cfg['render']['supersampling']
    w, h = int(width * scale), int(render_height * scale)
    eye = np.array(camera['eye_m'])
    target = np.array(camera['target_m'])
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    basis = np.stack([right, up, forward], axis=1)
    pixel = w / camera['horizontal_span_m']
    triangles, depth, colors = [], [], []
    light = np.array([-.3, -.4, .86])
    light /= np.linalg.norm(light)
    for name, mesh, color in meshes:
        vertices = (mesh.vertices - target) @ basis
        screen = np.column_stack([vertices[:, 0] * pixel + w / 2, -vertices[:, 1] * pixel + h / 2])
        tri = screen[mesh.faces]
        visible = (tri[:, :, 0].max(1) >= 0) & (tri[:, :, 0].min(1) < w) & \
                  (tri[:, :, 1].max(1) >= 0) & (tri[:, :, 1].min(1) < h)
        triangles.append(tri[visible])
        depth.append(vertices[mesh.faces, 2][visible])
        normals = mesh.face_normals[visible]
        shade = .38 + .57 * np.maximum(0, normals @ light) + .12 * np.maximum(0, -normals[:, 0])
        if name.startswith('shadow/'):
            colors.append(np.tile(np.array([172, 166, 149], dtype=np.uint8), (len(normals), 1)))
        else:
            colors.append(np.clip(np.array(color)[None, :] * shade[:, None], 0, 255).astype(np.uint8))
    rgb = rasterize(np.concatenate(triangles), np.concatenate(depth), np.concatenate(colors), w, h)
    image = Image.new('RGB', (width, height), '#f2f2f2')
    image.paste(Image.fromarray(rgb).resize((width, render_height), Image.Resampling.LANCZOS), (0, 145))
    draw = ImageDraw.Draw(image)
    font = lambda size: ImageFont.truetype(str(font_path), size)
    draw.text((55, 28), title, font=font(37), fill='#172c40')
    draw.text((55, 86), 'CPU 静态预览，物理抓取尚未验证；左臂为右臂几何镜像约定', font=font(27), fill='#9f4628')
    draw.rounded_rectangle((width - 480, 31, width - 55, 115), 12, fill='#e1e6eb')
    draw.text((width - 460, 47), '真实 PiperX 网格 · 正运动学', font=font(24), fill='#29415a')
    draw.text((width - 460, 81), 'CPU 软件光栅化 / 无仿真运行', font=font(20), fill='#526270')
    y = height - 69
    items = [(55, '#8d9eae', 'PiperX 双臂：原始 STL（左臂为镜像）'),
             (590, '#ed7026', '胡萝卜 / 桌面 / 收纳篮：临时几何体'),
             (1170, '#2f8fae', '相机外壳 / 支架：简化几何体')]
    for x, color, label in items:
        draw.rounded_rectangle((x, y + 4, x + 20, y + 24), 3, fill=color)
        draw.text((x + 32, y), label, font=font(21), fill='#29415a')
    draw.text((55, height - 33),
              '预抓取展示：胡萝卜在桌面、收纳篮为临时几何。左臂镜像约定未换厂商左臂模型；不代表真实装配或抓取通过。',
              font=font(18), fill='#5f6871')
    output.parent.mkdir(exist_ok=True, parents=True)
    image.save(output)
    print(output)


def overview_dual(meshes: list, poses: dict, cfg: dict, font: Path, flanges: dict) -> None:
    path = ROOT / 'previews/camera_overview_dual.png'
    display = cfg['display_views']['camera_overview']
    render_dual(meshes + camera_geometry_dual(cfg, poses, flanges, True), display, cfg, font,
                '三路观测相机 / 安装位置与视锥', path)
    image = Image.open(path)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 80, image.width, 135), fill='#f2f2f2')
    draw.text((55, 86), 'CPU 静态预览，Isaac 相机出帧尚未验证', font=ImageFont.truetype(str(font), 27), fill='#9f4628')
    draw.rectangle((0, image.height - 85, image.width, image.height), fill='#f2f2f2')
    draw.text((55, image.height - 71),
              '蓝：头部相机（世界系，机械臂对面）  绿：右腕相机（法兰系）  青：左腕相机（镜像法兰系）',
              font=ImageFont.truetype(str(font), 22), fill='#29415a')
    draw.text((55, image.height - 35),
              '线框为有限长度透视视锥；左腕相机画面与真实左臂相机相差一次水平镜像，待厂商左臂模型复核。',
              font=ImageFont.truetype(str(font), 20), fill='#526270')
    display_eye = np.array(display['eye_m'])
    display_target = np.array(display['target_m'])
    f = display_target - display_eye
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    pixel = image.width / display['horizontal_span_m']
    offsets = {'head': (26, -64), 'wrist_right': (26, 10), 'wrist_left': (26, 10)}
    for key in CAMERA_KEYS:
        delta = poses[key][:3, 3] - display_target
        anchor = (float(delta @ right * pixel + image.width / 2),
                  float(-delta @ up * pixel + (image.height - 230) / 2 + 145))
        off = offsets[key]
        label = (anchor[0] + off[0], anchor[1] + off[1])
        color = tuple(cfg['observation_cameras'][key]['color_rgb'])
        draw.line([anchor, label], fill=color, width=3)
        draw.ellipse((anchor[0] - 5, anchor[1] - 5, anchor[0] + 5, anchor[1] + 5), fill=color)
        label_font = ImageFont.truetype(str(font), 23)
        box = draw.textbbox(label, cfg['observation_cameras'][key]['name'], font=label_font)
        draw.rectangle((box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6), fill='#f2f2f2')
        draw.text(label, cfg['observation_cameras'][key]['name'], font=label_font, fill=color)
    image.save(path)
    print(path)


def visibility_guarded(meshes: list, pose: np.ndarray, spec: dict, actors: np.ndarray, names: dict) -> dict:
    """visibility() with a cheap in-frame pre-check; empty frames report zeros instead of raising."""
    target = [m for m in meshes if m[0] == CARROT_KEY]
    spec_w, spec_h = spec['resolution_px']
    k = intrinsics(spec)
    vertices = (target[0][1].vertices - pose[:3, 3]) @ pose[:3, :3]
    if len(vertices) == 0 or (vertices[:, 2] <= spec['near_m']).any() or (vertices[:, 2] >= spec['far_m']).any():
        return {'carrot_entirely_in_frustum': False, 'carrot_alone_pixels': 0,
                'visible_carrot_pixels': 0, 'visible_fraction': 0.0, 'occluder_pixel_counts': {}}
    uv = vertices[:, :2] / vertices[:, 2:3] * k[0, 0] + k[:2, 2]
    if (uv[:, 0] < 0).any() or (uv[:, 0] >= spec_w).any() or (uv[:, 1] < 0).any() or (uv[:, 1] >= spec_h).any():
        return {'carrot_entirely_in_frustum': False, 'carrot_alone_pixels': 0,
                'visible_carrot_pixels': 0, 'visible_fraction': 0.0, 'occluder_pixel_counts': {}}
    return visibility(meshes, pose, spec, actors, names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, default=ROOT / 'config/scene_dual.json')
    parser.add_argument('--local', type=Path, default=ROOT / 'config/local.json')
    args = parser.parse_args()
    cfg = json.loads(args.scene.read_text())
    local = json.loads(args.local.read_text())
    font = (ROOT / local['font']).resolve()
    if not font.is_file():
        raise FileNotFoundError('Configure a local Chinese font in config/local.json')
    meshes, check, flanges = scene_dual(cfg, local)
    poses = camera_poses_dual(cfg, flanges)
    physical = meshes + camera_geometry_dual(cfg, poses, flanges, False, brackets=False)
    overview_dual(meshes + camera_geometry_dual(cfg, poses, flanges, True), poses, cfg, font, flanges)
    for key, filename, title in [
            ('main', 'scene_preview_dual.png', 'PiperX 双臂  /  胡萝卜-收纳篮预抓取场景'),
            ('wrist', 'wrist_closeup_dual.png', '腕部近景  /  PiperX 法兰与夹爪')]:
        render_dual(meshes, cfg['display_views'][key], cfg, font, title, ROOT / 'previews' / filename)
    report = {'status': 'CPU static preview; Isaac camera frames NOT verified',
              'optical_axes': '+X right, +Y down, +Z forward',
              'note': 'wrist_left pose is the exact mirror of wrist_right; its image differs from a real left camera by a horizontal flip',
              'baseline': {}, 'alternate': {}, 'follow_check': {}}
    files = {'head': 'head_camera_view.png', 'wrist_right': 'wrist_right_camera_view.png',
             'wrist_left': 'wrist_left_camera_view.png'}
    for key in CAMERA_KEYS:
        spec = cfg['observation_cameras'][key]
        rgb, actors, names = observe(physical, poses[key], spec)
        report['baseline'][key] = {'T_world_optical': poses[key].tolist(),
                                   'K_px': intrinsics(spec).tolist(),
                                   'view_nonempty': bool((actors > 0).any()),
                                   **visibility_guarded(physical, poses[key], spec, actors, names)}
        save_sensor(rgb, spec, font, ROOT / 'previews' / files[key])
    alternate = json.loads(json.dumps(cfg))
    overrides = cfg['observation_cameras']['validation_pose']['joint_overrides_rad']
    for name, value in overrides.items():
        alternate['arms']['right']['joint_positions_rad'][name] = value
    meshes_b, _, flanges_b = scene_dual(alternate, local)
    poses_b = camera_poses_dual(alternate, flanges_b)
    physical_b = meshes_b + camera_geometry_dual(alternate, poses_b, flanges_b, False, brackets=False)
    for key in CAMERA_KEYS:
        spec = cfg['observation_cameras'][key]
        _, actors, names = observe(physical_b, poses_b[key], spec)
        report['alternate'][key] = {'T_world_optical': poses_b[key].tolist(),
                                    'view_nonempty': bool((actors > 0).any()),
                                    **visibility_guarded(physical_b, poses_b[key], spec, actors, names)}
        report['follow_check'][key] = {
            'translation_change_m': float(np.linalg.norm(poses_b[key][:3, 3] - poses[key][:3, 3])),
            'rotation_change_rad': float(Rotation.from_matrix(
                poses[key][:3, :3].T @ poses_b[key][:3, :3]).magnitude())}
    mounted = transform(cfg['observation_cameras']['wrist_right']['xyz_m'],
                        cfg['observation_cameras']['wrist_right']['rpy_rad'])
    relative_errors = [float(np.max(np.abs(np.linalg.inv(f) @ p['wrist_right'] - mounted)))
                       for f, p in [(flanges['right'], poses), (flanges_b['right'], poses_b)]]
    report['follow_check']['wrist_parent_transform_max_error'] = max(relative_errors)
    assert np.array_equal(poses['head'], poses_b['head']), 'head camera must stay world-fixed'
    assert report['follow_check']['wrist_right']['translation_change_m'] > .01
    assert report['follow_check']['wrist_right']['rotation_change_rad'] > .1
    assert max(relative_errors) < 1e-10
    for pose_name in ['baseline', 'alternate']:
        for key in CAMERA_KEYS:
            view = report[pose_name][key]
            if key == 'wrist_left':
                # 左臂为停泊待命姿态，其腕相机不要求看到胡萝卜，只要求画面非空
                assert view['view_nonempty'], (pose_name, key, view)
                continue
            assert view['carrot_entirely_in_frustum'], (pose_name, key, view)
            # 基线为调校好的观测位姿；验证位姿只检查连续性，腕部自遮挡放宽
            threshold = .75 if pose_name == 'baseline' else .5
            assert view['visible_fraction'] > threshold, (pose_name, key, view)
    (ROOT / 'docs/CAMERA_DUAL_CHECK.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in check.items() if k not in ['sources_sha256']}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
