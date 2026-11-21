"""Prepare exact PiperX assets and reuse the user's local SG100 mesh sources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def copy_checked(source, destination, base):
    source, destination = source.resolve(), destination.resolve()
    if not destination.is_relative_to(base.resolve()):
        raise ValueError('Asset path leaves the SG100 destination: ' + str(destination))
    data = source.read_bytes()
    if destination.exists() and destination.read_bytes() != data:
        raise RuntimeError('Existing different asset; inspect before replacing: ' + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(data)
    return dict(source=str(source), path=str(destination.relative_to(ROOT)),
                sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def copy_sg100(manus_root):
    shared = Path(manus_root).expanduser() / 'simulation/shared/sg100'
    if not shared.is_dir():
        raise FileNotFoundError('Expected local MANUS project: ' + str(shared))
    destination = ROOT / 'assets/local/sg100'
    manifest = []
    for side in ('left', 'right'):
        source = shared / 'sg100_left_contact.xml' if side == 'left' else shared / 'sg100_hands/right/hand.xml'
        tree = ET.parse(source).getroot()
        meshdir = tree.find('compiler').get('meshdir', '.')
        target = destination / side
        manifest.append(copy_checked(source, target / 'hand.xml', destination))
        for mesh in tree.findall('asset/mesh'):
            if mesh.get('file'):
                manifest.append(copy_checked(source.parent / meshdir / mesh.get('file'),
                                             target / meshdir / mesh.get('file'), destination))
    out = ROOT / 'outputs/local_setup'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'sg100_source_manifest.json').write_text(json.dumps(dict(
        source_project=str(Path(manus_root).expanduser().resolve()),
        note='Exact local source bytes; no hardware, calibration or motor-angle conversion.',
        files=manifest), indent=2))
    print(f'SG100_ASSETS_VERIFIED {len(manifest)} files; source={shared}')


def check_objects():
    import trimesh
    for name in ('carrot_ati', 'tray_saandy'):
        source = ROOT / 'assets/objects' / name / 'scene.gltf'
        scene = trimesh.load(source, force='scene')
        if not scene.geometry:
            raise RuntimeError('Empty scene: ' + str(source))
        print('OBJECT_VERIFIED', name, len(scene.geometry), 'meshes')
    from PIL import Image
    with Image.open(ROOT / 'assets/objects/carrot_ati/textures/Material.001_baseColor.png') as image:
        image.verify()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manus-root', type=Path, default=Path.home() / 'manus-sg100-teleop')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--direct-downloads', action='store_true')
    a = p.parse_args()
    # These are private user-provided model files, copied locally, never uploaded.
    copy_sg100(a.manus_root)
    check_objects()
    args = [sys.executable, '-B', str(ROOT / 'scripts/fetch_piperx.py')]
    if a.offline:
        args.append('--offline')
    if a.direct_downloads:
        args.append('--direct')
    subprocess.run(args, check=True)


if __name__ == '__main__':
    main()
