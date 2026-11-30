"""从 URDF 重建 piperx_right.usd（isaac/assets/ 下，被 .gitignore 忽略）

容器重置/误删后重建：
    source isaac/run_env.sh
    /root/autodl-tmp/env_isaaclab/bin/python isaac/import_arm_usd.py

Isaac 6.2 API：URDFImporterConfig(urdf_path=, usd_path=, ...) 直接落盘。
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x/piper_x.urdf"
OUT_DIR = ROOT / "isaac/assets/piperx_right.usd"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

from pxr import Usd, Sdf

usd_path = OUT_DIR / "piper_x" / "piper_x.usda"
import isaacsim.asset.importer.urdf as urdf_api
if hasattr(urdf_api, 'URDFImporter'):
    ic = urdf_api.URDFImporterConfig(urdf_path=str(URDF), usd_path=str(OUT_DIR),
                                   merge_fixed_joints=False, fix_base=True, joint_drive_type='POSITION')
    importer = urdf_api.URDFImporter()
    importer.config = ic
    res = importer.import_urdf()
else:
    # 5.1 native importer uses flat link paths and a different variant/layer layout.
    # Resolve mesh filenames in a project-local URDF; preserve the pinned original.
    import xml.etree.ElementTree as ET
    import omni.kit.commands
    normalized = OUT_DIR / 'source51'
    normalized.mkdir(exist_ok=True)
    tree = ET.parse(URDF)
    for mesh in tree.getroot().iter('mesh'):
        mesh.set('filename', str(URDF.parent / 'meshes' / Path(mesh.get('filename')).name))
    resolved_urdf = normalized / 'piper_x.urdf'
    tree.write(resolved_urdf)
    ok, ic = omni.kit.commands.execute('URDFCreateImportConfig')
    if not ok:
        raise RuntimeError('Could not create Isaac 5.1 import configuration')
    ic.set_merge_fixed_joints(False)
    ic.set_fix_base(True)
    ic.set_import_inertia_tensor(True)
    ic.set_distance_scale(1.0)
    raw_usd = normalized / 'piper_x.usda'
    ok, res = omni.kit.commands.execute('URDFParseAndImportFile', urdf_path=str(resolved_urdf),
                                       import_config=ic, dest_path=str(raw_usd))
    if not ok:
        raise RuntimeError('Isaac 5.1 URDF import failed')
    imported = Usd.Stage.Open(str(raw_usd))
    flat = imported.Flatten()
    edit = Sdf.BatchNamespaceEdit()
    edit.Add('/piper_x/joints', '/piper_x/Physics')
    if not flat.Apply(edit):
        raise RuntimeError('Could not normalize imported joint scope')
    physical = usd_path.parent / 'payloads/Physics/physics.usda'
    physical.parent.mkdir(parents=True, exist_ok=True)
    flat.Export(str(physical))
    physical_stage = Usd.Stage.Open(str(physical))
    physical_stage.SetDefaultPrim(physical_stage.GetPrimAtPath('/piper_x'))
    physical_stage.Save()
    if usd_path.exists():
        wrapper_layer = Sdf.Layer.FindOrOpen(str(usd_path))
        wrapper_layer.Clear()
        wrapper = Usd.Stage.Open(wrapper_layer)
    else:
        wrapper = Usd.Stage.CreateNew(str(usd_path))
    robot = wrapper.DefinePrim('/piper_x', 'Xform')
    wrapper.SetDefaultPrim(robot)
    variant = robot.GetVariantSets().AddVariantSet('Physics')
    variant.AddVariant('physx')
    variant.SetVariantSelection('physx')
    with variant.GetVariantEditContext():
        robot.GetReferences().AddReference('payloads/Physics/physics.usda', '/piper_x')
    wrapper.Save()
print("导入返回:", res)
for _ in range(30):
    app.update()

assert usd_path.exists(), f"未生成 {usd_path}"
chk = Usd.Stage.Open(str(usd_path))
chk.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
names = {p.GetName() for p in chk.Traverse()}
need = {"joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "flange_link", "base_link", "gripper_joint1"}
missing = need - names
print("总 prim:", len(names), " 缺:", missing)
prim_paths = [str(p.GetPath()) for p in chk.Traverse() if p.GetName() in ("flange_link", "joint1", "Physics")]
print("flange prim 路径:", prim_paths)
vs_names = []
dp = chk.GetDefaultPrim()
if dp:
    vs = dp.GetVariantSets()
    vs_names = vs.GetNames()
    for n in vs_names:
        print("variant:", n, vs.GetVariantSet(n).GetVariantNames())
print("默认 prim:", dp, " variants:", vs_names)
assert not missing, f"缺 prims: {missing}"
print("REBUILD_OK", usd_path)
app.close()
