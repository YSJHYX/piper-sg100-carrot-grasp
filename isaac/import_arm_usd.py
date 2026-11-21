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

# The 5.1 importer has another API and USD hierarchy. Author the same canonical
# layout consumed by our existing bakers from the pinned URDF, without Kit/GPU.
from importlib.metadata import version
if int(version('isaacsim').split('.')[0]) == 5:
    from import_arm_physx51 import import_arm
    import_arm(URDF, OUT_DIR)
    raise SystemExit(0)

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
from pxr import Usd

usd_path = OUT_DIR / "piper_x" / "piper_x.usda"
ic = URDFImporterConfig(
    urdf_path=str(URDF),
    usd_path=str(OUT_DIR),
    merge_fixed_joints=False,
    fix_base=True,
    joint_drive_type="POSITION",
)
print("导入中…")
importer = URDFImporter()
importer.config = ic
res = importer.import_urdf()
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
