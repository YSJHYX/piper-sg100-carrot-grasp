"""手爪关节 maxForce -> 1.0 N·m（抓取力限：位置目标+力限=接触施压策略，SG100 执行器量级）"""
from pathlib import Path
from pxr import Usd

ROOT = Path('/root/autodl-tmp/piper-sg100-carrot-grasp')
FL = '/piper_x/Geometry/world/base_link/link1/link2/link3/link4/link5/link6/flange_link'
for side in ('right', 'left'):
    phys = ROOT / f'isaac/assets/piperx_{side}.usd/piper_x/payloads/Physics/physics.usda'
    st = Usd.Stage.Open(str(phys))
    joints = st.GetPrimAtPath('/piper_x/Physics')
    n = 0
    for p in Usd.PrimRange(joints):
        if p.GetTypeName() != 'PhysicsRevoluteJoint':
            continue
        a = p.GetAttribute('drive:angular:physics:maxForce')
        if a.IsValid() and a.Get() is not None and a.Get() > 1.5 or a.Get() < 1.0:
            a.Set(1.0)
            n += 1
    st.Save()
    print(f'{side}: maxForce 提升 {n} 个关节')
print('MAXFORCE_OK')
