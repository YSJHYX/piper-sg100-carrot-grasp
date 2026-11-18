"""关闭 SG100 手爪内部自碰撞（掌基/指节粗碰撞壳互相顶死，屈指 7° 即卡）。
仅关 collisionEnabled，保留 CollisionAPI；将来抓取需 finger<->object 接触，
到时按 PhysX filtering 精细化（palm/spacer 对指关、指对物保留）。"""
from pathlib import Path
from pxr import Usd, Sdf

ROOT = Path('/root/autodl-tmp/piper-sg100-carrot-grasp')
FL = '/piper_x/Geometry/world/base_link/link1/link2/link3/link4/link5/link6/flange_link'

for side in ('right', 'left'):
    phys = ROOT / f'isaac/assets/piperx_{side}.usd/piper_x/payloads/Physics/physics.usda'
    st = Usd.Stage.Open(str(phys))
    palm = st.GetPrimAtPath(FL + '/SG100')
    assert palm.IsValid()
    n_on = 0
    for p in Usd.PrimRange(palm):
        if p.GetName().startswith('geom_'):
            a = p.GetAttribute('physics:collisionEnabled')
            if a.IsValid() and a.Get():
                a.Set(False)
                n_on += 1
    st.Save()
    print(f'{side}: 关闭 {n_on} 个碰撞 mesh -> {phys}')
print('SELFCOLL_OFF_OK')
