"""Rebuild hands and visuals in one repeatable operation; arm import is separate."""
from pathlib import Path
import shutil
from bake_hand_usd import ASSETS, bake as bake_hand
from bake_arm_visuals import bake as bake_arm_visuals
from bake_hand_visuals import bake as bake_hand_visuals

if __name__=='__main__':
    right=ASSETS/'piperx_right.usd'
    if not (right/'piper_x/piper_x.usda').exists():
        raise SystemExit('Import arm first: $ENV_PYTHON isaac/import_arm_usd.py')
    left=ASSETS/'piperx_left.usd'
    if not left.exists(): shutil.copytree(right,left)
    for side in ('right','left'):
        bake_hand(side,ASSETS/f'piperx_{side}.usd')
        bake_arm_visuals(side)
        bake_hand_visuals(side)
    print('ASSETS_REBUILT')
