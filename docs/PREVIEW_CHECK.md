# 静态预览检查

2026-11-12；仅 CPU；没有启动 Isaac Sim、OpenGL/Vulkan 渲染器或 GPU 工作负载。

| 检查 | 结果 |
|---|---|
| 真实模型网格 | PiPER 7 / SG100 12 |
| 胡萝卜底部与桌面间隙 | 0.000000000000 m |
| 最低手部网格距桌面 | 53.293009 mm |
| 最低手部网格高于胡萝卜最高点 | 17.293009 mm |
| 腕部变换闭合误差 | 1.570e-16 m |
| SG100 FK 独立对照，最大位置差 | 1.388e-17 m |
| SG100 FK 独立对照，旋转矩阵最大元素差 | 2.220e-16 |

SG100 独立对照：新写解析器与现有控制模型的 CPU MuJoCo `mj_forward` 比较，12 个姿态（零位及每关节分别向限位内偏转 0.12 rad），每姿态 12 个 body。没有调用 MuJoCo 动力学或渲染。该结果验证关节方向/坐标解析，不验证接触或实际安装。

已实际打开检查主视图及腕部近景。法兰、转接柱和腕部连续同轴；胡萝卜留在桌面且没有悬空或埋入；图中标注 CPU 静态预览和临时几何体。转接柱是视觉原型，尚未核验螺孔。

可重复计算当前几何检查的命令：

```bash
.venv/bin/python scripts/fetch_piper.py --offline
.venv/bin/python scripts/preview.py
```

主图 SHA256：`896bb7efc6300bedd3653d25d9f1c50cf2ace73abe37c52e055d9d27fa74f0f2`。

完整本地度量由脚本写入 `previews/geometry_check.json`（不提交）。[场景配置](../config/scene.json)保存参数，[来源清单](../assets/sources.json)保存输入哈希。

**CPU 静态预览，物理抓取尚未验证。**
