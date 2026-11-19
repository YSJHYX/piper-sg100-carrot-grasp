# 资产来源

| 资产 | 来源 | 边界 |
|---|---|---|
| PiperX URDF/STL | orcabotics/piperx-mjlab-public @ e5ea1f5 | MIT，原始哈希见 assets/sources.json |
| SG100 MJCF/STL/OBJ | ZhuWeiwen315/manus-sg100-teleop 本地授权副本 | 私有模型不公开再分发 |
| 胡萝卜 | Sketchfab Realistic Carrot，Ati/azripxd，344568d6719242b9ad90030cbf58ace4 | CC-BY 4.0，缩放总长0.22m |
| 托盘 | Sketchfab Storage Tray，Saandy，7e4d5f924ebb48658380fddf47758809 | CC-BY 4.0，碰撞为底板＋四壁 |
| 木纹 | ambientCG | CC0 |

SG100网格位于assets/local/，生成USD位于isaac/assets/，均不进Git。
40mm转接件为临时仿真几何，未经厂家校核。
旧CPU图中的左臂采用镜像；当前动力学环境使用两个PiperX实例与分别烘焙的左右手。
历史PNG不是当前手爪形态或抓取成功的证据。

参考：AVP-SG100关节语义、manus-sg100-teleop的MJCF与视觉挂载、本机SG100_SDK_Publish
和sg100control的v3.0角度映射。SDK用户角/电机角有转换，不能叠加到MJCF模型角。
pdf-workspace是PDF工具，本次未从中引入机器人控制逻辑。
