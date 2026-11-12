# 资产来源与许可核对

机器人的几何均来自实际模型，未用圆柱/方块替代；仅桌子、胡萝卜和紫色转接柱是图中标注的临时几何体。所有模型文件保留在本地，模型下载与配置都指向 `.gitignore` 排除的位置。

| 来源 | 固定版本 | 使用内容 | 许可检查与提交策略 |
|---|---|---|---|
| [松灵官方 piper_ros](https://github.com/agilexrobotics/piper_ros/tree/ac41fcbcdda598f01b51cf6175ed9a24d0dacadc) | noetic，`ac41fcbcdda598f01b51cf6175ed9a24d0dacadc` | `src/piper_description/urdf/piper_description.urdf` 和 base_link/link1…6 的 7 个 STL | 根 LICENSE 为 MIT，copyright 2024 RosenYin；package.xml 却写 BSD 且未指明变体，因此不将模型文件随本项目再分发。保留 [上游 LICENSE 文本](third_party/piper_ros.LICENSE)及此差异记录。 |
| [SG100 本地快照的上游](https://github.com/ZhuWeiwen315/manus-sg100-teleop/tree/4873f8d9206bced855563f659873883cab8a5fa0/wsl/sg100_mujoco/sg100_hands/right) | `4873f8d9206bced855563f659873883cab8a5fa0`；SG100V3.0 右手 | `hand.xml` 中修正后的 body/geom 坐标与 12 个原始 STL | 固定提交根目录没有 LICENSE，未确认网格再分发许可。只记录来源、版本和哈希；读取已有授权本地副本，不复制到提交。 |
| 文泉驿微米黑 | Debian/Ubuntu fonts-wqy-microhei `0.2.0-beta-3.1` | 中文图像标注 | 仅本地解包使用；字体本体不提交。上游字体许可可查本地包的 copyright。 |

PiPER 官方说明区分 S-V1.6-3 前后的 URDF；本项目固定使用现行 `piper_description.urdf`（非 `_old`），不与旧 DH 参数混用。`link6` 与原 `gripper_base` 的官方固定变换为恒等，因而用 `link6` 作为法兰参考；原夹爪整体省略。

SG100 右手模型的拇指根关节轴心包含已有试验性修正：从原 URDF 的 `(0.031141,-0.028614,0.037426)` 改为 `(0.0315,-0.031853,0.037426)`，并补偿直接子几何/关节位置，使零位外观不变；这不是厂家确认的装配修正。`thumb_j2` 的原始轴 `(0,0,11)` 取单位方向。原手模型只有四条手指链，保留原模型结构。

当前提交的 PNG 是为用户授权的私有仓库生成的静态方案审阅图，不含可加载的 CAD、URDF/MJCF 或 STL，也不提供底层资产的新许可。请勿将“已在本私有仓库存放审阅图”解释成模型已获开源或再分发授权。

来源文件列表、大小、哈希见 [sources.json](../assets/sources.json)。现场直接连接 GitHub 大文件下载不稳定，PiPER STL 本次通过镜像传输后逐一验证了官方 GitHub API 返回的 Git blob SHA1，字节身份一致；镜像不是模型来源。

机器人颜色为统一预览材质，不是实物纹理。可选银黑分件 OBJ 没有使用；所需 19 个机器人 STL 均存在且已加载，不存在用临时几何体替代的机器人链节。
