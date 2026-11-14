# 资产来源与许可核对

机器人几何来自实际模型，未用圆柱/方块替代；桌子、胡萝卜和收纳篮是图中标注的临时几何体。所有模型文件保留在本地，模型下载与配置都指向 `.gitignore` 排除的位置。

| 来源 | 固定版本 | 使用内容 | 许可检查与提交策略 |
|---|---|---|---|
| [orcabotics/piperx-mjlab-public](https://github.com/orcabotics/piperx-mjlab-public) | `e5ea1f5bda871ce23b4a12d5a1742e40988b5d02` | URDF 与 11 个 STL（base_link、link1–6、flange、gripper_base、gripper_link1/2） | MIT 许可；逐文件校验 SHA256 与 git blob SHA1，并与 GitHub 官方 tree 的 blob SHA1 逐项对照，防止镜像传输篡改。 |
| 文泉驿微米黑 | Debian/Ubuntu fonts-wqy-microhei `0.2.0-beta-3.1` | 中文图像标注 | 仅本地解包使用；字体本体不提交。 |

左臂不是厂商左臂模型：由同一右侧基座坐标系下的"镜像源姿态"经 x=0 竖直平面精确反射得到，顶点反射后翻转三角形绕向以保持法线朝外，镜面对合误差为 0。接入物理仿真前必须换成厂商左臂模型并重新核对外参。

当前提交的 PNG 是为用户授权的私有仓库生成的静态方案审阅图，不含可加载的 CAD、URDF/MJCF 或 STL，也不提供底层资产的新许可。请勿将"已在本私有仓库存放审阅图"解释成模型已获开源或再分发授权。

来源文件列表、大小、哈希见 [sources.json](../assets/sources.json)。机器人颜色为统一预览材质，不是实物纹理。
