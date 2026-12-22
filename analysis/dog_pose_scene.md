# 月面双机位采集与调参

在仓库根目录编辑 [采集配置](../collect_dog_pose_dataset.yaml)，再运行以下命令。第一条 Python 命令只检查输入和打印有效参数，不启动 Isaac Sim。

```bash
conda activate srb
python collect_dog_pose_dataset.py --check-config
python collect_dog_pose_dataset.py
```

可用 `python collect_dog_pose_dataset.py --check-config > effective.yaml` 保存核对记录。报告包含计算后的输出路径、材质可用性和样本详情，编辑采集参数时仍用原始配置。

默认采集 LYSD501 的运动学轨迹。每组 360 帧，视频帧率 12 FPS，时长 30 秒。两张卡按帧段分工，各自同时采集着陆器和机器狗视角。使用单卡时把 `parallel_gpus` 改为 `[0]`。预览使用 `python collect_dog_pose_dataset.py --preview`，只显示场景，标定成图以正式采集为准。

输出保存在 `logs/dog_pose/ce4_{timestamp}/`。着陆器的 PNG 和位姿在根目录，机器狗的在 `dog_view/`。两路动态视频是 `fixed_view.mp4` 和 `dog_view.mp4`。可从 `manifest.json` 查看每帧太阳角度、光强、标签路径和实际使用的地形参数。

## Apollo 上升级起飞

保持默认的动态采集和 `apollo_dog_view: true`，用下面的命令在第 16 秒点火。按默认 12 FPS 计算，帧号从 0 开始，第 192 帧解锁。降低 `motion_speed` 只会减慢机器狗。起飞时间始终按视频秒数计算，必须早于最后一帧。省略起飞参数并保留 `apollo_liftoff_s: null` 即可恢复双机位。

```bash
python collect_dog_pose_dataset.py --apollo-liftoff-s 16 --render-scale 1 --warmup 8
```

- 加 `--preview` 在 SRB 窗口循环跟拍。预览会按时钟跳帧，正式采集逐帧保存。
- 保留原有固定机位和狗载相机。第三台相机在月面固定位置转动跟随上升级，输出 `launch_view/` 和 `launch_view.mp4`。原固定机位朝向机器狗，观看分离时优先打开跟拍视频。
- `manifest.json` 的 `apollo_lander.liftoff` 记录模型参数，`samples[].apollo_ascent` 记录每帧的质量、推力、位置、姿态、喷口和粒子数。三路 `.pose.json` 还各有 `apollo_ascent.T_camera_ascent`。齐次矩阵按列向量计算，`T_camera_ascent = T_camera_world @ T_world_ascent`。上升级沿用整器装配原点，实际质心高度看 `com_world_m`。
- `--apollo-dust-strength` 取 0～3，默认 1，设为 0 可单独关闭月尘和隔热碎片。喷流以喷口微光和绕过下降级的估算动量通量表现，驱动月尘向外抛射。粒子按月球重力飞行，首次触地后消失。粒径、抛射量和喷流压力均为视觉近似，未做流体或土壤侵蚀标定。

采集时在 USD 会话层拆分原始模型。下降级留在原地，上升级按月面初始坡度释放。用 120 Hz 牛顿–欧拉积分计算变质量六自由度运动，1 秒后姿控力矩开始扶正，按各帧时间取样回放。起飞质量约 4,988 kg，主推力约 15.57 kN，比冲 310 秒，参考 NASA 的 [Apollo 17 任务质量表](https://www.nasa.gov/wp-content/uploads/static/history/SP-4029/Apollo_18-37_Selected_Mission_Weights.htm) 和 [推进系统资料](https://www.nasa.gov/wp-content/uploads/2023/04/sp-4545.pdf#page=174)。质心、惯量和姿控力矩为估算值。当前只模拟近月面上升段，采集时没有与机器狗的双向刚体碰撞或入轨制导。

要在独立的 PhysX 场景测试级间约束，运行 `python -m analysis.prepare_apollo_lander --output logs/dog_pose/apollo_liftoff.usdz`，请使用新文件名。包内含运动学下降级、动态上升级和简化碰撞体。启动时由宿主关闭 `/root/base/InterstageJoint`，在 `AscentStage/NozzleExit` 沿上升级局部 +Z 施力。USDZ 本身不包含控制程序。正常采集无需提前导出。

如果本机的 Newton 1.9 在加载 Isaac Lab 时报告缺少 `Clamping`，可用项目锁定的 1.6.1 单独运行采集，无需更改训练环境。以下首条命令仅在本地目录尚未准备好时执行一次。

```bash
python -m pip install --no-deps --target .cache/dogpose_newton161 newton==1.6.1
PYTHONPATH="$PWD/.cache/dogpose_newton161${PYTHONPATH:+:$PYTHONPATH}" \
  python collect_dog_pose_dataset.py --apollo-liftoff-s 16 --render-scale 1 --warmup 8
```

## 先选要改变的效果

下表的 `ground.` 表示 YAML 中的 `scene.ground.`。普通区域与碎石带的密度、颗粒强度、几何强度和大型坑开关都在文件上半部分的顶层。

| 观察目标 | 先改这一项 | 当前值和建议 |
| --- | --- | --- |
| 细土太花或太平 | `ground_grain_strength` | 默认 0.95，可先试 0.75。设为 0 仍保留原位测量区及基础材质 |
| 只调整实测区之间的合成纹理 | `ground.soil_texture_strength` | 默认 1，调成 0 可单独关闭这层。实际倍率还会乘上 `ground_grain_strength` |
| 脚边的细土或碎石纹理能看出方块边界 | `ground.patch_blend_m` | 当前 0.65 米，控制每块嫦娥四号样本的材质过渡。想保留更大面积的原始纹理可试 0.5 米，设为 0 恢复旧混合 |
| 细土颜色、颗粒阴影 | `ground.base_gray`、`ground.tint_rgb`、`ground.detail_normal_strength` | 近远景共用底灰和 RGB 倍率。先将法线强度从 0.65 调至 0.5 再看低角度照明 |
| 整片地面起伏 | `ground.layers` | 每行按水平尺度（米）、底色对比系数、高度系数（米）排列。改第二项主要影响明暗，改第三项会影响坡度，最小尺度自动用于细土调制 |
| 可投影小碎石 | `ground_chip_density`、`ground_band_chip_density` | 默认 3 和 90，单位为颗/平方米。想增加平地碎石可先试 4 和 90。两项同时设为 0 可关闭实例 |
| 较大岩石与避让 | `scene.rocks.band_count`、`plain_count`、`clearing_radius_m` | 分别请求 205 和 12 块。放置时避免相互重叠，离路线太近的会隐藏。实际数量看 `rock_scatter` |
| 碎石带位置和宽度 | `ground.gravel.offset_x_m`、`width_scale` | 纹理、碎石和大岩石使用同一条带。可先试横移 0.5 米或加宽至 1.15 倍 |
| 土坑和近处人工坡脊 | `ground.soil_hollows_per_m2`、`ground.foothills_strength`、`prominent_craters` | 当前人工坡脊和大型撞击坑均关闭。远处实测山脊由下节的 DEM 范围决定。坑中心、半径、深度和轮廓相位由 `ground.craters` 逐个指定，与样本或图集边缘冲突的坑会跳过 |
| 近景和远坡的大片明暗 | `ground.apollo17_dom_strength` | 采集配置为 0.85。可先试 0.5，两张正射图都由这一项控制。设为 0 可对照原材质 |
| 坡后突然变光滑 | `ground.mid_detail_strength` | 当前 0.8，控制中景的明暗和法线。颗粒过重可试 0.6，设为 0 单独关闭 |
| 低机位看坡面像横纹，缺少遮挡 | `ground.mid_relief_strength` | 当前 0.8，可在 0 到 1 之间调整。改变三角网和碰撞面，整体受 `ground_relief_strength` 控制 |
| 坡面碎石疏密 | `ground.mid_rock_density` | 当前 0.06 颗/平方米，可试 0.03 或 0.09。设为 0 关闭这批碎石，不改变近景密度 |
| 近景整张图集与中景间有接缝 | `ground.material_blend_m` | 当前 6 米，从图集边缘向内渐变。设为 `null` 时沿用几何收边宽度 `ground.edge_fade_m`，当前为 2 米 |
| 远景图集的合成起伏 | `ground.distant_detail_strength` | 默认 0.75，设为 0 只关闭远景图集里的合成明暗和法线。正射影像和中景强度各自独立 |

### 近景与远坡怎么衔接

机器狗视角较低，近坡可能挡住整段材质渐变区。这时先调 `mid_detail_strength`。当前近景图集宽 48 米，中心在世界坐标 (0, −8) 米，6 米渐变区以内的中央 36 × 36 米完全保留原近景材质。加宽渐变不会改变地形网格，宽度需大于 0 且小于 24 米。

中景材质复用已经加载的细土明暗和法线贴图，在地形上分别按 64、168、560 米的宽度平铺。以图集中心为原点，三层依次在 24–120、36–336、96–1200 米范围淡出。两台相机在同一位置读到同一份材质。`mid_detail_strength` 只影响 RTX 着色。

### 25～100 米的起伏和碎石

这里按到近景图集中心的水平距离计算，两台相机共享这个固定区域。近景矩形连同四角都保留。中景在半径 25～32 米以及近景边界外 6 米内渐入，在 85～100 米渐出。改用 96 米近景图集时，矩形会遮住更多内圈。

- `scene.ground.mid_relief_strength` 控制合成的浅洼与土丘。Apollo 17 原始网格间距约 2 米，中景三角形按边二分，目标网格间距 0.25 米。把合成高度减去它在原网格上的线性插值，保留中景实测采样点的高程。补出的细节不代表现场实测值。渲染和 PhysX 共用加密网格。强度为 0 时跳过中景细分。
- `scene.ground.mid_rock_density` 按水平面积设置目标密度。宽 0.10～0.62 米的 Apollo 扫描模型缩放后半埋在三角面上，分布有疏有密。边缘衰减和避让会降低实际数量。这批模型参与遮挡和投影，不增加碰撞体。关闭地形起伏时仍可单独保留它们。
- 对照上一个材质渐变版本时，只将以上两项改为 0，保留机位、灯光和种子。若还要关闭中景材质渐变，把 `mid_detail_strength` 设为 0、`material_blend_m` 设为 `null`。实际参数和统计见 `manifest.json` 的 `lunar_surface_detail` 下的 `ground_relief.synthetic_midground`、`midground_rocks` 与 `material_transition`，关闭的项目会省略。

## Apollo 17 高程与正射影像

在 `dog/stand.yaml` 的 `env.scenery` 中修改地形范围。这一项也会影响用该文件启动的场景预览。项目其他任务仍沿用 [地形清单](../srb/terrain/manifest.yaml) 中各自的范围。

```yaml
env:
  scenery:
    name: lunar_site_apollo17
    patch_size_m: 4002.0
    lod: high
```

当前中心沿用清单的投影坐标 `[-4263542, 614935]` 米。`high` 保留 DEM 的 2 米采样间距。4002 米的裁剪宽度对应每边 2001 个采样点，首尾顶点相距 4000 米。原来 1002 米范围的 501 × 501 个采样点完整落在中央。

| `patch_size_m` | 顶点间实际跨度 | 适用场景 |
| --- | --- | --- |
| `4002.0` | 4 公里 | 当前配置。机器狗看向着陆器时能看见更远的山脊，部分方向的天际线仍受裁剪边界限制 |
| `3202.0` | 3.2 公里 | 减少远场网格开销，正对着陆器时会少一部分远坡 |
| `1002.0` | 1 公里 | 恢复上一次范围，适合反复调近景材质 |

仅改这一行就能切换范围，删除它会回到清单中的 350 米默认值。当前近景加密设置下，1 公里和 4 公里分别约为 82 万和 835 万个三角面。第一次切换需要烘焙和构建碰撞网格。扩大范围后远景图集仍为 4096 像素，4 公里时约为 0.98 米/像素。正射图按整个范围重新采样和校正，近景底色也可能略有变化。

把 [LROC NAC APOLLO17_4](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_DTM_APOLLO17_4) 的这两幅单波段 GeoTIFF 放在仓库的 `dog/apollo17/` 下，保留原文件名。数据来自 NASA / GSFC / Arizona State University。换机器时需携带本地 `dog/` 配置和素材，该目录由 Git 忽略。

```text
dog/apollo17/NAC_DTM_APOLLO17_4_M150314689_60CM.TIF
dog/apollo17/NAC_DTM_APOLLO17_4_M150321473_60CM.TIF
```

标定参考月面会按 DEM 的投影、采样点位置和实际网格边界裁取正射影像。两次观测分别根据东向、南向坡度估计原有光照，降低深影与过曝像素的权重，再按有效权重合成相对灰度。影像中的光照只能部分去除，结果适合做视觉底色，无法用来反推矿物成分或绝对反射率。当地形倒置、投影不符或影像不能覆盖请求范围时，程序会提示错误。

同一个底色场覆盖远坡和近景。近景先按坐标取对应小块，再叠加嫦娥四号实测细节、碎石和 glTF 材质。正射图的实测分辨率为 0.6 米/像素，48 米近景每边约有 80 个原始像素。增加图集分辨率不会生成更多实测细节。切换正射图强度不改变碰撞面、机器人姿态、法线或太阳设置。

- 用 `--check-config` 看 `stand_scenery`、`apollo17_dom_files` 和 `scene.ground.apollo17_dom_strength`。只放一张也能使用。缺失两张时沿用原有材质，并在启动时提示。已有图像中的无效区域按像素回退。
- 采集后的 `manifest.json` 里，`lunar_surface_detail.apollo17_dom` 记录实际使用的文件、有效覆盖比例、投影范围和纹理路径。两路相机共享同一张地表。修改强度、替换图像或改变范围后，缓存会自动更新。
- 单独比较正射图效果时，保持地形范围和随机种子不变，在 [采集配置](../collect_dog_pose_dataset.yaml) 里把 `scene.ground.apollo17_dom_strength` 从 `0.85` 改成 `0` 再采集。直接改成 `1` 表示让有效的正射像素完全决定大尺度底色，局部材料和动态光照依旧生效。

## 实测月壤与材质

标定参考月面自动读取本地 `dog/ground_patches.yaml`。首次配置可参考 [七块样本示例](ce4_ground_patches.example.yaml)。路径以清单所在目录为准。每块样本支持直接写路径，或用下面的格式分别调整细土和露头的线性 RGB 倍率。

```yaml
patches:
  - path: ../logs/dog_pose/ce4_regions_extra/right_grit/patch_color.npz
    soil_rgb_gain: [0.91, 0.93, 0.96]
    exposed_rgb_gain: [1.32, 1.24, 1.14]
```

仅调色时直接修改清单里对应样本的两行即可。删除某行会沿用 NPZ 内的值，原文件保持不变。区域色差属于人工调色，无法据此判断矿物。新增样本应有独立的世界坐标范围。修改裁剪区域或放置坐标时用 [制备脚本](prepare_ce4_ground_patch.py) 重新生成相应 NPZ。

`scene.ground.patch_blend_m` 从每块实测样本的边缘向内量，最大取短边的 36%，中心保留原有细节。边角收圆，过渡形状随地面坐标变化，两台相机看同一处地面时纹理保持一致。颜色、粗糙度和法线共用过渡范围。底色平滑混合，厘米级的亮度和坡度细节用两侧权重的平方根叠加，以免中间出现一圈偏平的细土。该设置不改实测高度、碰撞或碎石位置。

用当前预设做对照时，只改 `patch_blend_m`，保留姿态、灯光和种子。先看着陆器画面左下的 `fine_soil`，再看机器狗第 60 帧的 `right_grit` 和第 236 帧的 `crater_rim`。开启后，`manifest.json` 的 `lunar_surface_detail.measured_material_blend` 会记录请求宽度和混合方式。无需重新制备 NPZ 或手动清缓存。

自带反射率估计、短边至少 1.5 米、采样间距不超过 12 毫米的样本还可以提供原位区域之间的合成纹理。图集的地面像素间距须不超过 24 毫米。只想关闭这种拼接时保留清单并将 `soil_texture_strength` 设为 0。要一起停用原位测量和测量高度，可设 `no_measured_ground: true`。

`scene.ground.materials` 每行依次是平铺宽度（米）和最大混合权重。权重为 0 时跳过该包。细土包也提供微法线和颗粒，关闭后这些通道回退到程序生成，其强度由 `detail_normal_strength` 和 `detail_grain_contrast` 控制。岩层包偏重裸露区，砂砾包偏重交界处，河石包仅提供裸露区的高频法线和粗糙度。缺包时预检会把名字列在 `missing_materials`。

## 几何、照明与重复对照

- 默认近景 48 米见方、8192 像素，约 5.86 毫米/像素。若固定相机超出覆盖范围，会切换到 96 米见方。2K 细颗粒图独立平铺在 1.5 米范围内。宽度和权重均为人工设置。
- `ground_relief_strength` 控制几何与碰撞。默认网格目标间距 0.125 米，实测区用 `patch_grid_spacing_m: 0.0625` 局部加密，设为 `null` 可关闭加密。实际三角形按原网格逐级二分。小于几何分辨率的细节由法线表现。厘米级碎石实例和单独散布的大块岩石仅参与渲染。关闭几何时也要关闭 `prominent_craters`。
- `scene.sun` 的方位角按采集秒数匀速变化，仰角和强度各自使用正弦和余弦。调 `motion_speed` 只改变步态与路径进度。对比材质时可设 `fixed: true`，同时指定 `azimuth_deg`、`elevation_deg` 和 `intensity`。静态采集用 `dynamic_frames: null`，每个姿态遍历 `sun.static`。
- 顶层 `seed` 决定运动轨迹。`scene.sun.seed` 为 `null` 时沿用组种子，固定为整数时各组共享太阳变化。月壤、碎石带、小碎石、大岩石也各有种子。只比较材质时保持这些值和机位不变。
- 预设中的路径相对预设文件。命令行同名参数优先。单独指定 `--calibration` 或 `--lunar-overview` 会沿用旧命令行模式，想同时读取本预设时显式加 `--config collect_dog_pose_dataset.yaml`。命令行的 `--scene` 会替换整个嵌套配置。
- 修改地形、有效贴图或 NPZ 后会自动匹配或重建缓存。仅修改太阳、运动速度、着陆器后移距离或大岩石数量时可复用地形。对照图请保存在不同目录。

## 查看可清理的地形缓存

在仓库根目录运行 `python analysis/audit_dog_pose_cache.py`。这条命令只读，按占用列出 `.cache/dog_pose_terrain` 下的完整目录和引用来源。默认查找 `logs/` 中的采集清单、软链接和辅助记录。另存到其他位置的采集目录可用 `--extra-logs /path/to/captures` 追加，支持多次指定。脚本无法判断外部任务是否正在使用缓存。

先退出采集和预览，再核对未查到引用的目录。每个哈希目录包含配套的索引、USD 和贴图，需要清理时以整个哈希目录为单位。删掉旧清单中的 `cached_terrain_usd` 所指的缓存，会让该路径失效，后续重建也可能得到不同的路径。保留 `.cache` 的所有权标记、离线索引、原始 DEM、正射影像和 `dog/ground_patches.yaml` 引用的 NPZ，包括保存在 `logs/dog_pose/ce4_regions*` 中的素材。
