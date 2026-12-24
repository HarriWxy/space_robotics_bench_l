# 采集狗姿态数据集说明

已经改成了**一份 YAML 配置文件管理全部常用采集参数**。以后直接运行：

```bash
python collect_dog_pose_dataset.py
```

### 1. 修改采集参数

直接编辑 [collect_dog_pose_dataset.yaml](collect_dog_pose_dataset.yaml)，里面已经写好了中文注释。

```yaml
# 设备与输出
output: logs/dog_pose/ce4_{timestamp}
parallel_gpus: [0, 1]

# 机器人与运动
robot: lysd501
dynamic_frames: 360
fps: 12
groups: 1
seed: 49
start_xy: [0, -7.5]
motion_speed: 0.5

# 相机
station_panorama: false
apollo_dog_view: false
dog_camera_pitch: 12
dog_camera_hfov: 105
render_scale: 2
no_skeleton: true

# 地面
reference_surface: true
no_measured_ground: false
ground_grain_strength: 0.95
ground_relief_strength: 1.0
ground_chip_density: 1
ground_band_chip_density: 90
prominent_craters: false
```

每次采集自动创建带时间戳的新目录，避免覆盖之前的数据。

### 2. 常用命令

**正常采集**

```bash
python collect_dog_pose_dataset.py
```

**打开仿真窗口预览**

```bash
python collect_dog_pose_dataset.py --preview
```

**临时只采集一帧**

```bash
python collect_dog_pose_dataset.py --dynamic-frames 1
```

**临时改变运动速度**

```bash
python collect_dog_pose_dataset.py --motion-speed 0.3
```

命令行参数优先于 YAML 设置，临时修改不会影响配置文件。

### 着陆器三相机全景与俯视图

先试拍一帧，确认构图后可按 YAML 里的帧数采集整段。

```bash
conda activate srb
python collect_dog_pose_dataset.py --station-panorama --dynamic-frames 1
python collect_dog_pose_dataset.py --station-panorama
```

三台虚拟相机共用着陆器固定机位的光心，水平间隔 120°，同步拍摄。单台视场角为水平 120°、垂直 70°。统一下俯 55°，能看见机位正下方，画面里没有地平线。可以在 YAML 原有的 `scene` 下修改这几项。

```yaml
scene:
  station:
    height_m: 5.0
  panorama:
    horizontal_fov_deg: 120
    vertical_fov_deg: 70
    pitch_up_deg: -55
    bev_size_m: 20
    bev_resolution_px: 1024
```

| 输出 | 默认尺寸 | 单帧文件 | 动态视频 |
|---|---|---|---|
| 原标定视角 | 1920×1080 | `frame.png` | `fixed_view.mp4` |
| 360° 全景 | 3840×746 | `panorama/frame.png` | `panorama.mp4` |
| 俯视图 | 1024×1024 | `bev/frame.png` | `bev.mp4` |

多帧文件名从 `frame_000000.png` 开始，每张图片旁边有同名 `.pose.json`。俯视图由三路原图投影到机位下方的水平面，默认覆盖 20×20 米，图像上方为机位前方。起伏地形、机身和机器狗可能出现偏移或拉伸。调参后检查 `panorama/valid.png` 和 `bev/valid.png`，黑色表示镜头视场覆盖不到的区域。

常用时可把 YAML 的 `station_panorama` 改成 `true`，单次关闭用 `--no-station-panorama`。需要同时加载 Apollo 模型和拍摄狗载视角时加 `--apollo-dog-view`。仿真窗口 `--preview` 仍显示单个相机，检查拼接请用上面的单帧命令。详见[投影和标签说明](analysis/dog_pose_scene.md#着陆器三相机全景)。

### 3. 以后主要维护这几个文件

| 文件 | 用途 |
|---|---|
| [collect_dog_pose_dataset.yaml](collect_dog_pose_dataset.yaml) | 采集、相机、运动、地面强度、GPU |
| [ground_patches.yaml](dog/ground_patches.yaml) | 实测月壤 NPZ 的选择 |
| [ce4_ground_regions_extra.json](analysis/ce4_ground_regions_extra.json) | 实测月壤裁剪、放置、调色 |
| [agent_snapshot_surface.py](srb/cli/commands/agent_snapshot_surface.py) | 底层地形生成、纹理分辨率、噪声层 |

已经通过双 GPU、8192 地面贴图、七块实测月壤的双视角两帧采集验证，17 项相关测试全部通过。

[查看采集结果](logs/dog_pose/ce4_20261212_120434_594159/manifest.json) · [机器狗视角](logs/dog_pose/ce4_20261212_120434_594159/dog_view/frame_000000.png) · [固定视角](logs/dog_pose/ce4_20261212_120434_594159/frame_000000.png)

原来的长命令也保留兼容。显式指定 `--calibration` 或 `--lunar-overview` 时会沿用原有参数模式。

### 手动合成视频

可以使用 `ffmpeg` 将采集的图像序列合成为视频。例如，将机器狗视角的图像序列合成为 30 秒的视频：

```bash
ffmpeg -framerate 12 -i logs/dog_pose/ce4_{timestamp}/dog_view/frame_%06d.png -c:v libx264 -pix_fmt yuv420p logs/dog_pose/ce4_{timestamp}/dog_view.mp4
```

将固定视角的图像序列合成为视频：

```bash
ffmpeg -framerate 12 -i logs/dog_pose/ce4_{timestamp}/frame_%06d.png -c:v libx264 -pix_fmt yuv420p logs/dog_pose/ce4_{timestamp}/fixed_view.mp4
```

```bash
ffmpeg -n -framerate 12 \
    -i logs/dog_pose/fixed_2min/frame_%06d.png \
    -c:v libx264 -crf 18 -pix_fmt yuv420p \
    logs/dog_pose/fixed_2min/fixed_view.mp4
```



## 清理cache

[查看完整缓存清理清单](logs/dog_pose/apollo17_midground_1l2sjO/cache_report.md)


```bash
conda activate srb
python analysis/audit_dog_pose_cache.py
```

