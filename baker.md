# 怎么实现细致纹理 

这张图的月面质感做得比较好。从画面来看，它应该不只是给地面贴了一张月球纹理图，而是结合了**多尺度地形建模、PBR 材质、微表面法线扰动以及高对比度光照渲染**。

尤其值得注意的是，图中同时存在四个尺度的地表细节：

- **米级**：大范围地形起伏、凹坑、坡面。
- **分米级**：小型撞击坑、沟壑、不规则隆起。
- **厘米级**：碎石、土壤结块、细小凹陷。
- **毫米级**：月壤颗粒带来的粗糙表面质感。

这几个尺度的细节叠加起来，才是这种真实感的主要来源。

如果你打算在 Isaac Sim 中复现这种月球机器人仿真环境，我建议将地形的物理建模和视觉材质建模分开处理。

## **一、这种地表纹理的组成**

[Lunar crater Moon landscape 3D model 3D printable | CGTrader](https://images.openai.com/static-rsc-4/huRfolP6Rz1ffyKW2Wrpvt99FWu4nfQFG5Fq6-CCnVSyV__41dTkxWYrNOE_NjEFGwF4YlrvBSuf394jUlD2rxvXsgpvMnMQZtpjPLdwmrwY5PvFarf8SmnoQIjUHlxoYRSzkGMVxCRoSB-RIsGKA--VyXXDUE0y7MDGLzwTNgs?purpose=inline)

**1. Terrain Mesh（地形网格）**

决定地面的真实几何形状，包括坡度、撞击坑、沟壑和大型碎石，同时参与机器人的物理碰撞计算。

[Moon Dusted 05 Texture • Poly Haven](https://images.openai.com/static-rsc-4/4DtMaztd9LBdbfUb4JIeX0M7rParvXxZXr8TMbQQ3XxZd8gm6ig_cDT2vmeNYKmkGJIx5y5MfOYEWP4nzl-c_4jMDnw03RUQYemF8rmEWgPT6cQJepgE9mIk1icWh5AlxZ0E1DABBLzyV5sgr0wOVPOaOA1hy54a8bc_RalKqUY?purpose=inline)

**2. Albedo Map（基础颜色贴图）**

决定地表的颜色和明暗分布，例如灰色月壤、深色斑点和浅色尘土。

[Grey Gravel PBR Texture](https://images.openai.com/static-rsc-4/cZZ67hG9yjYCS5_vFfhHkSG7EzjUbv70OWUwljvTDvv10-Vl3sjN9rsTRDAGVdTG242f4VGmTyyZtMplLW6eiea2tr9gvLIlKByP5HCEltnRj_KUmKmVhaCHmhzXoy-55a6UJqgx8tFMsgjOT68toGbp7uLAEUP7-dyq7lNVZeU?purpose=inline)

**3. Normal Map（法线贴图）**

模拟细小碎石、土壤颗粒、微小凹陷等细节。无需增加网格数量，就可以产生凹凸不平的光照效果。

[Small Grey Rocks PBR Texture](https://images.openai.com/static-rsc-4/BWPrO9ERpNiwF-VzIH4P1CuwciLGIdr4uRZhvXYv_7zX_DLlkaam9R2JB-dkmczI6MD_fT0rNYCBADbjxdMWlik92DbtLQiKsmboTOn7WdjOjDsyivU1KaInhiOiXRzlGoNKUS2yZIBgopVFxe4EeH6RKJqUCXCGi1lbhvZ2-lA?purpose=inline)

**4. Height / Displacement Map（高度或位移贴图）**

表示局部高度变化，可用于生成实际地形几何，或者用于渲染阶段的表面位移。

[Grey Gravel PBR Texture](https://images.openai.com/static-rsc-4/AISraUloTlM7B17oyKEimfn8YHsMV_CqhNqtyBVY8h8XwRkiZpK7o5TJ58xvk1DtMdQapCe_uU0Nhw7AI4YOlIvoSri0b9lrpWy5NQJyqeUu27aAzZsXOOVJVq0KhVp-s2Hk4_WVSgHRsJ1rl6n2BFbevDMUSN3YmxKa7HGoaL8?purpose=inline)

**5. Roughness Map（粗糙度贴图）**

控制微表面的反射特性，使月壤呈现干燥、粉尘状、非光滑的质感。

其中，我认为你这张图中**最值得关注的是 Normal Map 与真实地形几何的结合**。仅仅修改地面颜色或者增加地形网格密度，并不容易得到这种质感。

## **二、多尺度地形生成**

可以将整个月球表面看作一个高度场：

\\[ \begin{aligned} H(x,y)=\\;&H\_{\mathrm{DEM}}(x,y)\\\ &+H\_{\mathrm{crater}}(x,y)\\\ &+H\_{\mathrm{noise}}(x,y)\\\ &+H\_{\mathrm{detail}}(x,y). \end{aligned} \\]

分别表示真实月球高程、程序化撞击坑、随机地形扰动以及局部细节。

多尺度高度场叠加原理示意，实际撞击坑应使用相应的坑形函数，而非简单正弦波。

实际工程中没有必要把所有细节都转化为 Mesh。

| 地表细节   | 特征尺寸（示例）  | 实现方法                |
| ------ | --------- | ------------------- |
| 山丘、坡面  | 5–100 m   | 真实 DEM              |
| 撞击坑    | 0.2–10 m  | 程序化高度场              |
| 碎石     | 2–50 cm   | Mesh + 随机散布         |
| 土壤局部起伏 | 1–10 cm   | Mesh / Displacement |
| 月壤颗粒感  | 0.1–10 mm | Normal Map          |

NASA 的 DUST 月球仿真工具实际上也采用了类似的方案：真实月面 DEM、合成表面纹理、撞击坑与岩石分布模型相结合。

[image](https://www.google.com/s2/favicons?domain=https://software.nasa.gov\&sz=32)

NASA Software Catalog



## **三、Isaac Sim 中如何实现这种材质**

Isaac Sim 自带的 **OmniPBR** 材质实际上就支持两层法线贴图，不一定需要自己编写 Shader。

建议先使用下面这组参数进行调试：

| 参数                     | 建议初始设置    |
| ---------------------- | --------- |
| Albedo Map             | 灰色细沙、尘土纹理 |
| Albedo Desaturation    | 0.8–1.0   |
| Roughness              | 0.9       |
| Metallic               | 0.0       |
| Normal Map Strength    | 1.0       |
| Detail Normal Strength | 0.3–0.6   |
| Detail Normal Map      | 高频土壤颗粒纹理  |
| Enable Project UVW     | True      |
| Enable World Space     | True      |

OmniPBR 支持独立的 Normal Map 和 Detail Normal Map，也支持分别调整两者的纹理缩放比例。

[image](https://www.google.com/s2/favicons?domain=https://docs.omniverse.nvidia.com\&sz=32)

Omniverse Materials and Rendering+1



### **比较重要的是多尺度纹理混合**

[Grey Dirt PBR Texture by cgaxis](https://images.openai.com/static-rsc-4/ilDIEhdTaZmMk50tutJPuxEEbxKYnRFXKX7mJ8gXAgy_mszv5H8Xp96RvE2B_zYA3yhDd1tF4h2JlSGwgoIeg3fxRZg40YSDrSiRUd2jJ569eAb495ZgEyum2BS740oXUWHJ24U546ONX5wHRBF3ED1-BrVR10IJlqIt23IkEVk?purpose=inline)

**Macro Texture**

大范围颜色变化

[Gray dirty soil texture to download - ManyTextures](https://images.openai.com/static-rsc-4/JUMLr1oYP6QpT6OLhw-maxMRtypJdqUistJlid6-rtzwKcOmeT11yJ0AyU1RyZkQWT8FPERakRIZASxtDtiZrzWk7mC8xlqB_Gr5d2APhO-c-KszbUgKlv5AY9mB3dL0nIKBz1iuwW-x9MsAZSWrD1uQyrqVvud6EOg2Y2_cpas?purpose=inline)

**Base Texture**

局部土壤细节

[Micrographs of Eureka Booming Dunes in California](https://images.openai.com/static-rsc-4/2JbhpdMdlzfyotmx0IJ9zLKgpzICkN2-f8z2xblHp-W17ugwAdC1pgWTjakonQCErU01LFlI7xiN6mBNEfKin6rSg54EbDx55WXTFX435FqED9Xz88nd88JwSOI8wkTKQjlozNo_MyqWONrk-7qO39Hh5FT02Q6tdCzplbY2KYg?purpose=inline)

**Detail Texture**

微观颗粒细节

[Как астронавты «Аполлона» удаляли лунную пыль со скафандров? / Наука и космос / iXBT Live](https://images.openai.com/static-rsc-4/esL29zaqYwTsH0HvjgDpy4AIo-Ya-fFbwZeFENi1fW774uJLVqcFrc0mSHejr2fOKpM54kbBwmpi68rAoGB3sWjz_bwMHMTM5mLZIM6obEvg_NR8DU-2hMA7FhiENO1_RflvrrcT6RCOBOR18vkImm0-crDsbHXWL8mc72CvvpY?purpose=inline)

[ixbt.com](https://www.ixbt.com/live/science/kak-astronavty-apollona-udalyali-lunnuyu-pylyu-so-skafandrov.html?utm_source=chatgpt.com)

多尺度纹理混合效果示意

如果只是把一张 4K 纹理铺在一个 100 m × 100 m 的地形上，那么每个像素对应约 2.44 cm，根本无法表现细小的土壤颗粒。

所以可以让不同纹理分别对应不同的物理尺度：

- Macro Texture：10 m × 10 m。
- Base Texture：1 m × 1 m。
- Detail Texture：10 cm × 10 cm。

再使用低频随机噪声进行材质混合，避免出现明显的周期性重复纹理。

## **四、这种纹理素材从哪里获取？**

我查到了几个非常适合你研究方向的资源。

[Space Robotics & Exploration Technologies | SoftServe](https://images.openai.com/static-rsc-4/NRpJqYyF4Qk0LRO1rXCIzFk73AJGAPkmiweczCAoxX4RQiwmIpYk9LLC7wsDD43bxLVceY0v8fWZFJDaXw4dRPWlcx2cwnS76jr0zmhwpjME8To8gleiN33IHmFvpzir_W7xkD7YQEPmxM0IGoqFjsTrkUEFbbMuStXHMrLZpq8?purpose=inline)

**OmniLRS — 月球机器人仿真器**

基于 Isaac Sim 开发的开源月球仿真平台，支持真实 DEM、程序化撞击坑、碎石分布、月壤变形及真实太阳光照。

[GitHub 源码](https://github.com/OmniLRS/OmniLRS?utm_source=chatgpt.com) · [ICRA 2024 论文](https://arxiv.org/abs/2309.08997?utm_source=chatgpt.com)

[Ground Grey Texture • Poly Haven](https://images.openai.com/static-rsc-4/dpy5lhCBRLZt_ejDoxgQWRw0_fGboD8kAIiLYTNyNIB_E6EIkuVgJFq5MP49np7OR5a_KBqkCkL4ex5ALPguwmnk8Jrk4GbSr3bob1O8NEpbvh0G-vjm2vtpEHnB7BTPe4J44YQljB0EpHiEfJyu7O-z0zARtklHAjV0FpuZxNc?purpose=inline)

**Poly Haven**

可以直接下载免费的 PBR 材质，包括颜色、法线、粗糙度和位移贴图。可以先使用灰色土壤素材作为月壤的视觉近似。

[Ground Grey 材质下载](https://polyhaven.com/a/ground_grey?utm_source=chatgpt.com)

[NASA industry team advances Lidar technology for Earth and Lunar missions](https://images.openai.com/static-rsc-4/c_YbhK4SHe1cNKVoWwwmtYW8_NJXQvpYVp85yg3VkwNQ3FBE_t1JlXymYFNew52dh42WurZ6I8HVySj5xrvvE4E-hKirrp6M1mSZRgSbRp0EcdOT4XjSvyriFypH4avk9IRRXEdpQ5Z40RcUIzzcTxKnxgLO1Mqzwf2ovlkMmoU?purpose=inline)

**NASA 月球高程数据**

用于生成真实月球宏观地形，再通过程序化方法补充高程数据无法覆盖的细节。

[NASA 月球 DEM 数据](https://pgda.gsfc.nasa.gov/products/view/66?utm_source=chatgpt.com)

其中 OmniLRS 尤其值得参考。其大规模场景可以将约 5 m/pixel 的原始高程数据，通过程序化生成细化到 2.5 cm/pixel，并使用 Geometry Clipmaps 支持大规模地形渲染。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



## **五、光照和相机也很关键**

你这张图片除了月面材质，还能看到较强的明暗对比、边缘暗角以及疑似色差的效果。

| 渲染参数                 | 建议             |
| -------------------- | -------------- |
| 光源                   | Distant Light  |
| 太阳高度角                | 25°–45°，用于初步调试 |
| 太阳视角直径               | 约 0.53°        |
| Dome Light           | 关闭或仅保留合理的环境反射  |
| 全局光照                 | 开启             |
| 大气散射                 | 关闭             |
| Chromatic Aberration | 按相机需求添加        |
| Vignette             | 按相机需求添加        |

不要直接把阴影绘制到 Albedo Map 中，否则太阳方向发生变化时，地面的阴影就不合理了。

如果还需要研究真实月壤的光度特性，则可以进一步使用 **Hapke Reflectance Model**，而不是仅使用通用 PBR 材质近似月壤的反射行为。

## **六、结合你的 SRB 空间机器人仿真**

我比较建议你采用下面的架构，而不是直接把高精度渲染地形用于所有强化学习环境。

**Lunar Terrain Generator**

DEM + Crater + Noise + Rock Distribution

**Physics Mesh**

较低复杂度

碰撞计算

摩擦与接触

机器人动力学

**Visual Mesh**

较高视觉精度

PBR 材质

高频法线贴图

光线追踪渲染

**Space Robot Simulation**

RL Training / Visual Perception / Sim-to-Real

这样既可以保证大规模并行强化学习的训练效率，又可以在需要视觉感知和论文展示时开启高质量渲染。当然，两套网格的关键地形形状必须保持一致，否则会出现机器人接触位置与视觉地形不匹配的问题。

**我建议你优先研究 OmniLRS 的材质资源和地形生成模块。** 没有必要从零开始设计整套月球渲染系统，你完全可以将它的视觉环境构建方法与现有的 SRB、Cross-Phy 仿真结合起来。

以上是根据截图推断的复现方案，并不能确定原图实际使用的软件、材质文件和渲染参数；表中的数值也都是调试初值，而非经过月面实测标定的参数。