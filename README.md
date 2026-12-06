# 无人机视觉识别数据增强与训练整合工程 (`vision_sum`)

本项目将历次无人机视觉比赛积累的多个分散仓库与服务器本地迭代目录，按业务场景彻底整理为两条独立演进的主线：

1. **`general_detection/`（常规目标检测识别增强方案）**：面向任意实拍前景目标（如机器狗识别球类/可乐/方块、地面标靶 `H`、`target`、桥/车/坦克等）与背景合成的标准 YOLO 数据增强、采集、训练与推理工具链，整合自 `wwzzyy38/yolo_train_gjs`、`/home/airhust/craic/hcs` 与 `/home/airhust/craic/cyberdog_real`，并针对 `4.py` 的全部遗留 Bug 与工程瓶颈重构出 **`5.py`**。
2. **`craic_special/`（CRAIC 比赛特化识别方案）**：面向“背景图 → 靶标贴图 → 靶心 CIFAR-100 小目标（32×32）”三层嵌套合成任务的特化方案，完整保留并合并了初期研发仓库 `wwzzyy38/pica32`（`1.py`~`5.py`、`cut.py`、`place.py`、`classes.txt`）与后期迭代仓库 `wwzzyy38/craic-yolo-vision`（`5_optimized.py`~`real_rotate.py`、域标定脚本及训练脚本）。

---

## 目录结构总览

```text
vision_sum/
├── README.md                              # 本文档：文件说明、演进路线与端到端使用指南
├── tools/                                 # 通用采集与视频推理工具（两条主线共用）
│   ├── take_photos.py                     # 640×480 摄像头采集工具 (yolo_train_gjs)
│   └── yolo_predict_video.py              # 视频流式推理与标注导出工具 (yolo_train_gjs)
├── general_detection/                     # 主线一：常规识别增强方案
│   ├── 1.py                               # [早期] 基础多进程贴图 + 360° 循环 (yolo_train_gjs)
│   ├── 2.py                               # [迭代] 背景色块噪声 + CPU 动态模糊 + 框校验 (hcs/cyberdog_real)
│   ├── 3.py                               # [迭代] 修复 y_center Bug + 美化标注可视化 (hcs/cyberdog_real)
│   ├── 4.py                               # [迭代] 扁平化输入 + 去360°循环 + --angle_range + --debug 隔离 (cyberdog_real)
│   ├── 5.py                               # [推荐] 彻底修复 4.py 缺陷的新一代通用增强引擎
│   ├── train.py                           # YOLO26n 训练入口 (cyberdog_real)
│   └── legacy_yolo_train_gjs/             # 早期 GitHub 原始副本留档（含未修复 Bug 的 2.py/3.py/train.py）
│       ├── 2.py
│       ├── 3.py
│       └── train.py
└── craic_special/                         # 主线二：CRAIC 特化识别方案 (pica32 + craic-yolo-vision)
    ├── classes.txt                        # pica32 初期 32 类 CIFAR-100 类别清单
    ├── cut.py                             # 固定标靶区域批量裁剪预处理脚本 (pica32)
    ├── place.py                           # 按图片文件名自动归类到同名子目录工具 (pica32)
    ├── 1.py ~ 5.py                        # pica32 初期 1280×1280 嵌套贴图迭代版
    ├── 5_optimized.py                     # 转入 640×480 + 精确仿射 bbox + PyTorch CUDA + 有界并发
    ├── 6.py                               # 32×32 最近邻像素块 + 相机退化模拟实验版
    ├── 7.py                               # 主力基线定稿版（正交旋转 + 严格划分 + 全覆盖 + YAML 配置）
    ├── 8.py                               # 分类优先温和增强参数版
    ├── 9.py                               # 复用 7.py 的单类别 target 检测消融版
    ├── 7_rotate.py                        # 0/90/180/270 + 小角度微扰版本
    ├── zyt.py                             # 纯 CPU 复刻 realscene 风格（短边比例 + 透视 + 油墨反光）
    ├── 10.py                              # 7_rotate 与 realscene 融合版（先增强靶标再贴小图）
    ├── calibrate_augment_profile.py       # 真实域/合成域统计对齐，自动生成增强配置 YAML
    ├── real.py                            # 集大成实景版（分离增强 + 5px 边缘羽化 + GPU 混合）
    ├── real_rotate.py                     # real.py 调参旋转版（0/90/180/270 ± 20°，2.95x）
    ├── train_super.py                     # 早期防类别跳变强 cls 权重训练脚本
    ├── train.py                           # 收紧几何/颜色扰动的标准训练脚本
    └── train_rotate.py                    # 适配 real_rotate 数据的训练脚本
```

---

## 一、主线一：常规识别增强方案 (`general_detection/`)

### 1.1 演进路线图

```mermaid
flowchart LR
    G1["1.py (yolo_train_gjs)<br/>多进程贴图 + 360°硬循环"] --> G2L["legacy/2.py<br/>随机色块 + 均匀噪声"]
    G2L --> G3L["legacy/3.py<br/>动态模糊 + cv2.cuda(崩溃) + y_center错写"]
    G2L --> H2["2.py (hcs/cyberdog_real)<br/>引入CPU动态模糊 + bbox校验"]
    G3L --> H3["3.py (hcs/cyberdog_real)<br/>修复y_center + 去numba + 改进画框"]
    H3 --> C4["4.py (cyberdog_real)<br/>扁平input_data + 去360°循环 + --angle_range + --debug隔离"]
    C4 --> C5["5.py (本工程重构)<br/>修CUDA混合/按需缓存/双布局兼容/bbox截断/精确覆盖/羽化"]
```

### 1.2 逐文件解析

| 文件 | 来源 | 核心内容与改进 | 遗留缺陷 / 注意事项 |
| :--- | :--- | :--- | :--- |
| `1.py` | `yolo_train_gjs` | 读取 `input_data/{background, label/classes.txt, <cls>/}`；多进程池生成，每个外层任务内部循环 `range(360)` 度旋转，四角点仿射变换映射 bbox 并以 Alpha 混合贴到背景，8:2 随机划分 train/val，输出 `yolo_dataset_809`。 | 1. 样本总数 = `num_output_images × 360`，语义反直觉。<br>2. 背景图像数组全量通过进程参数序列化复制，内存开销大。<br>3. 计算了目录 `class_id` 但实际写标签用 `.txt` 原值。<br>4. 宽高强行 `max(0.02, ...)` 撑大小目标，且超出背景边界时 bbox 不裁剪。<br>5. 放置全失败仍写空文件。 |
| `2.py` | `cyberdog_real` / `hcs` | 相比 `legacy_yolo_train_gjs/2.py`（仅加了色块和噪声），本版同时吸收了 `3.py` 的 CPU `apply_motion_blur` 和 `transform_bbox` 校验（公式正确），`scale=(0.3, 1.2)`，输出 `yolo_dataset_1203`。 | 保留 `1.py` 的 360° 循环、全量内存拷贝、无裁剪截断与 `cv2.add` 单向偏亮噪声问题。 |
| `3.py` | `cyberdog_real` / `hcs` | 修复了 `legacy/3.py` 中 `new_y_center = ((new_y1+new_y2)/new_h)/new_h` 的致命笔误，去掉无用的 `numba/math` 导入，完善 `draw_yolo_labels`（裁剪框、加文字底色、顶部空间不足自动置底），增加 `--draw_labels`。 | 1. `blend_with_alpha_cuda` 调用 `cv2.cuda.addWeighted(bg_gpu, 1.0, fg_gpu, 1.0, 0.0)`，忽略偏移和 Alpha，且尺寸/通道不同，只要有 `cv2.cuda` 必然崩溃。<br>2. `--draw_labels` 直接把绿框画到训练图像上污染数据集。 |
| `4.py` | `cyberdog_real` | 1. 输入结构改为扁平化 `input_data/{background, image, label, classes.txt}`，天然支持单图多框并消除目录类别冲突。<br>2. 取消 360° 内循环，改由 `--num_output_images` 直接控制总样本数。<br>3. 新增 `--angle_min`/`--angle_max`/`--angle_range`（默认 `[-5, 5]`）。<br>4. 新增 `--debug` 把可视化图单独输出到 `带上标记框的生成后的图片/`，不污染训练集。<br>5. 补充 `rotate_and_scale_image_cuda` 透明边界参数。 | 1. **未修复 `blend_with_alpha_cuda` 崩溃 Bug**（仅因服务器上 OpenCV 未编译 CUDA 回退 CPU 才没暴露）。<br>2. 依然把全部背景图数组序列化传递给多进程。<br>3. 前景超界时只 clamp 中心而不做边界交集截断，且保留 `0.02` 最小框强行下限。<br>4. 缺乏精确 train/val 划分与原图训练集覆盖保障；仍使用偏亮均匀噪声。 |
| **`5.py`** | **本次新增重构** | **全面解决 `4.py` 问题**：<br>1. 移除错误 `cv2.cuda` 调用，提供精确 ROI Alpha 混合 + 可选 PyTorch CUDA 大图加速（自动回退 CPU）。<br>2. 仅传文件路径 + Worker 内 `@lru_cache` 按需读图，支持 `thread/process/auto` 与有界队列。<br>3. 同时兼容 `4.py` 扁平目录与 `1-3.py` 分类子目录（可选 `--class_from_dir` 强制对齐目录类别）。<br>4. 精确全局 bbox 投影与画布交集裁剪，用像素尺寸 `--min_box_px` 与可见率 `--min_visibility` 过滤极小/残缺目标。<br>5. `split_plan` 严格配比 + `forced_by_idx` 训练集全覆盖计划 + `--empty_bg_prob` 可选负样本。<br>6. 零均值高斯噪声、边缘羽化 `--feather_radius`、光度/JPEG 退化、独立 `debug/`（含 `--debug_max_images`）、标准 `dataset.yaml`。 | 建议作为今后所有常规无人机/机器狗目标检测任务的主力增强脚本。 |
| `train.py` | `cyberdog_real` | 调用 Ultralytics `YOLO('yolo26n.pt')` 在 `./yolo_dataset/dataset.yaml` 上训练 100 轮（`batch=128, imgsz=640, patience=15`）。 | 可配合 `5.py` 生成的 `dataset.yaml` 直接训练。 |
| `../tools/take_photos.py` | `yolo_train_gjs` | 从指定摄像头采集 640×480 图像，支持 GUI 回车拍照及 `--no-gui` 终端模式（已提至根目录 `tools/` 共用）。 | 用于快速采集前景目标与现场背景图。 |
| `../tools/yolo_predict_video.py` | `yolo_train_gjs` | 对视频文件或目录内唯一视频运行 YOLO 流式推理并保存标注视频（已提至根目录 `tools/` 共用）。 | 用于外场飞行录像评测模型效果。 |

---

## 二、主线二：CRAIC 特化识别方案 (`craic_special/`)

### 2.1 演进路线图

```mermaid
flowchart TD
    P1["pica32/1.py<br/>1280×1280 + 3x放大 + 全加载内存 + 框近似Bug"] --> P2["pica32/2.py<br/>背景随机半透明块 + 高斯/椒盐噪声<br/>(引入归一化bbox混用Bug)"]
    P2 --> P3["pica32/3.py<br/>修复归一化混用 + ThreadPool(8) + ±180°旋转"]
    P3 --> P4["pica32/4.py<br/>改为传路径按需读图 + 分批生成(1000/批)"]
    P4 --> P5["pica32/5.py<br/>apply_advanced_augmentations + 2.5x缩放"]
    P5 --> O5["5_optimized.py<br/>640×480输出 + 精确四角点仿射bbox + Torch GPU + LRU缓存 + 锐化/终极噪声"]
    O5 --> V6["6.py<br/>32×32最近邻像素块 + 相机退化模拟"]
    O5 --> V7["7.py (基线定稿)<br/>0/90/180/270离散旋转 + split_plan + 训练集全覆盖 + --aug_profile_yaml"]
    V7 --> V9["9.py<br/>单类别 target 消融"]
    V7 --> V8["8.py<br/>分类优先温和参数"]
    V7 --> V7r["7_rotate.py<br/>0/90/180/270 + ±10°微扰"]
    V7 <--> CAL["calibrate_augment_profile.py<br/>真实域/合成域统计对齐标定YAML"]
    V7r --> V10["10.py<br/>融合 realscene 轻量增强 + 先增靶标再贴小图 + 马赛克块 + 三混合噪声"]
    ZYT["zyt.py<br/>纯CPU复刻realscene + 短边自适应比例"] --> V10
    V10 --> REAL["real.py<br/>背景/靶标独立realscene增强 + 5px边缘羽化 + 油墨反光 + GPU混合"]
    REAL --> REALR["real_rotate.py<br/>恢复 0/90/180/270 ± 20° + 2.95x放大"]
```

### 2.2 逐文件解析

#### 第一阶段：`pica32` 初期研发 (`1.py`~`5.py`, `cut.py`, `place.py`, `classes.txt`)

- `classes.txt`：初期选取的 32 个 CIFAR-100 类别列表（`baby` 到 `worm`）。
- `cut.py`：辅助预处理脚本，按固定 YOLO 归一化坐标 `(0.5125, 0.479167, 0.46875, 0.633333)` 从 640×480 拍摄图中批量裁剪靶标图。
- `place.py`：辅助整理脚本，按图片文件名（不含扩展名）自动创建同名子目录并归类图片，用于构建 `objects/<class_name>/`。
- `1.py` (314行)：三层嵌套原型（背景裁剪为 `1280×1280`、CIFAR 对象 `3.0x` 贴到靶心、靶标缩放 `0.4~1.0` 并旋转 `-30~30°` 贴到背景）。**缺陷**：全量图片预读进内存；旋转 bbox 计算直接用 `scale_x = max_w / tar_original_w`（把旋转后外接画布的尺寸当成缩放比，角度越大框越歪）。
- `2.py` (267行)：新增半透明彩色方块干扰与高斯/椒盐噪声，并在 `data.yaml` 写入元信息。**缺陷**：`place_object_on_target_center` 改成了返回归一化坐标，但 `generate_dataset` 仍按像素坐标做加法，导致标签错误。
- `3.py` (250行)：回调回像素坐标（修复 `2.py` 错位），引入 `ThreadPoolExecutor(max_workers=8)`，将靶标尺度扩到 `0.8~1.4`、旋转扩到 `-180~180°`。
- `4.py` (296行)：**关键内存优化**——改为启动时仅扫描文件路径（`load_image_paths`），生成阶段按需 `cv2.imread`，并以 `batch_size=1000` 分批提交线程池。
- `5.py` (381行)：引入 `apply_advanced_augmentations`（对 50% 靶标随机叠加 1~3 种亮度/对比度、高斯噪声、三方向动态模糊、HSV、高斯/中值/双边滤波），中心前景放大倍率调整为 `2.5x`，靶标尺度 `1.2~2.0`。仍遗留 `scale_x = max_w / tar_original_w` 的旋转框误差及 `temp/` 中转目录问题。

#### 第二阶段：`craic-yolo-vision` 工程化与域对齐迭代

- `5_optimized.py` (1059行)：**架构分水岭**。输出画幅改回赛场相机分辨率 `640×480`（函数名保留 `crop_background_to_1280`）；引入 `_compute_global_bbox_after_rotation` 通过四角点旋转矩阵精确计算全局外接框；新增 PyTorch CUDA 加速算子（`accelerated_resize`/`warp_affine`/`gaussian_blur`）、`@lru_cache(2048)`、有界并发队列（`ThreadPoolExecutor`/`ProcessPoolExecutor` + `queue_factor`）、Gamma/阴影/Cutout/JPEG 压缩/整图锐化与高斯噪声、直写 `train/val` 省去 `temp/` 移动、`--debug_draw_labels` 调试图。
- `6.py` (1102行)：在 `5_optimized.py` 框架上专门模拟**“32×32 打印后相机拍摄感”**：强制压回 `32×32` 后用 `cv2.INTER_NEAREST` 最近邻放大 `2.8x` 保留像素块边界，再叠加局部轻模糊/噪声/JPEG 退化（`apply_object_camera_degradation`）。
- `7.py` (1265行)：**最稳健的主线基线**。引入：
  - `DEFAULT_ROTATION_CHOICES = (0, 90, 180, 270)` 解决任意角度导致的类别方向混淆；
  - `split_plan` 精确控制训练/验证集比例；
  - `forced_object_by_sample_idx` + `DEFAULT_GENERATE_RETRY=5` 保障每张前景图尽量至少进入训练集一次；
  - `--aug_profile_yaml` 支持加载外部增强配置 YAML。
- `8.py` (1142行)：从 `7.py` 分叉（去掉 YAML 注入），针对细粒度分类跳变大幅收窄亮度、对比度、HSV、Gamma、噪声与锐化参数（“分类优先的温和配置”）。
- `9.py` (470行)：通过 `importlib.util` 动态复用 `7.py`，将全部前景类合并为单类 `0: target`，用于评估“定位 vs 分类”瓶颈。
- `7_rotate.py` (1186行)：在 `7.py` 基础上增加 `--small_rotate_prob`（0.6）与 `--small_rotate_max_deg`（10°），在正交旋转上叠加小角度微扰。
- `zyt.py` (924行)：纯 CPU 复刻 `Realscene-Yolo` 思路（PIL+OpenCV），引入 `Image.QUAD` 透视畸变、`apply_ink_reflection` 油墨反光、按靶标短边比例（`0.10~0.18`）自适应缩放中心目标。
- `10.py` (1300行)：融合 `7_rotate.py` 与 `realscene` 风格。**关键改进**：把增强移到贴中心目标之前（先增强靶标再贴小图，避免中心 32×32 目标被破坏）；背景改为像素级彩色马赛克块（`apply_color_mosaic_blocks`）与高斯/椒盐/泊松混合终极噪声；`auto` 并发优先使用线程池。
- `calibrate_augment_profile.py` (719行)：**域自适应参数标定工具**。提取真实赛场标注框与合成图框内的亮度、对比度、Laplacian 清晰度、噪声、JPEG 块效应（`blockiness`）、HSV 离散度与局部光照不均（`illum_std`），支持 `single` 和 `compare` 对齐模式，自动输出 `aug_profile.auto.yaml` 供 `7.py` 使用。
- `real.py` (1452行)：**实景迁移集大成版**。背景与靶标采用独立 `realscene` 增强流程；新增 **`_build_edge_feather_alpha`（5px 边缘羽化）** 消除靶标贴图硬边；`overlay_transparent` 支持 PyTorch GPU 加速；默认旋转 `(0,) + ±45°`。
- `real_rotate.py` (1452行)：基于 `real.py` 微调超参——恢复 `(0, 90, 180, 270) ± 20°` 旋转、中心目标放大倍率调至 `2.95x`、默认样本数 `400000`。
- **已知跨脚本细节提醒**（保留原文件未篡改）：`7.py`/`8.py`/`7_rotate.py`/`10.py`/`real.py`/`real_rotate.py` 中当背景图损坏读取返回 `None` 时 `generate_single_sample` 返回了 3 元组而外层解包 4 元组（确保 `backgrounds/` 内无损坏图片即可避免）；`10.py`/`real.py`/`real_rotate.py` 的椒盐噪声对通道维使用了 `i - 1` 导致只落在 B/G 通道。

#### 第三阶段：CRAIC 训练调参演进 (`train_super.py` → `train.py` → `train_rotate.py`)

| 脚本 | 关键策略演进 |
| :--- | :--- |
| `train_super.py` | 针对早期间歇性类别跳变：使用 `SGD`（避免 `auto` 覆盖学习率）、降低 `lr0=0.002`、`cls=3.0` 强化分类损失、`dfl=0.1` 降低合成框边缘回归权重。 |
| `train.py` | 改为从 `yolo26m.pt` 重头训练，显著收紧训练期几何与颜色扰动（`degrees=2.0, mosaic=0.05, erasing=0.0`），引入 `label_smoothing=0.03`、`cos_lr=True`、`amp=False`、`cls=2.2, box=5.0, dfl=1.3`。 |
| `train_rotate.py` | 针对 `real_rotate.py` 数据进一步收紧 `degrees=1.5, mosaic=0.03, close_mosaic=25`，`label_smoothing=0.04`、`cls=2.5`、`batch=32`、`amp=True`、`epochs=60`。 |

---

## 三、端到端使用指南（从数据增强到模型训练）

### 3.1 环境准备

两套方案共用同一套 Python 视觉训练环境（推荐 Python 3.9+）：

```bash
pip install opencv-python numpy pyyaml tqdm ultralytics
# 可选：若需启用 PyTorch CUDA 图像几何/混合加速，安装对应 CUDA 版本的 torch
```

---

### 3.2 方案 A：常规目标检测（推荐使用 `general_detection/5.py`）

#### 第一步：准备采集与标注数据

1. （可选）使用摄像头采集图片：
   ```bash
   python tools/take_photos.py --camera 0 --output-dir raw_photos
   ```
2. 使用 LabelImg / AnyLabeling 等工具对前景目标标注为 YOLO `.txt` 格式，并按如下**任意一种**目录组织到 `input_data/`：
   - **布局一（推荐，扁平结构，支持单图多框）**：
     ```text
     input_data/
     ├── background/       # 赛场/地面背景图
     ├── image/            # 含前景目标的图片
     ├── label/            # 与 image/ 同名的 .txt 标签
     └── classes.txt       # 类别名列表（按行定义 class_id 0, 1, 2...）
     ```
   - **布局二（兼容旧版，分类子目录结构）**：
     ```text
     input_data/
     ├── background/
     ├── label/            # 含 classes.txt 与同名 .txt 标签
     ├── class_a/
     └── class_b/
     ```

#### 第二步：运行 `5.py` 生成增强数据集（先开 `--debug` 抽检！）

先生成 200 张开启 `--debug` 抽检标注框是否精准（可视化图会独立保存至 `yolo_dataset/debug/`，不污染训练集）：

```bash
python general_detection/5.py \
  --input_dir ./input_data \
  --output_dir ./yolo_dataset \
  --num_output_images 200 \
  --output_size 640 480 \
  --angle_range -15 15 \
  --scale_min 0.45 --scale_max 1.0 \
  --feather_radius 2 \
  --debug --debug_max_images 50
```

抽检无误后，全量生成（例如 20,000 张，并可附加 `--empty_bg_prob 0.05` 生成 5% 纯背景负样本抑制误检）：

```bash
python general_detection/5.py \
  --input_dir ./input_data \
  --output_dir ./yolo_dataset \
  --num_output_images 20000 \
  --output_size 640 480 \
  --angle_range -15 15 \
  --empty_bg_prob 0.05 \
  --max_workers 16
```

> 若使用旧版分类目录结构且担心标注 `.txt` 里的 `class_id` 标错，可追加 `--class_from_dir true` 强制按目录名映射到 `classes.txt`。

#### 第三步：YOLO 训练与视频验证

1. 确认 `general_detection/train.py` 中的 `data='./yolo_dataset/dataset.yaml'` 与 `model` 权重路径后开始训练：
   ```bash
   python general_detection/train.py
   ```
2. 使用训练产出的 `best.pt` 对外场实飞视频进行推理验证：
   ```bash
   python tools/yolo_predict_video.py \
     --video ./test.mp4 \
     --model ./runs/detect/gjs_train/weights/best.pt \
     --output ./predicted.mp4 \
     --conf 0.25 --imgsz 640
   ```

---

### 3.3 方案 B：CRAIC 嵌套标靶特化识别 (`craic_special/`)

#### 第一步：准备三层素材目录

```text
work_dir/
├── backgrounds/          # 场地实拍背景图
├── targets/              # 靶标底图（可用 cut.py 从实拍图批量裁剪）
└── objects/              # 按类别名分子目录存放目标图（可用 place.py 按文件名归类）
    ├── apple/
    ├── bear/
    └── ...
```

#### 第二步：选择合成方案（推荐两套工作流）

- **工作流 B1（推荐实景迁移风：`real_rotate.py` / `real.py`）**  
  具备 5px 边缘羽化、靶标与背景分离增强、油墨反光及可控离散+小角度旋转：
  ```bash
  # 先生成 100 张并开启调试框检查（输出到 dataset_check/debug/images）
  python craic_special/real_rotate.py \
    --target_dir ./targets --background_dir ./backgrounds --object_dir ./objects \
    --output_dir ./dataset_check --num_samples 100 --debug_draw_labels true

  # 抽检确认后，全量生成数据集
  python craic_special/real_rotate.py \
    --target_dir ./targets --background_dir ./backgrounds --object_dir ./objects \
    --output_dir ./dataset --num_samples 400000 \
    --small_rotate_prob 0.8 --small_rotate_max_deg 20.0 \
    --max_workers 24 --executor_mode auto
  ```

- **工作流 B2（推荐真实域自动标定风：`calibrate_augment_profile.py` + `7.py`）**  
  当现场灯光/模糊/压缩与合成数据存在显著域偏移时，先用少量已标注真实图自动对齐增强参数：
  ```bash
  # 1. 统计真实域与当前合成域差异，输出 aug_profile.auto.yaml
  python craic_special/calibrate_augment_profile.py \
    --mode compare \
    --real_dataset_root ./real_val_dataset \
    --synthetic_dataset_root ./dataset_check \
    --align_strength 0.8 \
    --out_yaml ./aug_profile.auto.yaml

  # 2. 用对齐后的配置驱动 7.py 生成大规模数据集
  python craic_special/7.py \
    --target_dir ./targets --background_dir ./backgrounds --object_dir ./objects \
    --output_dir ./dataset --num_samples 600000 \
    --aug_profile_yaml ./aug_profile.auto.yaml
  ```

#### 第三步：针对合成数据的稳定性训练

注意：使用合成数据训练 100 类细粒度小目标时，**务必降低 YOLO 在线二次强增强**（`mosaic`、`degrees`、`hsv`），避免破坏本已增强过的图像：

- 使用 `real_rotate.py` 产出的旋转数据：修改 `craic_special/train_rotate.py` 中 `base_ckpt`（例如 `yolo26m.pt` 或上阶段 `best.pt`）与 `data_yaml='./dataset/data.yaml'` 后运行：
  ```bash
  python craic_special/train_rotate.py
  ```
- 使用 `7.py` 正交旋转数据：对应运行 `craic_special/train.py`；若遇到类别跳变，可参考 `craic_special/train_super.py` 提高 `cls` 损失权重并降低 `lr0` 与 `dfl`。
