import os
import cv2
import numpy as np
import random
from tqdm import tqdm
import yaml
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

GPU_CONTEXT = {
    "enabled": False,
    "device_id": 0,
    "min_pixels": 0,
    "torch_available": False,
    "device": "cpu",
    "torch_gpu_blur": False,
}


# =========================
# 调试/运行默认配置（可直接在这里改）
# =========================
# 生成数据集的根目录（可用绝对路径或相对路径）
DEFAULT_SAVE_ROOT = "."
# 生成数据集文件夹名称（最终目录通常为 SAVE_ROOT/GENERATED_FOLDER_NAME）
DEFAULT_GENERATED_FOLDER_NAME = "dataset"

# 可选：直接指定完整输出目录（非空时优先级最高，覆盖上面两项）
DEFAULT_OUTPUT_DIR = ""
# 标靶图片目录
DEFAULT_TARGET_DIR = "targets"
# 背景图片目录
DEFAULT_BACKGROUND_DIR = "backgrounds"
# 目标物图片总目录（通常按类别分子目录）
DEFAULT_OBJECT_DIR = "objects"
# 需要生成的总样本数
DEFAULT_NUM_SAMPLES = 400000
# 训练集比例（验证集比例 = 1 - TRAIN_RATIO）
DEFAULT_TRAIN_RATIO = 0.8
# 线程池并发线程数
DEFAULT_MAX_WORKERS = 32
# JPEG 保存质量（范围建议 80~95，越高越慢）
DEFAULT_JPEG_QUALITY = 85
# 任务队列深度系数（实际并发任务上限=MAX_WORKERS*QUEUE_FACTOR）
DEFAULT_QUEUE_FACTOR = 6
# 并发执行器模式：auto(自动)、thread(线程)、process(多进程)
DEFAULT_EXECUTOR_MODE = "auto"

# 数据增强参数（统一调参区）
DEFAULT_AUG_NUM_MIN = 2
DEFAULT_AUG_NUM_MAX = 6
DEFAULT_AUG_EXTRA_PROB = 0.3
# realscene 风格增强概率
DEFAULT_RS_BRIGHTNESS_PROB = 0.5
DEFAULT_RS_CONTRAST_PROB = 0.5
DEFAULT_RS_COLOR_PROB = 0.5
DEFAULT_RS_HSV_PROB = 0.5
DEFAULT_RS_CUTOUT_PROB = 0.5
# realscene 原始配置：默认关闭几何形变与油墨反光
DEFAULT_RS_GEOMETRIC_AUG = False
DEFAULT_RS_INK_REFLECTION = False
# realscene 风格增强范围
DEFAULT_RS_BRIGHTNESS_RANGE = (0.6, 1.35)
DEFAULT_RS_CONTRAST_RANGE = (0.8, 1.2)
DEFAULT_RS_COLOR_RANGE = (0.5, 1.5)
DEFAULT_RS_HSV_DELTA = 0.10
# realscene 风格最终噪声参数
DEFAULT_RS_FINAL_NOISE_PROB = 0.5
DEFAULT_RS_GAUSSIAN_NOISE_PROB = 0.5
DEFAULT_RS_GAUSSIAN_VAR_RANGE = (1.0, 10.0)
DEFAULT_RS_SP_NOISE_PROB = 0.3
DEFAULT_RS_SP_AMOUNT_RANGE = (0.001, 0.005)
DEFAULT_RS_POISSON_NOISE_PROB = 0.3
DEFAULT_RS_POISSON_INTENSITY = 0.1
DEFAULT_RS_INK_REFLECTION_PROB = 0.3
DEFAULT_RS_INK_REFLECTION_BRIGHTNESS_RANGE = (0.5, 1.5)
DEFAULT_RS_CUTOUT_MASK_SIZE_RANGE = (50, 100)
DEFAULT_RS_CUTOUT_NUM_MASKS_RANGE = (1, 5)
DEFAULT_RS_TARGET_SHARPNESS_PROB = 0.25
DEFAULT_RS_TARGET_COLOR_PROB = 0.35
DEFAULT_RS_TARGET_FLIP_PROB = 0.5
DEFAULT_RS_TARGET_BRIGHTNESS_RANGE = (0.7, 1.35)
DEFAULT_RS_TARGET_CONTRAST_RANGE = (0.8, 1.2)
DEFAULT_RS_TARGET_SHARPNESS_RANGE = (0.8, 1.2)
DEFAULT_RS_TARGET_COLOR_RANGE = (0.5, 1.5)
DEFAULT_BRIGHTNESS_RANGE = (-22, 45)
DEFAULT_CONTRAST_RANGE = (0.82, 1.30)
DEFAULT_NOISE_FACTOR_RANGE = (0.01, 0.12)
DEFAULT_MOTION_BLUR_KERNEL_RANGE = (3, 11)
DEFAULT_HSV_H_CHANGE = 25
DEFAULT_HSV_S_CHANGE = 40
DEFAULT_HSV_V_CHANGE = 24
DEFAULT_BLUR_KERNEL_CHOICES = (3, 5, 7, 9)
DEFAULT_GAMMA_RANGE = (0.9, 1.25)
DEFAULT_SHADOW_NUM_RANGE = (1, 2)
DEFAULT_SHADOW_SHADE_RANGE = (0.68, 0.90)
DEFAULT_CUTOUT_NUM_HOLES_RANGE = (1, 4)
DEFAULT_CUTOUT_HOLE_RATIO_RANGE = (0.05, 0.2)
DEFAULT_JPEG_ARTIFACT_QUALITY_RANGE = (35, 90)
# 整图随机锐化参数
DEFAULT_FINAL_SHARPEN_PROB = 0.0
DEFAULT_SHARPEN_AMOUNT_RANGE = (0.9, 0.9)
DEFAULT_SHARPEN_SIGMA_RANGE = (0.9, 0.9)
# 合成完成后整图高斯噪声参数
DEFAULT_FINAL_GAUSSIAN_NOISE_PROB = 0.0
DEFAULT_FINAL_GAUSSIAN_NOISE_RANGE = (0.02, 0.04)

# 贴图随机缩放范围
DEFAULT_TARGET_SCALE_MIN = 0.5
DEFAULT_TARGET_SCALE_MAX = 0.9
# 只允许目标贴图进行 0/90/180/270 度旋转
DEFAULT_ROTATION_CHOICES = (0, 90, 180, 270)
# 在基础角度上叠加小幅随机旋转的概率
DEFAULT_SMALL_ROTATE_PROB = 0.8
# 小幅随机旋转角度范围（单位：度，最终范围为 [-max, +max]）
DEFAULT_SMALL_ROTATE_MAX_DEG = 20.0
# 目标贴图边缘羽化半径（像素，<=0 表示关闭）
DEFAULT_TARGET_EDGE_FEATHER_RADIUS = 5
# 受控样本生成重试次数（用于尽量保证强制覆盖对象能够落到训练集中）
DEFAULT_GENERATE_RETRY = 5

# 是否将生成标签绘制到调试图（保存到 output_dir/debug/images）
DEFAULT_DEBUG_DRAW_LABELS = 0
# 调试图最大保存数量（<=0 表示不限制）
DEFAULT_DEBUG_MAX_IMAGES = 0
# 是否启用 GPU 优化（基于 Torch CUDA，不可用时回退 CPU）
DEFAULT_USE_GPU_OPTIMIZE = True
# GPU 设备编号
DEFAULT_GPU_DEVICE_ID = 0
# 触发 GPU 的最小像素数（太小的图直接走 CPU，减少传输开销）
DEFAULT_GPU_MIN_PIXELS = 256 * 256
# 是否启用 Torch GPU 高斯模糊（仅影响 gaussian blur 分支）
DEFAULT_TORCH_GPU_BLUR = 1


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.strip().lower()
    if v in ("1", "true", "t", "yes", "y", "on"):
        return True
    if v in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError("布尔值只支持: true/false, 1/0, yes/no")


def resolve_output_dir(output_dir, save_root, generated_folder_name):
    if output_dir:
        return os.path.abspath(output_dir)
    return os.path.abspath(os.path.join(save_root, generated_folder_name))


def init_gpu_context(use_gpu_optimize, gpu_device_id=0, gpu_min_pixels=512 * 512, torch_gpu_blur=False):
    GPU_CONTEXT["enabled"] = False
    GPU_CONTEXT["device_id"] = int(gpu_device_id)
    GPU_CONTEXT["min_pixels"] = max(0, int(gpu_min_pixels))
    GPU_CONTEXT["torch_available"] = torch is not None
    GPU_CONTEXT["device"] = "cpu"
    GPU_CONTEXT["torch_gpu_blur"] = bool(torch_gpu_blur)

    if not use_gpu_optimize:
        print("GPU优化: 已关闭（使用CPU）")
        return

    if torch is None:
        print("GPU优化: 未安装 PyTorch，回退 CPU")
        print("建议: conda/pip 安装支持 CUDA 的 torch 版本")
        return

    if not torch.cuda.is_available():
        print("GPU优化: torch 未检测到可用 CUDA 设备，回退 CPU")
        return

    device_count = torch.cuda.device_count()
    if gpu_device_id < 0 or gpu_device_id >= device_count:
        print(f"GPU优化: 设备编号 {gpu_device_id} 超出范围 [0, {device_count - 1}]，回退 CPU")
        return

    try:
        torch.cuda.set_device(gpu_device_id)
        GPU_CONTEXT["enabled"] = True
        GPU_CONTEXT["device"] = f"cuda:{gpu_device_id}"
        name = torch.cuda.get_device_name(gpu_device_id)
        print(
            f"GPU优化: 已启用 Torch CUDA 设备 {gpu_device_id} ({name})，"
            f"最小触发像素={GPU_CONTEXT['min_pixels']}"
        )
        if GPU_CONTEXT["torch_gpu_blur"]:
            print("GPU优化: 已启用 Torch GPU 高斯模糊")
    except Exception as e:
        print(f"GPU优化: Torch CUDA 初始化失败 ({e})，回退 CPU")


def _gpu_should_use(image):
    if not GPU_CONTEXT["enabled"] or torch is None:
        return False
    h, w = image.shape[:2]
    return (h * w) >= GPU_CONTEXT["min_pixels"]


def _to_torch_image(image):
    tensor = torch.from_numpy(image).to(GPU_CONTEXT["device"], non_blocking=True)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return tensor


def _from_torch_image(tensor):
    out = (tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
    return out


def _norm_to_pix_matrix(width, height):
    if width <= 1:
        sx = 0.0
        tx = 0.0
    else:
        sx = (width - 1) / 2.0
        tx = (width - 1) / 2.0

    if height <= 1:
        sy = 0.0
        ty = 0.0
    else:
        sy = (height - 1) / 2.0
        ty = (height - 1) / 2.0

    return np.array(
        [[sx, 0.0, tx], [0.0, sy, ty], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _pix_to_norm_matrix(width, height):
    if width <= 1:
        sx = 0.0
        tx = 0.0
    else:
        sx = 2.0 / (width - 1)
        tx = -1.0

    if height <= 1:
        sy = 0.0
        ty = 0.0
    else:
        sy = 2.0 / (height - 1)
        ty = -1.0

    return np.array(
        [[sx, 0.0, tx], [0.0, sy, ty], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def accelerated_resize(image, dsize=None, fx=None, fy=None, interpolation=cv2.INTER_LINEAR):
    if not _gpu_should_use(image):
        return cv2.resize(image, dsize, fx=fx, fy=fy, interpolation=interpolation)

    try:
        if dsize is None:
            h, w = image.shape[:2]
            dsize = (int(w * fx), int(h * fy))

        mode = "bilinear"
        if interpolation == cv2.INTER_NEAREST:
            mode = "nearest"
        elif interpolation == cv2.INTER_CUBIC:
            mode = "bicubic"

        tensor = _to_torch_image(image)
        kwargs = {}
        if mode in ("bilinear", "bicubic"):
            kwargs["align_corners"] = False
        out = F.interpolate(tensor, size=(dsize[1], dsize[0]), mode=mode, **kwargs)
        return _from_torch_image(out)
    except Exception:
        return cv2.resize(image, dsize, fx=fx, fy=fy, interpolation=interpolation)


def accelerated_warp_affine(image, matrix, dsize, border_value=(0, 0, 0, 0)):
    if not _gpu_should_use(image):
        return cv2.warpAffine(
            image,
            matrix,
            dsize,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )

    try:
        h_in, w_in = image.shape[:2]
        w_out, h_out = int(dsize[0]), int(dsize[1])

        m = np.asarray(matrix, dtype=np.float32)
        m3 = np.vstack([m, [0.0, 0.0, 1.0]]).astype(np.float32)
        m_inv = np.linalg.inv(m3)

        a_dst = _norm_to_pix_matrix(w_out, h_out)
        b_src = _pix_to_norm_matrix(w_in, h_in)
        theta = (b_src @ m_inv @ a_dst)[:2, :]

        src = _to_torch_image(image)
        theta_t = torch.from_numpy(theta).to(GPU_CONTEXT["device"]).unsqueeze(0)
        grid = F.affine_grid(theta_t, size=(1, src.shape[1], h_out, w_out), align_corners=True)
        sampled = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

        if border_value is not None and any(v != 0 for v in border_value[: src.shape[1]]):
            fill = torch.tensor(border_value[: src.shape[1]], device=sampled.device, dtype=sampled.dtype)
            fill = (fill / 255.0).view(1, -1, 1, 1)
            ones = torch.ones((1, 1, h_in, w_in), device=sampled.device, dtype=sampled.dtype)
            mask = F.grid_sample(ones, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            sampled = sampled + (1.0 - mask) * fill

        return _from_torch_image(sampled)
    except Exception:
        return cv2.warpAffine(
            image,
            matrix,
            dsize,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )


def accelerated_gaussian_blur(image, ksize):
    if not (_gpu_should_use(image) and GPU_CONTEXT.get("torch_gpu_blur", False)):
        return cv2.GaussianBlur(image, (ksize, ksize), 0)

    if ksize <= 1:
        return image
    if ksize % 2 == 0:
        ksize += 1

    try:
        tensor = _to_torch_image(image)
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
        coords = torch.arange(ksize, device=tensor.device, dtype=tensor.dtype) - (ksize - 1) / 2.0
        kernel_1d = torch.exp(-(coords**2) / (2 * sigma * sigma))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        kernel_2d = kernel_2d.view(1, 1, ksize, ksize)
        channels = tensor.shape[1]
        weight = kernel_2d.repeat(channels, 1, 1, 1)
        blurred = F.conv2d(tensor, weight, padding=ksize // 2, groups=channels)
        return _from_torch_image(blurred)
    except Exception:
        return cv2.GaussianBlur(image, (ksize, ksize), 0)


def create_directories(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "val"), exist_ok=True)


def crop_background_to_1280(background):
    # 修改为输出640x480分辨率
    target_w, target_h = 640, 480
    h, w = background.shape[:2]
    if h < target_h or w < target_w:
        scale = max(target_h / h, target_w / w)
        background = accelerated_resize(background, dsize=(int(w * scale), int(h * scale)))
        h, w = background.shape[:2]
    x = random.randint(0, w - target_w)
    y = random.randint(0, h - target_h)
    return background[y:y + target_h, x:x + target_w]


def load_image_paths(target_dir, background_dir, object_dir):
    target_paths = [
        os.path.join(target_dir, f)
        for f in os.listdir(target_dir)
        if f.lower().endswith(IMAGE_EXTS)
    ]

    background_paths = [
        os.path.join(background_dir, f)
        for f in os.listdir(background_dir)
        if f.lower().endswith(IMAGE_EXTS)
    ]

    object_paths = []
    for cls_name in os.listdir(object_dir):
        cls_dir = os.path.join(object_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for f in os.listdir(cls_dir):
            if f.lower().endswith(IMAGE_EXTS):
                object_paths.append((os.path.join(cls_dir, f), cls_name))

    print(f"已加载路径: {len(target_paths)} 标靶, {len(background_paths)} 背景, {len(object_paths)} 目标")
    return target_paths, background_paths, object_paths


@lru_cache(maxsize=8192)
def _load_image_cached(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return img


def load_image(path):
    img = _load_image_cached(path)
    if img is None:
        print(f"警告: 无法加载图片 {path}")
        return None
    return img.copy()


def apply_cutout(image):
    out = image.copy()
    h, w = out.shape[:2]
    mask_size = random.randint(*DEFAULT_RS_CUTOUT_MASK_SIZE_RANGE)
    num_masks = random.randint(*DEFAULT_RS_CUTOUT_NUM_MASKS_RANGE)

    max_size = max(1, min(h, w))
    mask_size = max(1, min(mask_size, max_size))

    for _ in range(num_masks):
        x = random.randint(0, max(0, w - mask_size))
        y = random.randint(0, max(0, h - mask_size))
        out[y:y + mask_size, x:x + mask_size] = np.random.randint(
            0,
            256,
            (mask_size, mask_size, 3),
            dtype=np.uint8,
        )
    return out


def apply_geometric_augmentation(image):
    if not DEFAULT_RS_GEOMETRIC_AUG:
        return image
    if random.random() >= 0.3:
        return image

    h, w = image.shape[:2]
    distortion = 0.1

    src = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [random.randint(0, int(w * distortion)), random.randint(0, int(h * distortion))],
            [w - 1 - random.randint(0, int(w * distortion)), random.randint(0, int(h * distortion))],
            [w - 1 - random.randint(0, int(w * distortion)), h - 1 - random.randint(0, int(h * distortion))],
            [random.randint(0, int(w * distortion)), h - 1 - random.randint(0, int(h * distortion))],
        ],
        dtype=np.float32,
    )

    m = cv2.getPerspectiveTransform(src, dst)
    return accelerated_warp_affine(
        image,
        m[:2, :],
        (w, h),
        border_value=(0, 0, 0),
    )


def apply_ink_reflection(image):
    if not DEFAULT_RS_INK_REFLECTION:
        return image

    h, w = image.shape[:2]
    reflection_mask = np.zeros((h, w), dtype=np.float32)

    center_x = random.randint(int(w * 0.2), int(w * 0.8))
    center_y = random.randint(int(h * 0.2), int(h * 0.8))
    radius_x = random.randint(10, 40)
    radius_y = random.randint(10, 40)
    angle = random.randint(0, 360)

    cv2.ellipse(reflection_mask, (center_x, center_y), (radius_x, radius_y), angle, 0, 360, 1.0, -1)
    reflection_mask = cv2.GaussianBlur(reflection_mask, (21, 21), 0)

    brightness_factor = random.uniform(*DEFAULT_RS_INK_REFLECTION_BRIGHTNESS_RANGE)
    reflection_mask = np.clip(reflection_mask * brightness_factor, 0, 1)

    img_float = image.astype(np.float32) / 255.0
    img_float = np.clip(img_float + reflection_mask[..., None], 0, 1)
    return (img_float * 255).astype(np.uint8)


def apply_advanced_augmentations(image):
    # 尽量对齐 realscene.py 的基础增强顺序与参数
    out = image.copy().astype(np.uint8)

    out = apply_geometric_augmentation(out)

    if random.random() < DEFAULT_RS_BRIGHTNESS_PROB:
        factor = random.uniform(*DEFAULT_RS_BRIGHTNESS_RANGE)
        out_f = out.astype(np.float32)
        out = np.clip(out_f * factor, 0, 255).astype(np.uint8)

    if random.random() < DEFAULT_RS_CONTRAST_PROB:
        factor = random.uniform(*DEFAULT_RS_CONTRAST_RANGE)
        mean = np.mean(out, axis=(0, 1), keepdims=True)
        out_f = out.astype(np.float32)
        out = np.clip((out_f - mean) * factor + mean, 0, 255).astype(np.uint8)

    if random.random() < DEFAULT_RS_COLOR_PROB:
        factor = random.uniform(*DEFAULT_RS_COLOR_RANGE)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        gray3 = np.stack([gray, gray, gray], axis=2)
        out_f = out.astype(np.float32)
        out = np.clip(out_f * factor + gray3.astype(np.float32) * (1.0 - factor), 0, 255).astype(np.uint8)

    if random.random() < DEFAULT_RS_HSV_PROB:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        delta_h = random.uniform(-DEFAULT_RS_HSV_DELTA, DEFAULT_RS_HSV_DELTA) * 180.0
        delta_s = random.uniform(-DEFAULT_RS_HSV_DELTA, DEFAULT_RS_HSV_DELTA) * 255.0
        delta_v = random.uniform(-DEFAULT_RS_HSV_DELTA, DEFAULT_RS_HSV_DELTA) * 255.0
        hsv[:, :, 0] = (hsv[:, :, 0] + delta_h) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + delta_s, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + delta_v, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if random.random() < DEFAULT_RS_CUTOUT_PROB:
        out = apply_cutout(out)

    return out


def apply_target_realscene_augmentation(image):
    out = image.copy().astype(np.uint8)

    # realscene target 增强：亮度/对比度总是执行
    bf = random.uniform(*DEFAULT_RS_TARGET_BRIGHTNESS_RANGE)
    out = np.clip(out.astype(np.float32) * bf, 0, 255).astype(np.uint8)

    cf = random.uniform(*DEFAULT_RS_TARGET_CONTRAST_RANGE)
    mean = np.mean(out, axis=(0, 1), keepdims=True)
    out = np.clip((out.astype(np.float32) - mean) * cf + mean, 0, 255).astype(np.uint8)

    # 25% 概率锐化
    if random.random() < DEFAULT_RS_TARGET_SHARPNESS_PROB:
        amount = random.uniform(*DEFAULT_RS_TARGET_SHARPNESS_RANGE)
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0, sigmaY=1.0)
        out = np.clip(cv2.addWeighted(out, 1.0 + amount, blur, -amount, 0), 0, 255).astype(np.uint8)

    # 35% 概率颜色增强
    if random.random() < DEFAULT_RS_TARGET_COLOR_PROB:
        sf = random.uniform(*DEFAULT_RS_TARGET_COLOR_RANGE)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        gray3 = np.stack([gray, gray, gray], axis=2)
        out = np.clip(out.astype(np.float32) * sf + gray3.astype(np.float32) * (1.0 - sf), 0, 255).astype(np.uint8)

    # 50% 概率水平翻转
    if random.random() < DEFAULT_RS_TARGET_FLIP_PROB:
        out = cv2.flip(out, 1)

    return out


def apply_color_mosaic_blocks(image, num_blocks=5, block_size_range=(20, 100)):
    out = image.copy()
    h, w = out.shape[:2]

    for _ in range(max(1, int(num_blocks))):
        block_w = random.randint(*block_size_range)
        block_h = random.randint(*block_size_range)
        block_w = max(1, min(block_w, w))
        block_h = max(1, min(block_h, h))

        x = random.randint(0, max(0, w - block_w))
        y = random.randint(0, max(0, h - block_h))

        # 颜色按像素随机，形成彩色马赛克块效果（参考 realscene 的 cutout 风格）
        out[y:y + block_h, x:x + block_w] = np.random.randint(
            0,
            256,
            size=(block_h, block_w, 3),
            dtype=np.uint8,
        )

    return out


def apply_realscene_random_noise(image):
    # 对齐 realscene.py 的最终噪声策略：高斯 + 椒盐 + 泊松 + 油墨反光
    out = image.copy()

    if random.random() < DEFAULT_RS_GAUSSIAN_NOISE_PROB:
        var = random.uniform(*DEFAULT_RS_GAUSSIAN_VAR_RANGE)
        sigma = var ** 0.5
        noise_factor = max(0.0, sigma / 255.0)
        out = add_gaussian_noise(out, noise_factor_range=(noise_factor, noise_factor))

    if random.random() < DEFAULT_RS_SP_NOISE_PROB:
        s_vs_p = 0.5
        amount = random.uniform(*DEFAULT_RS_SP_AMOUNT_RANGE)
        noisy = out.copy()

        num_salt = int(np.ceil(amount * noisy.size * s_vs_p))
        coords = [np.random.randint(0, max(1, i - 1), num_salt) for i in noisy.shape]
        noisy[tuple(coords)] = 0

        num_pepper = int(np.ceil(amount * noisy.size * (1.0 - s_vs_p)))
        coords = [np.random.randint(0, max(1, i - 1), num_pepper) for i in noisy.shape]
        noisy[tuple(coords)] = 255
        out = noisy

    if random.random() < DEFAULT_RS_POISSON_NOISE_PROB:
        img_float = out.astype(np.float32)
        noise = np.random.poisson(lam=img_float * DEFAULT_RS_POISSON_INTENSITY)
        out = np.clip(img_float + noise, 0, 255).astype(np.uint8)

    if random.random() < DEFAULT_RS_INK_REFLECTION_PROB:
        out = apply_ink_reflection(out)

    return out


def adjust_brightness_contrast(
    image,
    brightness_range=DEFAULT_BRIGHTNESS_RANGE,
    contrast_range=DEFAULT_CONTRAST_RANGE,
):
    brightness = random.randint(*brightness_range)
    contrast = random.uniform(*contrast_range)

    adjusted = image.astype(np.float32)
    adjusted = adjusted * contrast + brightness
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    return adjusted


def add_gaussian_noise(image, noise_factor_range=DEFAULT_NOISE_FACTOR_RANGE):
    noise_factor = random.uniform(*noise_factor_range)

    if _gpu_should_use(image):
        try:
            tensor = _to_torch_image(image)
            noise = torch.randn_like(tensor) * float(noise_factor)
            noisy = (tensor + noise).clamp(0.0, 1.0)
            return _from_torch_image(noisy)
        except Exception:
            pass

    noise = np.random.normal(0, noise_factor * 255, image.shape).astype(np.float32)
    noisy_image = image.astype(np.float32) + noise
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image


def apply_motion_blur(image, kernel_size_range=DEFAULT_MOTION_BLUR_KERNEL_RANGE):
    kernel_size = random.randint(*kernel_size_range)
    if kernel_size % 2 == 0:
        kernel_size += 1

    direction = random.choice(["horizontal", "vertical", "diagonal"])
    if direction == "horizontal":
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        kernel[(kernel_size - 1) // 2, :] = 1.0
    elif direction == "vertical":
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        kernel[:, (kernel_size - 1) // 2] = 1.0
    else:
        kernel = np.eye(kernel_size, dtype=np.float32)

    kernel /= kernel_size
    return cv2.filter2D(image, -1, kernel)


def change_hsv(image, h_change=DEFAULT_HSV_H_CHANGE, s_change=DEFAULT_HSV_S_CHANGE, v_change=DEFAULT_HSV_V_CHANGE):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-h_change, h_change)) % 180
    hsv[:, :, 1] *= random.uniform(1 - s_change / 100, 1 + s_change / 100)
    hsv[:, :, 2] *= random.uniform(1 - v_change / 100, 1 + v_change / 100)
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def apply_random_blur(image, blur_types=("gaussian", "median", "bilateral", "box")):
    blur_type = random.choice(blur_types)
    ksize = random.choice(DEFAULT_BLUR_KERNEL_CHOICES)

    if blur_type == "gaussian":
        return accelerated_gaussian_blur(image, ksize)
    if blur_type == "median":
        return cv2.medianBlur(image, ksize)
    if blur_type == "box":
        return cv2.blur(image, (ksize, ksize))
    return cv2.bilateralFilter(image, ksize, 75, 75)


def apply_gamma_transform(image, gamma_range=DEFAULT_GAMMA_RANGE):
    gamma = random.uniform(*gamma_range)
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)


def apply_random_shadow(image, num_shadows_range=DEFAULT_SHADOW_NUM_RANGE, shade_range=DEFAULT_SHADOW_SHADE_RANGE):
    out = image.copy().astype(np.float32)
    h, w = out.shape[:2]
    num_shadows = random.randint(*num_shadows_range)

    for _ in range(num_shadows):
        x1 = random.randint(0, w - 1)
        y1 = random.randint(0, h - 1)
        x2 = random.randint(0, w - 1)
        y2 = random.randint(0, h - 1)
        x3 = random.randint(0, w - 1)
        y3 = random.randint(0, h - 1)

        mask = np.zeros((h, w), dtype=np.uint8)
        points = np.array([[x1, y1], [x2, y2], [x3, y3]], dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)

        shade = random.uniform(*shade_range)
        out[mask == 255] *= shade

    return np.clip(out, 0, 255).astype(np.uint8)


def apply_random_cutout(
    image,
    num_holes_range=DEFAULT_CUTOUT_NUM_HOLES_RANGE,
    hole_ratio_range=DEFAULT_CUTOUT_HOLE_RATIO_RANGE,
):
    out = image.copy()
    h, w = out.shape[:2]
    num_holes = random.randint(*num_holes_range)

    for _ in range(num_holes):
        hole_w = max(1, int(w * random.uniform(*hole_ratio_range)))
        hole_h = max(1, int(h * random.uniform(*hole_ratio_range)))
        x1 = random.randint(0, max(0, w - hole_w))
        y1 = random.randint(0, max(0, h - hole_h))
        color = np.random.randint(0, 256, size=(3,), dtype=np.uint8)
        out[y1:y1 + hole_h, x1:x1 + hole_w] = color

    return out


def apply_jpeg_artifacts(image, quality_range=DEFAULT_JPEG_ARTIFACT_QUALITY_RANGE):
    quality = random.randint(*quality_range)
    ok, enc = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return image
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec if dec is not None else image


def apply_random_sharpen(
    image,
    amount_range=DEFAULT_SHARPEN_AMOUNT_RANGE,
    sigma_range=DEFAULT_SHARPEN_SIGMA_RANGE,
):
    amount = random.uniform(*amount_range)
    sigma = random.uniform(*sigma_range)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def place_object_on_target_center(target_image, object_image):
    obj_scaled = accelerated_resize(object_image, dsize=None, fx=2.95, fy=2.95)
    obj_h, obj_w = obj_scaled.shape[:2]
    tar_h, tar_w = target_image.shape[:2]

    x = max(0, tar_w // 2 - obj_w // 2)
    y = max(0, tar_h // 2 - obj_h // 2)
    obj_w_clipped = min(obj_w, tar_w - x)
    obj_h_clipped = min(obj_h, tar_h - y)
    obj_scaled = obj_scaled[:obj_h_clipped, :obj_w_clipped]

    target_out = target_image.copy()
    target_out[y:y + obj_h_clipped, x:x + obj_w_clipped] = obj_scaled

    bbox_x = x + obj_w_clipped / 2
    bbox_y = y + obj_h_clipped / 2
    bbox_w = obj_w_clipped
    bbox_h = obj_h_clipped
    return target_out, (bbox_x, bbox_y, bbox_w, bbox_h)


def check_overlap(rect1, rect2):
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    return not (x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1)


def overlay_transparent(background, overlay_bgra, x, y):
    h, w = overlay_bgra.shape[:2]
    y1, y2 = max(0, y), min(background.shape[0], y + h)
    x1, x2 = max(0, x), min(background.shape[1], x + w)
    if y1 >= y2 or x1 >= x2:
        return background

    oy1, oy2 = y1 - y, y2 - y
    ox1, ox2 = x1 - x, x2 - x

    src = overlay_bgra[oy1:oy2, ox1:ox2]

    if _gpu_should_use(background):
        try:
            bg_roi = background[y1:y2, x1:x2]
            src_rgb = src[:, :, :3]
            alpha_np = src[:, :, 3:4]

            bg_t = torch.from_numpy(bg_roi).to(GPU_CONTEXT["device"], non_blocking=True).float()
            src_t = torch.from_numpy(src_rgb).to(GPU_CONTEXT["device"], non_blocking=True).float()
            alpha_t = torch.from_numpy(alpha_np).to(GPU_CONTEXT["device"], non_blocking=True).float() / 255.0

            blended_t = alpha_t * src_t + (1.0 - alpha_t) * bg_t
            background[y1:y2, x1:x2] = blended_t.clamp(0, 255).byte().cpu().numpy()
            return background
        except Exception:
            pass

    alpha = (src[:, :, 3:4].astype(np.float32) / 255.0)
    blended = alpha * src[:, :, :3].astype(np.float32) + (1.0 - alpha) * background[y1:y2, x1:x2].astype(np.float32)
    background[y1:y2, x1:x2] = blended.astype(np.uint8)
    return background


def _build_edge_feather_alpha(width, height, feather_radius):
    radius = int(feather_radius)
    if radius <= 0:
        return np.full((height, width), 255, dtype=np.uint8)

    yy, xx = np.indices((height, width), dtype=np.float32)
    dist_to_edge = np.minimum.reduce(
        [
            xx,
            yy,
            (width - 1) - xx,
            (height - 1) - yy,
        ]
    )
    alpha = np.clip((dist_to_edge + 1.0) / float(radius), 0.0, 1.0)
    return (alpha * 255.0).astype(np.uint8)


def _compute_global_bbox_after_rotation(
    tar_bbox,
    tar_w,
    tar_h,
    tar_scaled_w,
    tar_scaled_h,
    max_w,
    max_h,
    rotation,
    x_offset,
    y_offset,
    bg_w,
    bg_h,
):
    bbox_x, bbox_y, bbox_w, bbox_h = tar_bbox
    sx = tar_scaled_w / float(tar_w)
    sy = tar_scaled_h / float(tar_h)

    x1 = (bbox_x - bbox_w / 2.0) * sx
    y1 = (bbox_y - bbox_h / 2.0) * sy
    x2 = (bbox_x + bbox_w / 2.0) * sx
    y2 = (bbox_y + bbox_h / 2.0) * sy

    place_x = (max_w - tar_scaled_w) // 2
    place_y = (max_h - tar_scaled_h) // 2

    corners = np.array(
        [
            [x1 + place_x, y1 + place_y, 1.0],
            [x2 + place_x, y1 + place_y, 1.0],
            [x2 + place_x, y2 + place_y, 1.0],
            [x1 + place_x, y2 + place_y, 1.0],
        ],
        dtype=np.float32,
    )

    rot_mat = cv2.getRotationMatrix2D((max_w / 2.0, max_h / 2.0), rotation, 1.0)
    rotated = corners @ rot_mat.T

    xs = rotated[:, 0] + x_offset
    ys = rotated[:, 1] + y_offset

    gx1 = np.clip(np.min(xs), 0, bg_w - 1)
    gy1 = np.clip(np.min(ys), 0, bg_h - 1)
    gx2 = np.clip(np.max(xs), 0, bg_w - 1)
    gy2 = np.clip(np.max(ys), 0, bg_h - 1)

    if gx2 <= gx1 or gy2 <= gy1:
        return None

    gcx = (gx1 + gx2) / 2.0
    gcy = (gy1 + gy2) / 2.0
    gw = gx2 - gx1
    gh = gy2 - gy1
    return gcx, gcy, gw, gh


def place_target_on_background(background, target_with_obj, scale, rotation, placed_rects):
    tar_h, tar_w = target_with_obj.shape[:2]
    tar_scaled = accelerated_resize(target_with_obj, dsize=None, fx=scale, fy=scale)
    tar_scaled_h, tar_scaled_w = tar_scaled.shape[:2]

    tar_scaled_bgra = cv2.cvtColor(tar_scaled, cv2.COLOR_BGR2BGRA)
    tar_scaled_bgra[:, :, 3] = _build_edge_feather_alpha(
        tar_scaled_w,
        tar_scaled_h,
        DEFAULT_TARGET_EDGE_FEATHER_RADIUS,
    )

    angle_rad = np.radians(rotation)
    cos_val, sin_val = abs(np.cos(angle_rad)), abs(np.sin(angle_rad))
    max_w = int(np.ceil(tar_scaled_w * cos_val + tar_scaled_h * sin_val))
    max_h = int(np.ceil(tar_scaled_w * sin_val + tar_scaled_h * cos_val))

    expanded_tar = np.zeros((max_h, max_w, 4), dtype=np.uint8)
    y1 = max(0, (max_h - tar_scaled_h) // 2)
    x1 = max(0, (max_w - tar_scaled_w) // 2)
    y2 = min(max_h, y1 + tar_scaled_h)
    x2 = min(max_w, x1 + tar_scaled_w)
    expanded_tar[y1:y2, x1:x2] = tar_scaled_bgra[: y2 - y1, : x2 - x1]

    rot_mat = cv2.getRotationMatrix2D((max_w // 2, max_h // 2), rotation, 1.0)
    tar_rotated = accelerated_warp_affine(
        expanded_tar,
        rot_mat,
        (max_w, max_h),
        border_value=(0, 0, 0, 0),
    )
    if tar_rotated is None:
        return None

    bg_h, bg_w = background.shape[:2]
    max_attempts = 100
    x_offset, y_offset = 0, 0

    for _ in range(max_attempts):
        x = random.randint(0, max(0, bg_w - max_w))
        y = random.randint(0, max(0, bg_h - max_h))
        new_rect = (x, y, max_w, max_h)
        if all(not check_overlap(new_rect, rect) for rect in placed_rects):
            x_offset, y_offset = x, y
            placed_rects.append(new_rect)
            break
    else:
        return None

    background = overlay_transparent(background, tar_rotated, x_offset, y_offset)
    return {
        "bg": background,
        "x_offset": x_offset,
        "y_offset": y_offset,
        "max_w": max_w,
        "max_h": max_h,
        "tar_w": tar_w,
        "tar_h": tar_h,
        "tar_scaled_w": tar_scaled_w,
        "tar_scaled_h": tar_scaled_h,
        "rotation": rotation,
    }


def add_random_blocks(background, num_blocks=5, block_size_range=(20, 100)):
    return apply_color_mosaic_blocks(
        background,
        num_blocks=num_blocks,
        block_size_range=block_size_range,
    )


def _draw_labels_on_image(image, labels, class_names):
    out = image.copy()
    h, w = out.shape[:2]
    for cls_idx, (xc, yc, bw, bh) in labels:
        x1 = int((xc - bw / 2.0) * w)
        y1 = int((yc - bh / 2.0) * h)
        x2 = int((xc + bw / 2.0) * w)
        y2 = int((yc + bh / 2.0) * h)

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = class_names[cls_idx] if 0 <= cls_idx < len(class_names) else str(cls_idx)
        cv2.putText(out, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out


def generate_single_sample(
    target_paths,
    background_paths,
    object_paths,
    class_to_idx,
    small_rotate_prob=DEFAULT_SMALL_ROTATE_PROB,
    small_rotate_max_deg=DEFAULT_SMALL_ROTATE_MAX_DEG,
    forced_object_entry=None,
):
    bg_path = random.choice(background_paths)
    bg = load_image(bg_path)
    if bg is None:
        return None, None, False
    bg = crop_background_to_1280(bg)
    bg = apply_advanced_augmentations(bg)

    placed_rects = []
    labels = []
    forced_labeled = False
    used_object_paths = set()
    bg_h, bg_w = bg.shape[:2]

    for idx in range(random.randint(1, 5)):
        tar_path = random.choice(target_paths)
        tar = load_image(tar_path)
        if tar is None:
            continue

        use_forced = (forced_object_entry is not None and idx == 0)
        if use_forced:
            obj_path, obj_cls = forced_object_entry
        else:
            obj_path, obj_cls = random.choice(object_paths)

        obj = load_image(obj_path)
        if obj is None:
            continue

        # 先做 target 增强，再贴中间目标，避免中心对象被增强扰动
        tar = apply_target_realscene_augmentation(tar)

        cls_idx = class_to_idx[obj_cls]
        tar_with_obj, tar_bbox = place_object_on_target_center(tar, obj)

        scale = random.uniform(DEFAULT_TARGET_SCALE_MIN, DEFAULT_TARGET_SCALE_MAX)
        base_rotation = random.choice(DEFAULT_ROTATION_CHOICES)
        extra_rotation = 0.0
        if random.random() < small_rotate_prob:
            extra_rotation = random.uniform(-small_rotate_max_deg, small_rotate_max_deg)
        rotation = base_rotation + extra_rotation
        placed = place_target_on_background(bg, tar_with_obj, scale, rotation, placed_rects)
        if placed is None:
            continue

        bg = placed["bg"]
        global_bbox = _compute_global_bbox_after_rotation(
            tar_bbox=tar_bbox,
            tar_w=placed["tar_w"],
            tar_h=placed["tar_h"],
            tar_scaled_w=placed["tar_scaled_w"],
            tar_scaled_h=placed["tar_scaled_h"],
            max_w=placed["max_w"],
            max_h=placed["max_h"],
            rotation=placed["rotation"],
            x_offset=placed["x_offset"],
            y_offset=placed["y_offset"],
            bg_w=bg_w,
            bg_h=bg_h,
        )
        if global_bbox is None:
            continue

        gcx, gcy, gw, gh = global_bbox
        labels.append((cls_idx, (gcx / bg_w, gcy / bg_h, gw / bg_w, gh / bg_h)))
        used_object_paths.add(obj_path)
        if use_forced:
            forced_labeled = True

    if labels and random.random() < DEFAULT_RS_FINAL_NOISE_PROB:
        bg = apply_realscene_random_noise(bg)

    return bg, labels, forced_labeled, used_object_paths


def generate_and_save_sample(
    sample_idx,
    output_dir,
    target_paths,
    background_paths,
    object_paths,
    class_to_idx,
    class_names,
    split_name,
    imwrite_params,
    debug_draw_labels,
    debug_dir,
    debug_max_images,
    small_rotate_prob,
    small_rotate_max_deg,
    forced_object_entry=None,
    max_generate_retry=DEFAULT_GENERATE_RETRY,
):
    force_cls_idx = None
    if forced_object_entry is not None:
        _, force_cls_name = forced_object_entry
        force_cls_idx = class_to_idx.get(force_cls_name)

    bg = None
    labels = None
    used_object_paths = set()
    for _ in range(max(1, int(max_generate_retry))):
        bg, labels, forced_labeled, used_object_paths = generate_single_sample(
            target_paths,
            background_paths,
            object_paths,
            class_to_idx,
            small_rotate_prob=small_rotate_prob,
            small_rotate_max_deg=small_rotate_max_deg,
            forced_object_entry=forced_object_entry,
        )
        if bg is None or not labels:
            continue
        if force_cls_idx is not None and not forced_labeled:
            continue
        break
    else:
        return False, set()

    img_name = f"image_{sample_idx}.jpg"
    label_name = f"image_{sample_idx}.txt"

    img_path = os.path.join(output_dir, "images", split_name, img_name)
    label_path = os.path.join(output_dir, "labels", split_name, label_name)

    if not cv2.imwrite(img_path, bg, imwrite_params):
        return False, set()

    with open(label_path, "w") as ff:
        lines = [f"{cls_idx} {' '.join(map(str, bbox))}\n" for cls_idx, bbox in labels]
        ff.writelines(lines)

    if debug_draw_labels and (debug_max_images <= 0 or sample_idx < debug_max_images):
        dbg = _draw_labels_on_image(bg, labels, class_names)
        cv2.imwrite(os.path.join(debug_dir, img_name), dbg, imwrite_params)

    if split_name == "train":
        return True, used_object_paths
    return True, set()


def generate_dataset(
    output_dir,
    target_paths,
    background_paths,
    object_paths,
    num_samples=100,
    train_ratio=0.8,
    max_workers=16,
    debug_draw_labels=False,
    debug_max_images=0,
    jpeg_quality=90,
    queue_factor=4,
    executor_mode="auto",
    small_rotate_prob=DEFAULT_SMALL_ROTATE_PROB,
    small_rotate_max_deg=DEFAULT_SMALL_ROTATE_MAX_DEG,
):
    class_names = sorted(set([obj[1] for obj in object_paths]))
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    debug_dir = None
    if debug_draw_labels:
        debug_dir = os.path.join(output_dir, "debug", "images")
        os.makedirs(debug_dir, exist_ok=True)

    jpeg_quality = int(np.clip(jpeg_quality, 60, 100))
    queue_factor = max(1, int(queue_factor))
    small_rotate_prob = float(np.clip(small_rotate_prob, 0.0, 1.0))
    small_rotate_max_deg = max(0.0, float(small_rotate_max_deg))
    imwrite_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    print(
        "旋转策略: 基础角度(0/90/180/270)"
        f" + 小角度扰动(prob={small_rotate_prob:.2f}, max=+-{small_rotate_max_deg:.1f}deg)"
    )

    # 先固定每个 sample 的 train/val 归属，尽量贴合给定比例
    train_target_count = int(round(num_samples * train_ratio))
    train_target_count = max(0, min(num_samples, train_target_count))
    split_plan = ["train"] * train_target_count + ["val"] * (num_samples - train_target_count)
    random.shuffle(split_plan)

    # 尽量保证 object_paths 中每个对象图至少在训练集出现一次
    train_indices = [idx for idx, split in enumerate(split_plan) if split == "train"]
    forced_object_by_sample_idx = {}
    shuffled_objects = list(object_paths)
    random.shuffle(shuffled_objects)
    coverable_count = min(len(shuffled_objects), len(train_indices))
    for k in range(coverable_count):
        forced_object_by_sample_idx[train_indices[k]] = shuffled_objects[k]

    if len(shuffled_objects) > len(train_indices):
        print(
            "提示: 训练集样本位少于对象图数量，无法覆盖全部对象图。"
            f"可覆盖 {coverable_count}/{len(shuffled_objects)}"
        )
    else:
        print(
            "训练覆盖计划: 将尝试让每张对象图至少在训练集出现一次，"
            f"目标覆盖 {coverable_count}/{len(shuffled_objects)}"
        )

    generated = 0
    train_unique_object_paths = set()
    submitted = 0
    finished = 0
    in_flight_limit = max_workers * queue_factor

    mode = str(executor_mode).lower().strip()
    if mode not in ("auto", "thread", "process"):
        raise ValueError("executor_mode 仅支持: auto/thread/process")

    if mode == "auto":
        # auto 下优先线程池，避免大量路径/参数在进程间反复序列化带来的开销。
        use_process_pool = False
    else:
        use_process_pool = (mode == "process")

    if use_process_pool and GPU_CONTEXT.get("enabled", False):
        print("并发模式: process 下自动关闭GPU算子以提升CPU多核利用率")
        GPU_CONTEXT["enabled"] = False

    executor_cls = ProcessPoolExecutor if use_process_pool else ThreadPoolExecutor
    print(f"并发模式: {'process' if use_process_pool else 'thread'} | workers={max_workers}")

    with executor_cls(max_workers=max_workers) as executor:
        futures = set()

        initial_count = min(num_samples, in_flight_limit)
        for _ in range(initial_count):
            sample_idx = submitted
            futures.add(
                executor.submit(
                    generate_and_save_sample,
                    sample_idx,
                    output_dir,
                    target_paths,
                    background_paths,
                    object_paths,
                    class_to_idx,
                    class_names,
                    split_plan[sample_idx],
                    imwrite_params,
                    debug_draw_labels,
                    debug_dir,
                    debug_max_images,
                    small_rotate_prob,
                    small_rotate_max_deg,
                    forced_object_by_sample_idx.get(sample_idx),
                )
            )
            submitted += 1

        with tqdm(total=num_samples, desc="生成样本") as pbar:
            while futures:
                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                for f in done:
                    finished += 1
                    pbar.update(1)

                    ok, train_hits = f.result()
                    if ok:
                        generated += 1
                        if train_hits:
                            train_unique_object_paths.update(train_hits)

                    if submitted < num_samples:
                        sample_idx = submitted
                        futures.add(
                            executor.submit(
                                generate_and_save_sample,
                                sample_idx,
                                output_dir,
                                target_paths,
                                background_paths,
                                object_paths,
                                class_to_idx,
                                class_names,
                                split_plan[sample_idx],
                                imwrite_params,
                                debug_draw_labels,
                                debug_dir,
                                debug_max_images,
                                small_rotate_prob,
                                small_rotate_max_deg,
                                forced_object_by_sample_idx.get(sample_idx),
                            )
                        )
                        submitted += 1

    print(f"任务完成: 已尝试 {finished} 次, 有效生成 {generated} 张")
    total_objects = len(object_paths)
    covered_train_objects = len(train_unique_object_paths)
    coverage_ratio = (covered_train_objects / total_objects) if total_objects > 0 else 0.0
    print(
        "训练集对象图覆盖: "
        f"{covered_train_objects}/{total_objects} "
        f"({coverage_ratio:.2%})"
    )
    generate_yaml_file(output_dir, class_names)
    print(f"完成: 生成 {generated} 个样本")


def generate_yaml_file(output_dir, class_names):
    yaml_data = {
        "train": os.path.join(output_dir, "images/train"),
        "val": os.path.join(output_dir, "images/val"),
        "nc": len(class_names),
        "names": class_names,
    }
    with open(os.path.join(output_dir, "data.yaml"), "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True)
    print(f"已生成 YAML 文件: {os.path.join(output_dir, 'data.yaml')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_root", type=str, default=DEFAULT_SAVE_ROOT)
    parser.add_argument("--generated_folder_name", type=str, default=DEFAULT_GENERATED_FOLDER_NAME)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target_dir", type=str, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--background_dir", type=str, default=DEFAULT_BACKGROUND_DIR)
    parser.add_argument("--object_dir", type=str, default=DEFAULT_OBJECT_DIR)
    parser.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--train_ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--max_workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--jpeg_quality", type=int, default=DEFAULT_JPEG_QUALITY)
    parser.add_argument("--queue_factor", type=int, default=DEFAULT_QUEUE_FACTOR)
    parser.add_argument(
        "--executor_mode",
        type=str,
        choices=["auto", "thread", "process"],
        default=DEFAULT_EXECUTOR_MODE,
        help="并发执行器模式：auto/thread/process",
    )
    parser.add_argument(
        "--use_gpu_optimize",
        type=str2bool,
        default=DEFAULT_USE_GPU_OPTIMIZE,
        help="是否启用GPU优化(true/false)：基于Torch CUDA加速关键算子",
    )
    parser.add_argument(
        "--gpu_device_id",
        type=int,
        default=DEFAULT_GPU_DEVICE_ID,
        help="CUDA设备编号（use_gpu_optimize=true 时生效）",
    )
    parser.add_argument(
        "--gpu_min_pixels",
        type=int,
        default=DEFAULT_GPU_MIN_PIXELS,
        help="GPU最小触发像素阈值，低于该值走CPU",
    )
    parser.add_argument(
        "--torch_gpu_blur",
        type=str2bool,
        default=DEFAULT_TORCH_GPU_BLUR,
        help="是否启用Torch GPU高斯模糊(true/false)",
    )
    parser.add_argument(
        "--debug_draw_labels",
        type=str2bool,
        default=DEFAULT_DEBUG_DRAW_LABELS,
        help="调试可视化开关(true/false)：是否按标签绘制框到 output_dir/debug/images",
    )
    parser.add_argument(
        "--debug_max_images",
        type=int,
        default=DEFAULT_DEBUG_MAX_IMAGES,
        help="调试图最多保存数量（<=0 表示不限制）",
    )
    parser.add_argument(
        "--small_rotate_prob",
        type=float,
        default=DEFAULT_SMALL_ROTATE_PROB,
        help="在0/90/180/270基础上叠加小角度随机旋转的比例，范围[0,1]",
    )
    parser.add_argument(
        "--small_rotate_max_deg",
        type=float,
        default=DEFAULT_SMALL_ROTATE_MAX_DEG,
        help="小幅随机旋转最大角度，实际范围为[-max,+max]（单位：度）",
    )
    parser.add_argument(
        "--target_edge_feather_radius",
        type=int,
        default=DEFAULT_TARGET_EDGE_FEATHER_RADIUS,
        help="目标贴图边缘羽化半径（像素，<=0 表示关闭）",
    )
    args = parser.parse_args()

    args.output_dir = resolve_output_dir(
        output_dir=args.output_dir,
        save_root=args.save_root,
        generated_folder_name=args.generated_folder_name,
    )

    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("train_ratio 必须在 (0,1) 区间")
    if not (0.0 <= args.small_rotate_prob <= 1.0):
        raise ValueError("small_rotate_prob 必须在 [0,1] 区间")
    if args.small_rotate_max_deg < 0:
        raise ValueError("small_rotate_max_deg 必须 >= 0")
    if args.target_edge_feather_radius < 0:
        raise ValueError("target_edge_feather_radius 必须 >= 0")

    DEFAULT_TARGET_EDGE_FEATHER_RADIUS = int(args.target_edge_feather_radius)

    print(f"输出目录: {args.output_dir}")
    print(f"目标边缘羽化半径: {DEFAULT_TARGET_EDGE_FEATHER_RADIUS}px")

    cv2.setNumThreads(0)
    init_gpu_context(
        use_gpu_optimize=args.use_gpu_optimize,
        gpu_device_id=args.gpu_device_id,
        gpu_min_pixels=args.gpu_min_pixels,
        torch_gpu_blur=args.torch_gpu_blur,
    )

    create_directories(args.output_dir)
    tar_paths, bg_paths, obj_paths = load_image_paths(args.target_dir, args.background_dir, args.object_dir)

    if not tar_paths:
        raise RuntimeError("target_dir 未找到有效图片")
    if not bg_paths:
        raise RuntimeError("background_dir 未找到有效图片")
    if not obj_paths:
        raise RuntimeError("object_dir 未找到有效图片")

    generate_dataset(
        output_dir=args.output_dir,
        target_paths=tar_paths,
        background_paths=bg_paths,
        object_paths=obj_paths,
        num_samples=args.num_samples,
        train_ratio=args.train_ratio,
        max_workers=max(1, args.max_workers),
        debug_draw_labels=args.debug_draw_labels,
        debug_max_images=args.debug_max_images,
        jpeg_quality=args.jpeg_quality,
        queue_factor=args.queue_factor,
        executor_mode=args.executor_mode,
        small_rotate_prob=args.small_rotate_prob,
        small_rotate_max_deg=args.small_rotate_max_deg,
    )
