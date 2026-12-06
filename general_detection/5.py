#!/usr/bin/env python3
"""General-purpose YOLO synthetic data augmentation script (v5).

Fixes all known engineering and geometric bugs from 1.py~4.py:
- Removes broken cv2.cuda.addWeighted alpha-blending; uses accurate ROI alpha blending
  with optional PyTorch CUDA acceleration for large images and automatic CPU fallback.
- Loads image paths on startup and caches decoded images per-worker via lru_cache
  instead of serializing full image arrays across worker processes.
- Supports both flat input_data/{image,label,background,classes.txt} (4.py) and
  per-class subdirs input_data/{background,label,<cls_name>/} (1-3.py).
- Performs exact affine bbox projection with canvas intersection clipping, visibility
  filtering, and pixel-based minimum box size checks (instead of hard 0.02 clamping).
- Uses deterministic split_plan for exact train/val ratios and forced training coverage
  so every foreground source image appears in the training set at least once.
- Replaces biased positive uint8 noise with zero-mean Gaussian noise, adds optional
  edge feathering, photometric/JPEG degradations, isolated debug visualization, and
  clean bounded ThreadPoolExecutor / ProcessPoolExecutor scheduling.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import lru_cache
import multiprocessing
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm
import yaml

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

GPU_CONTEXT = {
    "enabled": False,
    "device_id": 0,
    "min_pixels": 512 * 512,
    "device": "cpu",
}


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    text = str(v).strip().lower()
    if text in ("1", "true", "t", "yes", "y", "on"):
        return True
    if text in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected: true/false, 1/0, yes/no")


def init_gpu_context(use_gpu_optimize: bool, gpu_device_id: int = 0, gpu_min_pixels: int = 512 * 512) -> None:
    GPU_CONTEXT["enabled"] = False
    GPU_CONTEXT["device_id"] = int(gpu_device_id)
    GPU_CONTEXT["min_pixels"] = max(0, int(gpu_min_pixels))
    GPU_CONTEXT["device"] = "cpu"

    if not use_gpu_optimize or torch is None or not torch.cuda.is_available():
        return

    device_count = torch.cuda.device_count()
    if gpu_device_id < 0 or gpu_device_id >= device_count:
        print(f"警告: CUDA 设备编号 {gpu_device_id} 超出范围 [0, {device_count - 1}]，回退 CPU")
        return

    try:
        torch.cuda.set_device(gpu_device_id)
        GPU_CONTEXT["enabled"] = True
        GPU_CONTEXT["device"] = f"cuda:{gpu_device_id}"
        print(f"GPU加速已启用: cuda:{gpu_device_id} ({torch.cuda.get_device_name(gpu_device_id)})")
    except Exception as exc:
        print(f"警告: Torch CUDA 初始化失败 ({exc})，回退 CPU")


def _gpu_should_use(image: np.ndarray) -> bool:
    if not GPU_CONTEXT["enabled"] or torch is None:
        return False
    h, w = image.shape[:2]
    return (h * w) >= GPU_CONTEXT["min_pixels"]


def load_dataset_sources(
    root_dir: str,
    class_from_dir: bool = False,
) -> Tuple[List[str], List[Tuple[str, str, Optional[int]]], List[str]]:
    """Load background paths, foreground (image, label, optional_dir_cls_id) tuples, and class names.

    Compatible with both:
    1) Flat layout (4.py): root_dir/{background/, image/, label/, classes.txt}
    2) Class-subdir layout (1-3.py): root_dir/{background/, label/classes.txt, <class_name>/}
    """
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"输入目录不存在: {root_dir}")

    bg_dir = os.path.join(root_dir, "background")
    label_dir = os.path.join(root_dir, "label")
    for name, path in (("background", bg_dir), ("label", label_dir)):
        if not os.path.isdir(path):
            raise FileNotFoundError(f"必需的子目录 '{name}' 不存在于 {root_dir}")

    classes_candidates = [
        os.path.join(root_dir, "classes.txt"),
        os.path.join(label_dir, "classes.txt"),
    ]
    classes_txt_path = next((p for p in classes_candidates if os.path.isfile(p)), None)
    if classes_txt_path is None:
        raise FileNotFoundError(f"未找到 classes.txt（已检查 {classes_candidates[0]} 和 {classes_candidates[1]}）")

    with open(classes_txt_path, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]
    if not class_names:
        raise ValueError(f"classes.txt 为空: {classes_txt_path}")

    bg_paths = sorted(
        os.path.join(bg_dir, fn)
        for fn in os.listdir(bg_dir)
        if fn.lower().endswith(IMAGE_EXTS)
    )
    if not bg_paths:
        raise RuntimeError(f"背景目录中没有有效图片: {bg_dir}")

    items: List[Tuple[str, str, Optional[int]]] = []
    flat_image_dir = os.path.join(root_dir, "image")
    if os.path.isdir(flat_image_dir):
        for fn in sorted(os.listdir(flat_image_dir)):
            if not fn.lower().endswith(IMAGE_EXTS):
                continue
            img_path = os.path.join(flat_image_dir, fn)
            lbl_path = os.path.join(label_dir, os.path.splitext(fn)[0] + ".txt")
            if os.path.isfile(lbl_path):
                items.append((img_path, lbl_path, None))
            else:
                print(f"警告: 图片 {fn} 没有对应的标签文件 {lbl_path}")
    else:
        class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        for subdir in sorted(os.listdir(root_dir)):
            if subdir in ("background", "label"):
                continue
            subdir_path = os.path.join(root_dir, subdir)
            if not os.path.isdir(subdir_path):
                continue
            dir_cls_id = class_to_idx.get(subdir) if class_from_dir else None
            if class_from_dir and dir_cls_id is None:
                print(f"警告: 子目录 '{subdir}' 不在 classes.txt 中，将沿用标签文件中的 class_id")
            for fn in sorted(os.listdir(subdir_path)):
                if not fn.lower().endswith(IMAGE_EXTS):
                    continue
                img_path = os.path.join(subdir_path, fn)
                lbl_path = os.path.join(label_dir, os.path.splitext(fn)[0] + ".txt")
                if os.path.isfile(lbl_path):
                    items.append((img_path, lbl_path, dir_cls_id))
                else:
                    print(f"警告: 图片 {fn} 没有对应的标签文件 {lbl_path}")

    if not items:
        raise RuntimeError(f"未找到有效的前景图片与标签配对，请检查 {root_dir}")

    return bg_paths, items, class_names


@lru_cache(maxsize=2048)
def _read_image_cached(path: str, unchanged: bool) -> Optional[np.ndarray]:
    flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
    return cv2.imread(path, flag)


def load_image(path: str, unchanged: bool = False) -> Optional[np.ndarray]:
    img = _read_image_cached(path, unchanged)
    if img is None:
        return None
    return img.copy()


def ensure_bgra(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return image


def apply_motion_blur_bgr(image_bgr: np.ndarray, blur_length: int, blur_angle: float) -> np.ndarray:
    k = max(3, int(blur_length))
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.float32)
    center = k // 2
    angle_rad = np.deg2rad(blur_angle)
    dx = int(round(np.cos(angle_rad) * center))
    dy = int(round(np.sin(angle_rad) * center))
    cv2.line(kernel, (center - dx, center - dy), (center + dx, center + dy), 1.0, 1)
    kernel_sum = float(kernel.sum())
    if kernel_sum <= 0.0:
        kernel[center, center] = 1.0
        kernel_sum = 1.0
    kernel /= kernel_sum
    return cv2.filter2D(image_bgr, -1, kernel)


def apply_photometric_aug(image_bgr: np.ndarray) -> np.ndarray:
    """Mild photometric augmentation on foreground or background."""
    out = image_bgr.astype(np.float32)

    if random.random() < 0.5:
        contrast = random.uniform(0.85, 1.20)
        brightness = random.uniform(-18.0, 18.0)
        out = out * contrast + brightness

    out = np.clip(out, 0, 255).astype(np.uint8)

    if random.random() < 0.4:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-10, 10)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.80, 1.25), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.82, 1.18), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return out


def apply_zero_mean_gaussian_noise(image_bgr: np.ndarray, std_range: Tuple[float, float] = (3.0, 12.0)) -> np.ndarray:
    sigma = random.uniform(*std_range)
    if _gpu_should_use(image_bgr):
        try:
            t = torch.from_numpy(image_bgr).to(GPU_CONTEXT["device"], non_blocking=True).float()
            noisy = (t + torch.randn_like(t) * sigma).clamp(0.0, 255.0)
            return noisy.byte().cpu().numpy()
        except Exception:
            pass
    noise = np.random.normal(0.0, sigma, image_bgr.shape).astype(np.float32)
    return np.clip(image_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_jpeg_degradation(image_bgr: np.ndarray, quality_range: Tuple[int, int] = (50, 92)) -> np.ndarray:
    quality = random.randint(*quality_range)
    ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return image_bgr
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else image_bgr


def apply_edge_feather(bgra: np.ndarray, feather_radius: int) -> np.ndarray:
    if feather_radius <= 0:
        return bgra
    h, w = bgra.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    dist_to_edge = np.minimum.reduce([xx, yy, (w - 1) - xx, (h - 1) - yy])
    edge_alpha = np.clip((dist_to_edge + 1.0) / float(feather_radius), 0.0, 1.0)
    out = bgra.copy()
    out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * edge_alpha, 0, 255).astype(np.uint8)
    return out


def rotate_and_scale_bgra(
    image_bgra: np.ndarray,
    angle: float,
    scale: float,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    h, w = image_bgra.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    cos_v = abs(matrix[0, 0])
    sin_v = abs(matrix[0, 1])
    new_w = max(1, int(np.ceil((h * sin_v) + (w * cos_v))))
    new_h = max(1, int(np.ceil((h * cos_v) + (w * sin_v))))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        image_bgra,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return rotated, matrix, (new_w, new_h)


def blend_with_alpha(background_bgr: np.ndarray, foreground_bgra: np.ndarray, x: int, y: int) -> np.ndarray:
    fg = ensure_bgra(foreground_bgra)
    fg_h, fg_w = fg.shape[:2]
    bg_h, bg_w = background_bgr.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(bg_w, x + fg_w)
    y2 = min(bg_h, y + fg_h)
    if x1 >= x2 or y1 >= y2:
        return background_bgr

    fg_roi = fg[y1 - y : y2 - y, x1 - x : x2 - x]
    bg_roi = background_bgr[y1:y2, x1:x2]

    if _gpu_should_use(bg_roi):
        try:
            fg_t = torch.from_numpy(fg_roi[:, :, :3]).to(GPU_CONTEXT["device"], non_blocking=True).float()
            bg_t = torch.from_numpy(bg_roi).to(GPU_CONTEXT["device"], non_blocking=True).float()
            a_t = torch.from_numpy(fg_roi[:, :, 3:4]).to(GPU_CONTEXT["device"], non_blocking=True).float() / 255.0
            blended = (fg_t * a_t + bg_t * (1.0 - a_t)).clamp(0.0, 255.0)
            background_bgr[y1:y2, x1:x2] = blended.byte().cpu().numpy()
            return background_bgr
        except Exception:
            pass

    alpha = fg_roi[:, :, 3:4].astype(np.float32) / 255.0
    blended = fg_roi[:, :, :3].astype(np.float32) * alpha + bg_roi.astype(np.float32) * (1.0 - alpha)
    background_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return background_bgr


def parse_yolo_labels(label_path: str, num_classes: int, override_cls_id: Optional[int] = None) -> List[Tuple[int, Tuple[float, float, float, float]]]:
    parsed: List[Tuple[int, Tuple[float, float, float, float]]] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(float(parts[0])) if override_cls_id is None else int(override_cls_id)
                xc, yc, bw, bh = map(float, parts[1:])
            except ValueError:
                continue
            if cls_id < 0 or cls_id >= num_classes:
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                continue
            parsed.append((cls_id, (xc, yc, bw, bh)))
    return parsed


def transform_bbox_to_canvas(
    bbox: Tuple[float, float, float, float],
    orig_size: Tuple[int, int],
    transform_matrix: np.ndarray,
    place_offset: Tuple[int, int],
    canvas_size: Tuple[int, int],
    min_box_px: int = 4,
    min_visibility: float = 0.3,
) -> Optional[Tuple[float, float, float, float]]:
    """Project normalized bbox via affine matrix onto canvas and clip accurately."""
    orig_h, orig_w = orig_size
    bg_h, bg_w = canvas_size
    xc, yc, bw, bh = bbox

    abs_x = xc * orig_w
    abs_y = yc * orig_h
    abs_w = bw * orig_w
    abs_h = bh * orig_h

    x1 = abs_x - abs_w / 2.0
    y1 = abs_y - abs_h / 2.0
    x2 = abs_x + abs_w / 2.0
    y2 = abs_y + abs_h / 2.0

    corners = np.array(
        [
            [x1, y1, 1.0],
            [x2, y1, 1.0],
            [x2, y2, 1.0],
            [x1, y2, 1.0],
        ],
        dtype=np.float32,
    )
    transformed = corners @ transform_matrix.T
    ox, oy = place_offset
    tx1 = float(np.min(transformed[:, 0])) + ox
    ty1 = float(np.min(transformed[:, 1])) + oy
    tx2 = float(np.max(transformed[:, 0])) + ox
    ty2 = float(np.max(transformed[:, 1])) + oy

    unclipped_area = max(1e-6, (tx2 - tx1) * (ty2 - ty1))

    cx1 = max(0.0, min(float(bg_w), tx1))
    cy1 = max(0.0, min(float(bg_h), ty1))
    cx2 = max(0.0, min(float(bg_w), tx2))
    cy2 = max(0.0, min(float(bg_h), ty2))

    vis_w = cx2 - cx1
    vis_h = cy2 - cy1
    if vis_w < min_box_px or vis_h < min_box_px:
        return None
    if (vis_w * vis_h) / unclipped_area < min_visibility:
        return None

    return (
        ((cx1 + cx2) / 2.0) / bg_w,
        ((cy1 + cy2) / 2.0) / bg_h,
        vis_w / bg_w,
        vis_h / bg_h,
    )


def draw_yolo_labels(image: np.ndarray, labels: Sequence[Tuple[int, Tuple[float, float, float, float]]], class_names: Sequence[str]) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    for cls_id, (xc, yc, bw, bh) in labels:
        class_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"Class_{cls_id}"
        x = int(round(xc * w))
        y = int(round(yc * h))
        box_w = int(round(bw * w))
        box_h = int(round(bh * h))
        x1 = max(0, x - box_w // 2)
        y1 = max(0, y - box_h // 2)
        x2 = min(w - 1, x + box_w // 2)
        y2 = min(h - 1, y + box_h // 2)

        color = (0, 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(class_name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        tx = max(0, min(w - tw - 1, x1))
        ty = y1 - baseline - 5
        if ty - th < 0:
            ty = min(h - 1, y2 + th + baseline + 5)
        cv2.rectangle(out, (tx, max(0, ty - th - baseline)), (min(w - 1, tx + tw), min(h - 1, ty + baseline)), color, -1)
        cv2.putText(out, class_name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return out


def prepare_background(bg: np.ndarray, output_size: Optional[Tuple[int, int]]) -> np.ndarray:
    if output_size is None:
        return bg
    target_w, target_h = output_size
    h, w = bg.shape[:2]
    if h == target_h and w == target_w:
        return bg
    if h < target_h or w < target_w:
        scale = max(target_h / float(h), target_w / float(w))
        bg = cv2.resize(bg, (int(np.ceil(w * scale)), int(np.ceil(h * scale))), interpolation=cv2.INTER_LINEAR)
        h, w = bg.shape[:2]
    x = random.randint(0, max(0, w - target_w))
    y = random.randint(0, max(0, h - target_h))
    return bg[y : y + target_h, x : x + target_w].copy()


def rects_overlap(r1: Tuple[int, int, int, int], r2: Tuple[int, int, int, int]) -> bool:
    return not (r1[2] <= r2[0] or r1[0] >= r2[2] or r1[3] <= r2[1] or r1[1] >= r2[3])


def generate_single_sample(
    bg_paths: Sequence[str],
    items: Sequence[Tuple[str, str, Optional[int]]],
    class_names: Sequence[str],
    cfg: argparse.Namespace,
    forced_item: Optional[Tuple[str, str, Optional[int]]] = None,
) -> Tuple[Optional[np.ndarray], List[Tuple[int, Tuple[float, float, float, float]]], bool, set]:
    bg_raw = load_image(random.choice(bg_paths), unchanged=False)
    if bg_raw is None:
        return None, [], False, set()

    output_size = tuple(cfg.output_size) if cfg.output_size else None
    bg = prepare_background(bg_raw, output_size)
    bg_h, bg_w = bg.shape[:2]

    if random.random() < cfg.bg_block_prob:
        num_blocks = random.randint(4, 14)
        for _ in range(num_blocks):
            bw = random.randint(max(4, bg_w // 30), max(8, bg_w // 8))
            bh = random.randint(max(4, bg_h // 30), max(8, bg_h // 8))
            bx = random.randint(0, max(0, bg_w - bw))
            by = random.randint(0, max(0, bg_h - bh))
            color = [random.randint(0, 255) for _ in range(3)]
            cv2.rectangle(bg, (bx, by), (bx + bw, by + bh), color, thickness=-1)

    if random.random() < cfg.bg_noise_prob:
        bg = apply_zero_mean_gaussian_noise(bg, std_range=(3.0, 12.0))

    if random.random() < cfg.empty_bg_prob and forced_item is None:
        return bg, [], False, set()

    num_objects = random.randint(cfg.min_objects, min(cfg.max_objects, len(items)))
    placed_rects: List[Tuple[int, int, int, int]] = []
    output_labels: List[Tuple[int, Tuple[float, float, float, float]]] = []
    used_paths = set()
    forced_ok = False

    for obj_idx in range(num_objects):
        is_forced = forced_item is not None and obj_idx == 0
        img_path, lbl_path, override_cls_id = forced_item if is_forced else random.choice(items)

        raw_bboxes = parse_yolo_labels(lbl_path, len(class_names), override_cls_id=override_cls_id)
        if not raw_bboxes:
            continue

        fg = load_image(img_path, unchanged=True)
        if fg is None:
            continue
        fg = ensure_bgra(fg)
        orig_h, orig_w = fg.shape[:2]

        # Apply photometric & motion blur on RGB only so alpha mask stays crisp
        fg_bgr = fg[:, :, :3]
        fg_alpha = fg[:, :, 3]
        if cfg.photometric_aug and random.random() < 0.6:
            fg_bgr = apply_photometric_aug(fg_bgr)
        if random.random() < cfg.motion_blur_prob:
            fg_bgr = apply_motion_blur_bgr(
                fg_bgr,
                blur_length=random.randint(cfg.motion_blur_min, cfg.motion_blur_max),
                blur_angle=random.uniform(0.0, 180.0),
            )
        fg = np.dstack([fg_bgr, fg_alpha])

        if cfg.feather_radius > 0:
            fg = apply_edge_feather(fg, cfg.feather_radius)

        angle = random.uniform(cfg.angle_min, cfg.angle_max)
        scale = random.uniform(cfg.scale_min, cfg.scale_max)

        # Ensure rotated foreground fits inside background if border crop is disabled
        if not cfg.allow_border_crop:
            rad = np.deg2rad(angle)
            est_w = orig_w * abs(np.cos(rad)) + orig_h * abs(np.sin(rad))
            est_h = orig_w * abs(np.sin(rad)) + orig_h * abs(np.cos(rad))
            max_fit_scale = min(bg_w / max(1.0, est_w), bg_h / max(1.0, est_h)) * 0.95
            if max_fit_scale < cfg.scale_min:
                scale = max_fit_scale
            else:
                scale = min(scale, max_fit_scale)
            if scale <= 0.05:
                continue

        rotated_fg, matrix, (new_w, new_h) = rotate_and_scale_bgra(fg, angle, scale)
        if not cfg.allow_border_crop and (new_w > bg_w or new_h > bg_h):
            continue

        placed = False
        for _ in range(cfg.max_place_attempts):
            if cfg.allow_border_crop:
                x = random.randint(-new_w // 4, max(-new_w // 4, bg_w - (3 * new_w) // 4))
                y = random.randint(-new_h // 4, max(-new_h // 4, bg_h - (3 * new_h) // 4))
            else:
                x = random.randint(0, max(0, bg_w - new_w))
                y = random.randint(0, max(0, bg_h - new_h))

            candidate_rect = (max(0, x), max(0, y), min(bg_w, x + new_w), min(bg_h, y + new_h))
            if any(rects_overlap(candidate_rect, r) for r in placed_rects):
                continue

            mapped_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
            for cls_id, bbox in raw_bboxes:
                projected = transform_bbox_to_canvas(
                    bbox=bbox,
                    orig_size=(orig_h, orig_w),
                    transform_matrix=matrix,
                    place_offset=(x, y),
                    canvas_size=(bg_h, bg_w),
                    min_box_px=cfg.min_box_px,
                    min_visibility=cfg.min_visibility,
                )
                if projected is not None:
                    mapped_boxes.append((cls_id, projected))

            if not mapped_boxes:
                continue

            bg = blend_with_alpha(bg, rotated_fg, x, y)
            placed_rects.append(candidate_rect)
            output_labels.extend(mapped_boxes)
            used_paths.add(img_path)
            if is_forced:
                forced_ok = True
            placed = True
            break

        if not placed:
            continue

    if output_labels and random.random() < cfg.final_jpeg_prob:
        bg = apply_jpeg_degradation(bg, quality_range=(55, 92))

    return bg, output_labels, forced_ok, used_paths


def generate_and_save_sample(
    sample_idx: int,
    output_dir: str,
    bg_paths: Sequence[str],
    items: Sequence[Tuple[str, str, Optional[int]]],
    class_names: Sequence[str],
    split_name: str,
    cfg: argparse.Namespace,
    imwrite_params: List[int],
    forced_item: Optional[Tuple[str, str, Optional[int]]] = None,
) -> Tuple[bool, set]:
    bg = None
    labels: List[Tuple[int, Tuple[float, float, float, float]]] = []
    used_paths = set()

    for _ in range(max(1, cfg.max_retry)):
        bg, labels, forced_ok, used_paths = generate_single_sample(
            bg_paths=bg_paths,
            items=items,
            class_names=class_names,
            cfg=cfg,
            forced_item=forced_item,
        )
        if bg is None:
            continue
        if not labels and not (cfg.empty_bg_prob > 0.0 and forced_item is None):
            continue
        if forced_item is not None and not forced_ok:
            continue
        break
    else:
        return False, set()

    stem = f"aug_{sample_idx:06d}"
    img_path = os.path.join(output_dir, "images", split_name, stem + ".jpg")
    lbl_path = os.path.join(output_dir, "labels", split_name, stem + ".txt")

    if not cv2.imwrite(img_path, bg, imwrite_params):
        return False, set()

    with open(lbl_path, "w", encoding="utf-8") as f:
        for cls_id, (xc, yc, bw, bh) in labels:
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    if cfg.debug and (cfg.debug_max_images <= 0 or sample_idx < cfg.debug_max_images):
        dbg_img = draw_yolo_labels(bg, labels, class_names)
        dbg_path = os.path.join(output_dir, "debug", split_name, stem + ".jpg")
        cv2.imwrite(dbg_path, dbg_img, imwrite_params)

    return True, (used_paths if split_name == "train" else set())


def create_output_dirs(output_dir: str, debug: bool) -> None:
    for split in ("train", "val"):
        os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", split), exist_ok=True)
        if debug:
            os.makedirs(os.path.join(output_dir, "debug", split), exist_ok=True)


def write_metadata(output_dir: str, class_names: Sequence[str]) -> None:
    yaml_content = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": list(class_names),
    }
    with open(os.path.join(output_dir, "dataset.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_content, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    classes_path = os.path.join(output_dir, "labels", "classes.txt")
    with open(classes_path, "w", encoding="utf-8") as f:
        for name in class_names:
            f.write(f"{name}\n")


def run_generation(
    bg_paths: Sequence[str],
    items: Sequence[Tuple[str, str, Optional[int]]],
    class_names: Sequence[str],
    cfg: argparse.Namespace,
) -> None:
    create_output_dirs(cfg.output_dir, cfg.debug)
    imwrite_params = [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(cfg.jpeg_quality, 60, 100))]

    n_total = cfg.num_output_images
    n_train = max(0, min(n_total, int(round(n_total * cfg.train_ratio))))
    split_plan = ["train"] * n_train + ["val"] * (n_total - n_train)
    random.shuffle(split_plan)

    train_indices = [idx for idx, s in enumerate(split_plan) if s == "train"]
    shuffled_items = list(items)
    random.shuffle(shuffled_items)
    forced_by_idx: Dict[int, Tuple[str, str, Optional[int]]] = {}
    for k in range(min(len(shuffled_items), len(train_indices))):
        forced_by_idx[train_indices[k]] = shuffled_items[k]

    mode = cfg.executor_mode.lower().strip()
    if mode == "auto":
        use_process = not GPU_CONTEXT["enabled"]
    else:
        use_process = mode == "process"
    if use_process and GPU_CONTEXT["enabled"]:
        GPU_CONTEXT["enabled"] = False

    executor_cls = ProcessPoolExecutor if use_process else ThreadPoolExecutor
    max_workers = max(1, cfg.max_workers)
    in_flight_limit = max_workers * max(1, cfg.queue_factor)
    print(
        f"开始生成 {n_total} 张样本 | 并发: {'process' if use_process else 'thread'} "
        f"workers={max_workers} | 训练集覆盖计划: {len(forced_by_idx)}/{len(items)}"
    )

    generated = 0
    submitted = 0
    covered_train = set()

    with executor_cls(max_workers=max_workers) as executor:
        futures = set()
        while submitted < min(n_total, in_flight_limit):
            idx = submitted
            futures.add(
                executor.submit(
                    generate_and_save_sample,
                    idx,
                    cfg.output_dir,
                    bg_paths,
                    items,
                    class_names,
                    split_plan[idx],
                    cfg,
                    imwrite_params,
                    forced_by_idx.get(idx),
                )
            )
            submitted += 1

        with tqdm(total=n_total, desc="生成增强数据") as pbar:
            while futures:
                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                for fut in done:
                    pbar.update(1)
                    ok, hits = fut.result()
                    if ok:
                        generated += 1
                        covered_train.update(hits)
                    if submitted < n_total:
                        idx = submitted
                        futures.add(
                            executor.submit(
                                generate_and_save_sample,
                                idx,
                                cfg.output_dir,
                                bg_paths,
                                items,
                                class_names,
                                split_plan[idx],
                                cfg,
                                imwrite_params,
                                forced_by_idx.get(idx),
                            )
                        )
                        submitted += 1

    write_metadata(cfg.output_dir, class_names)
    coverage = len(covered_train) / max(1, len(items))
    print(f"数据集生成完成: 有效 {generated}/{n_total} 张 | 训练集原图覆盖 {len(covered_train)}/{len(items)} ({coverage:.2%})")
    print(f"YAML 配置: {os.path.join(cfg.output_dir, 'dataset.yaml')}")


def parse_args() -> argparse.Namespace:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="常规视觉目标检测数据增强工具 (v5)")
    parser.add_argument("--input_dir", type=str, default=os.path.join(current_dir, "input_data"))
    parser.add_argument("--output_dir", type=str, default=os.path.join(current_dir, "yolo_dataset"))
    parser.add_argument("--num_output_images", type=int, default=10000)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--output_size", nargs=2, type=int, metavar=("W", "H"), default=None, help="可选：裁剪/缩放到固定分辨率，例如 640 480")
    parser.add_argument("--min_objects", type=int, default=1)
    parser.add_argument("--max_objects", type=int, default=5)
    parser.add_argument("--scale_min", type=float, default=0.5)
    parser.add_argument("--scale_max", type=float, default=1.0)
    parser.add_argument("--angle_min", type=float, default=-5.0)
    parser.add_argument("--angle_max", type=float, default=5.0)
    parser.add_argument("--angle_range", nargs=2, type=float, metavar=("MIN", "MAX"), default=None)
    parser.add_argument("--class_from_dir", type=str2bool, default=False, help="分类目录模式下强制使用子目录名对应的类别ID")
    parser.add_argument("--allow_border_crop", type=str2bool, default=False, help="是否允许目标局部超出背景边缘并按可见区域截断bbox")
    parser.add_argument("--min_box_px", type=int, default=4)
    parser.add_argument("--min_visibility", type=float, default=0.3)
    parser.add_argument("--feather_radius", type=int, default=2, help="前景边缘羽化半径（像素，0表示关闭）")
    parser.add_argument("--photometric_aug", type=str2bool, default=True)
    parser.add_argument("--motion_blur_prob", type=float, default=0.3)
    parser.add_argument("--motion_blur_min", type=int, default=5)
    parser.add_argument("--motion_blur_max", type=int, default=13)
    parser.add_argument("--bg_block_prob", type=float, default=0.5)
    parser.add_argument("--bg_noise_prob", type=float, default=0.5)
    parser.add_argument("--final_jpeg_prob", type=float, default=0.25)
    parser.add_argument("--empty_bg_prob", type=float, default=0.0, help="纯背景负样本比例（0表示不生成纯负样本）")
    parser.add_argument("--max_place_attempts", type=int, default=50)
    parser.add_argument("--max_retry", type=int, default=5)
    parser.add_argument("--jpeg_quality", type=int, default=90)
    parser.add_argument("--max_workers", type=int, default=min(multiprocessing.cpu_count(), 16))
    parser.add_argument("--queue_factor", type=int, default=3)
    parser.add_argument("--executor_mode", type=str, choices=["auto", "thread", "process"], default="auto")
    parser.add_argument("--use_gpu_optimize", type=str2bool, default=True)
    parser.add_argument("--gpu_device_id", type=int, default=0)
    parser.add_argument("--gpu_min_pixels", type=int, default=512 * 512)
    parser.add_argument("--debug", action="store_true", help="将带标注框的可视化图单独保存到 output_dir/debug/")
    parser.add_argument("--debug_max_images", type=int, default=200, help="最多保存多少张调试图（<=0不限制）")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.angle_range is not None:
        args.angle_min, args.angle_max = args.angle_range
    if args.angle_min > args.angle_max:
        args.angle_min, args.angle_max = args.angle_max, args.angle_min
    if args.scale_min > args.scale_max:
        args.scale_min, args.scale_max = args.scale_max, args.scale_min
    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("--train_ratio 必须在 (0, 1) 之间")
    return args


def main() -> None:
    cfg = parse_args()
    if cfg.seed is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

    cv2.setNumThreads(0)
    init_gpu_context(cfg.use_gpu_optimize, cfg.gpu_device_id, cfg.gpu_min_pixels)

    bg_paths, items, class_names = load_dataset_sources(cfg.input_dir, class_from_dir=cfg.class_from_dir)
    print(f"加载完成: {len(bg_paths)} 张背景, {len(items)} 张带标注前景, {len(class_names)} 个类别 ({', '.join(class_names)})")
    run_generation(bg_paths, items, class_names, cfg)


if __name__ == "__main__":
    main()
