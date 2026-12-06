import argparse
import os
import random
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import lru_cache

import cv2
import numpy as np
import yaml
from PIL import Image, ImageEnhance
from tqdm import tqdm


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# =========================
# 默认配置
# =========================
DEFAULT_SAVE_ROOT = "."
DEFAULT_GENERATED_FOLDER_NAME = "dataset_test"
DEFAULT_OUTPUT_DIR = ""
DEFAULT_TARGET_DIR = "targets"
DEFAULT_BACKGROUND_DIR = "backgrounds"
DEFAULT_OBJECT_DIR = "objects"
DEFAULT_NUM_SAMPLES = 100
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_MAX_WORKERS = 20
DEFAULT_JPEG_QUALITY = 88
DEFAULT_QUEUE_FACTOR = 3
DEFAULT_EXECUTOR_MODE = "auto"

# Realscene 风格增强开关
DEFAULT_APPLY_GEOMETRIC_AUG = False
DEFAULT_APPLY_INK_REFLECTION = False

# Realscene 风格参数
DEFAULT_BASE_SIZE = (1280, 1280)
DEFAULT_REALSCENE_BG_CROP = (640, 480)
DEFAULT_NUM_TARGETS_PER_IMAGE = 8
DEFAULT_MIN_CROP_RATIO = 0.4
DEFAULT_MAX_CROP_RATIO = 0.9
DEFAULT_MIN_TARGET_RATIO = 0.2
DEFAULT_MAX_TARGET_RATIO = 0.6
DEFAULT_MAX_TARGET_FAILURE = 8
DEFAULT_MAX_OVERLAP_ATTEMPTS = 20
DEFAULT_TO_BORDER = 1e-6
DEFAULT_TARGET_SCALE_MIN = 0.6
DEFAULT_TARGET_SCALE_MAX = 1.1
DEFAULT_ROTATION_CHOICES = (0, 90, 180, 270)
# 中间贴图相对靶子的最长边缩放比例
DEFAULT_OBJECT_RELATIVE_SCALE_MIN = 0.10
DEFAULT_OBJECT_RELATIVE_SCALE_MAX = 0.18

DEFAULT_FINAL_GAUSSIAN_NOISE_PROB = 0.5
DEFAULT_FINAL_SALT_PEPPER_PROB = 0.3
DEFAULT_FINAL_POISSON_PROB = 0.3
DEFAULT_FINAL_INK_REFLECTION_PROB = 0.3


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


def create_directories(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "val"), exist_ok=True)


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


@lru_cache(maxsize=2048)
def _load_image_cached(path, unchanged=False):
    flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
    return cv2.imread(path, flag)


def load_image(path, unchanged=False):
    img = _load_image_cached(path, unchanged=unchanged)
    if img is None:
        print(f"警告: 无法加载图片 {path}")
        return None
    return img.copy()


def _ensure_bgra(image):
    if image.ndim != 3:
        return None
    if image.shape[2] == 4:
        return image.copy()
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return None


def crop_background(background):
    target_w, target_h = DEFAULT_REALSCENE_BG_CROP
    h, w = background.shape[:2]
    if h < target_h or w < target_w:
        scale = max(target_h / h, target_w / w)
        background = cv2.resize(background, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        h, w = background.shape[:2]
    x = random.randint(0, w - target_w)
    y = random.randint(0, h - target_h)
    return background[y:y + target_h, x:x + target_w]


def _bgr_to_rgb_pil(image):
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _rgb_pil_to_bgr(image):
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def apply_geometric_augmentation(base_image):
    if not DEFAULT_APPLY_GEOMETRIC_AUG:
        return base_image
    if random.random() >= 0.3:
        return base_image

    pil_image = _bgr_to_rgb_pil(base_image)
    w, h = pil_image.size
    distortion = 0.1

    dx1 = random.randint(0, int(w * distortion))
    dy1 = random.randint(0, int(h * distortion))
    dx2 = random.randint(0, int(w * distortion))
    dy2 = random.randint(0, int(h * distortion))
    dx3 = random.randint(0, int(w * distortion))
    dy3 = random.randint(0, int(h * distortion))
    dx4 = random.randint(0, int(w * distortion))
    dy4 = random.randint(0, int(h * distortion))

    pil_image = pil_image.transform(
        pil_image.size,
        Image.QUAD,
        [dx1, dy1, w - dx2, dy2, w - dx3, h - dy3, dx4, h - dy4],
        resample=Image.BICUBIC,
    )
    return _rgb_pil_to_bgr(pil_image)


def apply_cutout(image):
    out = image.copy()
    h, w = out.shape[:2]
    mask_size = random.randint(50, 100)
    num_masks = random.randint(1, 5)
    for _ in range(num_masks):
        if w <= mask_size or h <= mask_size:
            break
        x = random.randint(0, w - mask_size)
        y = random.randint(0, h - mask_size)
        out[y:y + mask_size, x:x + mask_size] = np.random.randint(0, 256, (mask_size, mask_size, 3), dtype=np.uint8)
    return out


def apply_base_augmentation(base_image):
    base = _bgr_to_rgb_pil(base_image).convert("RGB")

    if random.random() > 0.5:
        base = ImageEnhance.Brightness(base).enhance(random.uniform(0.6, 1.35))
    if random.random() > 0.5:
        base = ImageEnhance.Contrast(base).enhance(random.uniform(0.8, 1.2))
    if random.random() > 0.5:
        base = ImageEnhance.Color(base).enhance(random.uniform(0.5, 1.5))

    if DEFAULT_APPLY_GEOMETRIC_AUG:
        base = _bgr_to_rgb_pil(apply_geometric_augmentation(_rgb_pil_to_bgr(base)))

    if random.random() > 0.5:
        img_np = np.array(base).astype(np.float32) / 255.0
        img_hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        hsv_factor = np.random.uniform(-0.1, 0.1, 3)
        img_hsv = np.clip(img_hsv + hsv_factor, 0, 1).astype(np.float32)
        base = Image.fromarray((cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB) * 255).astype(np.uint8))

    if random.random() > 0.5:
        base = _bgr_to_rgb_pil(apply_cutout(_rgb_pil_to_bgr(base)))

    return _rgb_pil_to_bgr(base)


def apply_target_augmentation(target_image):
    target_bgra = _ensure_bgra(target_image)
    if target_bgra is None:
        return None, 0, False

    target = Image.fromarray(cv2.cvtColor(target_bgra, cv2.COLOR_BGRA2RGBA))

    scale = random.uniform(0.5, 1.0)
    new_size = (max(1, int(target.width * scale)), max(1, int(target.height * scale)))
    target = target.resize(new_size, Image.LANCZOS)

    angle = random.randint(-45, 45)
    target = target.rotate(angle, resample=Image.BICUBIC, expand=True)
    flipped = False
    if random.random() > 0.5:
        target = target.transpose(Image.FLIP_LEFT_RIGHT)
        flipped = True

    target = ImageEnhance.Brightness(target).enhance(random.uniform(0.7, 1.35))
    target = ImageEnhance.Contrast(target).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.25:
        target = ImageEnhance.Sharpness(target).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.35:
        target = ImageEnhance.Color(target).enhance(random.uniform(0.5, 1.5))

    return cv2.cvtColor(np.array(target), cv2.COLOR_RGBA2BGRA), angle, flipped


def apply_ink_reflection(img_np):
    if not DEFAULT_APPLY_INK_REFLECTION:
        return img_np

    h, w = img_np.shape[:2]
    reflection_mask = np.zeros((h, w), dtype=np.float32)

    center_x = random.randint(int(w * 0.2), int(w * 0.8))
    center_y = random.randint(int(h * 0.2), int(h * 0.8))
    radius_x = random.randint(10, 40)
    radius_y = random.randint(10, 40)
    angle = random.randint(0, 360)

    cv2.ellipse(reflection_mask, (center_x, center_y), (radius_x, radius_y), angle, 0, 360, 1.0, -1)
    reflection_mask = cv2.GaussianBlur(reflection_mask, (21, 21), 0)
    brightness_factor = random.uniform(0.5, 1.5)
    reflection_mask = np.clip(reflection_mask * brightness_factor, 0, 1)

    img_float = img_np.astype(np.float32) / 255.0
    img_float = np.clip(img_float + reflection_mask[..., None], 0, 1)
    return (img_float * 255).astype(np.uint8)


def apply_final_noise(img_np):
    if random.random() < DEFAULT_FINAL_GAUSSIAN_NOISE_PROB:
        mean = 0
        var = random.uniform(1, 10)
        sigma = var ** 0.5
        gauss = np.random.normal(mean, sigma, img_np.shape).astype(np.int16)
        img_np = np.clip(img_np.astype(np.int16) + gauss, 0, 255).astype(np.uint8)

    if random.random() < DEFAULT_FINAL_SALT_PEPPER_PROB:
        s_vs_p = 0.5
        amount = random.uniform(0.001, 0.005)
        out = np.copy(img_np)
        num_salt = int(np.ceil(amount * img_np.size * s_vs_p))
        coords = [np.random.randint(0, i - 1, num_salt) for i in img_np.shape]
        out[tuple(coords)] = 0
        num_pepper = int(np.ceil(amount * img_np.size * (1.0 - s_vs_p)))
        coords = [np.random.randint(0, i - 1, num_pepper) for i in img_np.shape]
        out[tuple(coords)] = 255
        img_np = out

    if random.random() < DEFAULT_FINAL_POISSON_PROB:
        img_float = img_np.astype(np.float32)
        noise = np.random.poisson(lam=img_float * 0.1)
        img_np = np.clip(img_float + noise, 0, 255).astype(np.uint8)

    if random.random() < DEFAULT_FINAL_INK_REFLECTION_PROB:
        img_np = apply_ink_reflection(img_np)

    return img_np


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
    alpha = src[:, :, 3:4].astype(np.float32) / 255.0
    blended = alpha * src[:, :, :3].astype(np.float32) + (1.0 - alpha) * background[y1:y2, x1:x2].astype(np.float32)
    background[y1:y2, x1:x2] = blended.astype(np.uint8)
    return background


def place_object_on_target_center(
    target_image,
    object_image,
    target_angle=0,
    target_flipped=False,
    relative_scale_min=DEFAULT_OBJECT_RELATIVE_SCALE_MIN,
    relative_scale_max=DEFAULT_OBJECT_RELATIVE_SCALE_MAX,
):
    target_bgra = _ensure_bgra(target_image)
    if target_bgra is None:
        return None, None

    obj_bgra = _ensure_bgra(object_image)
    if obj_bgra is None:
        return None, None

    if target_flipped:
        obj_bgra = cv2.flip(obj_bgra, 1)

    if target_angle != 0:
        obj_h0, obj_w0 = obj_bgra.shape[:2]
        rot_mat = cv2.getRotationMatrix2D((obj_w0 / 2.0, obj_h0 / 2.0), target_angle, 1.0)
        cos_val = abs(rot_mat[0, 0])
        sin_val = abs(rot_mat[0, 1])
        new_w = int(np.ceil(obj_h0 * sin_val + obj_w0 * cos_val))
        new_h = int(np.ceil(obj_h0 * cos_val + obj_w0 * sin_val))
        rot_mat[0, 2] += new_w / 2.0 - obj_w0 / 2.0
        rot_mat[1, 2] += new_h / 2.0 - obj_h0 / 2.0
        obj_bgra = cv2.warpAffine(
            obj_bgra,
            rot_mat,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

    tar_h, tar_w = target_bgra.shape[:2]

    target_short_side = min(tar_w, tar_h)
    relative_scale = random.uniform(relative_scale_min, relative_scale_max)
    desired_obj_long_side = max(1.0, target_short_side * relative_scale)
    obj_long_side = max(1, max(obj_bgra.shape[0], obj_bgra.shape[1]))
    scale_factor = desired_obj_long_side / float(obj_long_side)

    obj_scaled = cv2.resize(obj_bgra, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_LINEAR)
    obj_h, obj_w = obj_scaled.shape[:2]
    if obj_h <= 0 or obj_w <= 0:
        return None, None

    x = max(0, tar_w // 2 - obj_w // 2)
    y = max(0, tar_h // 2 - obj_h // 2)
    obj_w_clipped = min(obj_w, tar_w - x)
    obj_h_clipped = min(obj_h, tar_h - y)
    if obj_w_clipped <= 0 or obj_h_clipped <= 0:
        return None, None
    obj_scaled = obj_scaled[:obj_h_clipped, :obj_w_clipped]

    target_out = target_bgra.copy()
    alpha = obj_scaled[:, :, 3:4].astype(np.float32) / 255.0
    target_patch = target_out[y:y + obj_h_clipped, x:x + obj_w_clipped].astype(np.float32)
    blended = alpha * obj_scaled[:, :, :4].astype(np.float32) + (1.0 - alpha) * target_patch
    target_out[y:y + obj_h_clipped, x:x + obj_w_clipped] = blended.astype(np.uint8)

    bbox_x = x + obj_w_clipped / 2
    bbox_y = y + obj_h_clipped / 2
    return target_out, (bbox_x, bbox_y, obj_w_clipped, obj_h_clipped)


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
    tar_bgra = _ensure_bgra(target_with_obj)
    if tar_bgra is None:
        return None

    tar_scaled = cv2.resize(tar_bgra, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    tar_scaled_h, tar_scaled_w = tar_scaled.shape[:2]

    angle_rad = np.radians(rotation)
    cos_val, sin_val = abs(np.cos(angle_rad)), abs(np.sin(angle_rad))
    max_w = int(np.ceil(tar_scaled_w * cos_val + tar_scaled_h * sin_val))
    max_h = int(np.ceil(tar_scaled_w * sin_val + tar_scaled_h * cos_val))

    expanded_tar = np.zeros((max_h, max_w, 4), dtype=np.uint8)
    y1 = max(0, (max_h - tar_scaled_h) // 2)
    x1 = max(0, (max_w - tar_scaled_w) // 2)
    y2 = min(max_h, y1 + tar_scaled_h)
    x2 = min(max_w, x1 + tar_scaled_w)
    expanded_tar[y1:y2, x1:x2] = tar_scaled[: y2 - y1, : x2 - x1]

    rot_mat = cv2.getRotationMatrix2D((max_w // 2, max_h // 2), rotation, 1.0)
    tar_rotated = cv2.warpAffine(
        expanded_tar,
        rot_mat,
        (max_w, max_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    bg_h, bg_w = background.shape[:2]
    x_offset, y_offset = 0, 0
    for _ in range(DEFAULT_MAX_OVERLAP_ATTEMPTS):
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
    forced_object_entry=None,
):
    bg_path = random.choice(background_paths)
    bg = load_image(bg_path)
    if bg is None:
        return None, None, False, set()

    bg = crop_background(bg)
    bg = apply_base_augmentation(bg)

    placed_rects = []
    labels = []
    forced_labeled = False
    used_object_paths = set()
    bg_h, bg_w = bg.shape[:2]

    for idx in range(random.randint(1, DEFAULT_NUM_TARGETS_PER_IMAGE)):
        tar_path = random.choice(target_paths)
        tar = load_image(tar_path)
        if tar is None:
            continue

        use_forced = forced_object_entry is not None and idx == 0
        if use_forced:
            obj_path, obj_cls = forced_object_entry
        else:
            obj_path, obj_cls = random.choice(object_paths)

        obj = load_image(obj_path)
        if obj is None:
            continue

        cls_idx = class_to_idx[obj_cls]
        tar, target_angle, target_flipped = apply_target_augmentation(tar)
        if tar is None:
            continue
        tar_with_obj, tar_bbox = place_object_on_target_center(
            tar,
            obj,
            target_angle=target_angle,
            target_flipped=target_flipped,
        )
        if tar_with_obj is None:
            continue

        current_width, current_height = tar_with_obj.shape[1], tar_with_obj.shape[0]
        min_dim = min(current_width, current_height)
        max_safe_scale = min(bg_w / float(current_width), bg_h / float(current_height))

        min_scale = (DEFAULT_MIN_TARGET_RATIO * min(DEFAULT_BASE_SIZE)) / max(1, min_dim)
        max_scale = min((DEFAULT_MAX_TARGET_RATIO * min(DEFAULT_BASE_SIZE)) / max(1, min_dim), max_safe_scale)
        if max_scale < min_scale:
            continue

        scale = random.uniform(min_scale, max_scale)
        rotation = random.choice(DEFAULT_ROTATION_CHOICES)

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

    if labels:
        bg = apply_final_noise(bg)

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
    forced_object_entry=None,
    max_generate_retry=5,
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

    with open(label_path, "w", encoding="utf-8") as ff:
        for cls_idx, bbox in labels:
            ff.write(f"{cls_idx} {' '.join(map(str, bbox))}\n")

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
):
    class_names = sorted(set(obj[1] for obj in object_paths))
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    debug_dir = None
    if debug_draw_labels:
        debug_dir = os.path.join(output_dir, "debug", "images")
        os.makedirs(debug_dir, exist_ok=True)

    jpeg_quality = int(np.clip(jpeg_quality, 60, 100))
    queue_factor = max(1, int(queue_factor))
    imwrite_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    train_target_count = int(round(num_samples * train_ratio))
    train_target_count = max(0, min(num_samples, train_target_count))
    split_plan = ["train"] * train_target_count + ["val"] * (num_samples - train_target_count)
    random.shuffle(split_plan)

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

    use_process_pool = mode == "process"
    if mode == "auto":
        use_process_pool = False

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
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True)
    print(f"已生成 YAML 文件: {yaml_path}")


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
        "--apply_geometric_aug",
        type=str2bool,
        default=DEFAULT_APPLY_GEOMETRIC_AUG,
        help="是否启用几何增强(true/false)",
    )
    parser.add_argument(
        "--apply_ink_reflection",
        type=str2bool,
        default=DEFAULT_APPLY_INK_REFLECTION,
        help="是否启用油墨反光(true/false)",
    )
    parser.add_argument(
        "--debug_draw_labels",
        type=str2bool,
        default=False,
        help="是否将标签画到调试图上",
    )
    parser.add_argument(
        "--debug_max_images",
        type=int,
        default=0,
        help="调试图最多保存数量（<=0 表示不限制）",
    )
    args = parser.parse_args()

    DEFAULT_APPLY_GEOMETRIC_AUG = args.apply_geometric_aug
    DEFAULT_APPLY_INK_REFLECTION = args.apply_ink_reflection

    args.output_dir = resolve_output_dir(
        output_dir=args.output_dir,
        save_root=args.save_root,
        generated_folder_name=args.generated_folder_name,
    )

    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("train_ratio 必须在 (0,1) 区间")

    print(f"输出目录: {args.output_dir}")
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
    )