#!/usr/bin/env python3
import argparse
import copy
import json
import os
import random
from dataclasses import dataclass

import cv2
import numpy as np
import yaml


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IMAGE_DIR_CANDIDATES = ("images", "image", "imgs", "img")
LABEL_DIR_CANDIDATES = ("labels", "label", "annotations", "ann")


@dataclass
class PatchStats:
    mean_luma: float
    std_luma: float
    lap_var: float
    noise_std: float
    blockiness: float
    mean_h: float
    mean_s: float
    mean_v: float
    illum_std: float


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def odd_int(v):
    iv = int(round(v))
    if iv % 2 == 0:
        iv += 1
    return max(3, iv)


def parse_args():
    parser = argparse.ArgumentParser(description="根据现场标注图自动标定增强参数")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "single", "compare"], help="single=仅统计一个域；compare=真实域与合成域对齐；auto=按参数自动判断")
    parser.add_argument("--dataset_root", type=str, default=".", help="数据根目录（建议结构: dataset_root/{images|image} + {labels|label}）")
    parser.add_argument("--images_dir", type=str, default="", help="显式指定 images 目录（可选）")
    parser.add_argument("--labels_dir", type=str, default="", help="显式指定 labels 目录（可选，支持 YOLO txt；类别字段可忽略）")
    parser.add_argument("--real_dataset_root", type=str, default="", help="真实场景根目录（compare 模式，内部需有图像子目录和标签子目录）")
    parser.add_argument("--real_images_dir", type=str, default="", help="真实场景 images 目录（可选，覆盖自动识别）")
    parser.add_argument("--real_labels_dir", type=str, default="", help="真实场景 labels 目录（可选，覆盖自动识别）")
    parser.add_argument("--synthetic_dataset_root", type=str, default="", help="合成数据根目录（compare 模式，内部需有图像子目录和标签子目录）")
    parser.add_argument("--synthetic_images_dir", type=str, default="", help="合成数据 images 目录（可选，覆盖自动识别）")
    parser.add_argument("--synthetic_labels_dir", type=str, default="", help="合成数据 labels 目录（可选，覆盖自动识别）")
    parser.add_argument("--max_samples", type=int, default=3000, help="最多统计多少个标注框")
    parser.add_argument("--min_box", type=int, default=24, help="最小框边长，小于该值跳过")
    parser.add_argument("--expand", type=float, default=0.05, help="裁剪框外扩比例")
    parser.add_argument("--align_strength", type=float, default=1.0, help="域对齐强度，0=不调整，1=完全按差异调整")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_yaml", type=str, default="aug_profile.auto.yaml", help="输出增强配置 YAML")
    parser.add_argument("--out_report", type=str, default="aug_profile.auto_report.json", help="输出统计报告 JSON")
    return parser.parse_args()


def resolve_dirs(dataset_root, images_dir, labels_dir):
    root = os.path.abspath(dataset_root)

    if images_dir:
        images_dir = os.path.abspath(images_dir)
    else:
        images_dir = ""
        for name in IMAGE_DIR_CANDIDATES:
            cand = os.path.join(root, name)
            if os.path.isdir(cand):
                images_dir = cand
                break
        if not images_dir:
            images_dir = os.path.join(root, "images")

    if labels_dir:
        labels_dir = os.path.abspath(labels_dir)
    else:
        labels_dir = ""
        for name in LABEL_DIR_CANDIDATES:
            cand = os.path.join(root, name)
            if os.path.isdir(cand):
                labels_dir = cand
                break
        if not labels_dir:
            labels_dir = os.path.join(root, "labels")

    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            f"images 目录不存在: {images_dir}。请在根目录下放置 {IMAGE_DIR_CANDIDATES} 之一，"
            "或通过 --images_dir 显式指定。"
        )
    if not os.path.isdir(labels_dir):
        raise FileNotFoundError(
            f"labels 目录不存在: {labels_dir}。请在根目录下放置 {LABEL_DIR_CANDIDATES} 之一，"
            "或通过 --labels_dir 显式指定。"
        )
    return images_dir, labels_dir


def is_number(x):
    return isinstance(x, (int, float, np.integer, np.floating))


def blend_value(src, dst, strength):
    t = float(clamp(strength, 0.0, 1.0))
    if is_number(src) and is_number(dst):
        return float(src) + (float(dst) - float(src)) * t
    if isinstance(src, list) and isinstance(dst, list) and len(src) == len(dst):
        if all(is_number(a) and is_number(b) for a, b in zip(src, dst)):
            return [blend_value(a, b, t) for a, b in zip(src, dst)]
    return copy.deepcopy(dst if t >= 0.5 else src)


def coerce_numeric(v, as_int=False):
    if isinstance(v, list):
        out = [coerce_numeric(x, as_int=as_int) for x in v]
        return out
    if as_int:
        return int(round(float(v)))
    return float(v)


def sanitize_augmentation(aug):
    int_ranges = {
        "brightness_range",
        "motion_blur_kernel_range",
        "hsv_h_change",
        "hsv_s_change",
        "hsv_v_change",
        "blur_kernel_choices",
        "shadow_num_range",
        "cutout_num_holes_range",
        "jpeg_artifact_quality_range",
        "aug_num_min",
        "aug_num_max",
    }

    out = copy.deepcopy(aug)
    for k, v in list(out.items()):
        if k in int_ranges:
            out[k] = coerce_numeric(v, as_int=True)
        elif isinstance(v, list) and all(is_number(x) for x in v):
            out[k] = [float(x) for x in v]
        elif is_number(v):
            out[k] = float(v)

    if "brightness_range" in out and isinstance(out["brightness_range"], list) and len(out["brightness_range"]) == 2:
        lo, hi = out["brightness_range"]
        out["brightness_range"] = [int(clamp(min(lo, hi), -80, 0)), int(clamp(max(lo, hi), 0, 80))]

    if "contrast_range" in out and len(out["contrast_range"]) == 2:
        lo, hi = out["contrast_range"]
        lo = clamp(min(lo, hi), 0.5, 1.5)
        hi = clamp(max(lo, hi), 0.6, 1.8)
        out["contrast_range"] = [round(lo, 3), round(hi, 3)]

    if "noise_factor_range" in out and len(out["noise_factor_range"]) == 2:
        lo, hi = out["noise_factor_range"]
        lo = clamp(min(lo, hi), 0.001, 0.2)
        hi = clamp(max(lo + 0.005, hi), lo + 0.005, 0.25)
        out["noise_factor_range"] = [round(lo, 3), round(hi, 3)]

    if "motion_blur_kernel_range" in out and len(out["motion_blur_kernel_range"]) == 2:
        lo, hi = out["motion_blur_kernel_range"]
        lo = odd_int(clamp(lo, 3, 25))
        hi = odd_int(clamp(max(lo, hi), lo, 31))
        out["motion_blur_kernel_range"] = [lo, hi]

    if "blur_kernel_choices" in out:
        ks = sorted({odd_int(clamp(k, 3, 21)) for k in out["blur_kernel_choices"]})
        out["blur_kernel_choices"] = ks if ks else [3, 5, 7]

    if "gamma_range" in out and len(out["gamma_range"]) == 2:
        lo, hi = out["gamma_range"]
        lo = clamp(min(lo, hi), 0.5, 1.5)
        hi = clamp(max(lo, hi), 0.6, 1.8)
        out["gamma_range"] = [round(lo, 3), round(hi, 3)]

    if "shadow_shade_range" in out and len(out["shadow_shade_range"]) == 2:
        lo, hi = out["shadow_shade_range"]
        lo = clamp(min(lo, hi), 0.4, 0.95)
        hi = clamp(max(lo, hi), lo + 0.05, 1.0)
        out["shadow_shade_range"] = [round(lo, 3), round(hi, 3)]

    if "jpeg_artifact_quality_range" in out and len(out["jpeg_artifact_quality_range"]) == 2:
        lo, hi = out["jpeg_artifact_quality_range"]
        lo = int(clamp(min(lo, hi), 25, 95))
        hi = int(clamp(max(lo + 5, hi), lo + 5, 98))
        out["jpeg_artifact_quality_range"] = [lo, hi]

    if "final_gaussian_noise_range" in out and len(out["final_gaussian_noise_range"]) == 2:
        lo, hi = out["final_gaussian_noise_range"]
        lo = clamp(min(lo, hi), 0.001, 0.15)
        hi = clamp(max(lo + 0.003, hi), lo + 0.003, 0.2)
        out["final_gaussian_noise_range"] = [round(lo, 3), round(hi, 3)]

    if "aug_num_min" in out and "aug_num_max" in out:
        out["aug_num_min"] = int(clamp(out["aug_num_min"], 1, 8))
        out["aug_num_max"] = int(clamp(max(out["aug_num_min"], out["aug_num_max"]), out["aug_num_min"], 10))

    for k in ["aug_extra_prob", "final_sharpen_prob", "final_gaussian_noise_prob"]:
        if k in out:
            out[k] = round(clamp(out[k], 0.0, 1.0), 3)

    return out


def list_label_files(labels_dir):
    out = []
    for base, _, files in os.walk(labels_dir):
        for fn in files:
            if fn.lower().endswith(".txt"):
                out.append(os.path.join(base, fn))
    return out


def find_image_for_label(label_path, labels_dir, images_dir):
    rel = os.path.relpath(label_path, labels_dir)
    stem = os.path.splitext(rel)[0]
    for ext in IMAGE_EXTS:
        cand = os.path.join(images_dir, stem + ext)
        if os.path.exists(cand):
            return cand
    return None


def _is_float_token(s):
    try:
        float(s)
        return True
    except Exception:
        return False


def load_yolo_boxes(label_path):
    """
    只解析框坐标，不依赖类别字段。
    支持如下常见格式：
    1) class xc yc w h
    2) class_name xc yc w h
    3) xc yc w h
    """
    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 4:
                continue

            xc = yc = bw = bh = None

            # 情形 A: 前 4 列就是坐标
            if len(parts) >= 4 and all(_is_float_token(x) for x in parts[:4]):
                xc, yc, bw, bh = map(float, parts[:4])
            # 情形 B: 忽略第一列（类别 id 或类别名），后 4 列为坐标
            elif len(parts) >= 5 and all(_is_float_token(x) for x in parts[1:5]):
                xc, yc, bw, bh = map(float, parts[1:5])
            else:
                # 兜底：从该行提取前 4 个可解析浮点数作为坐标
                nums = [float(x) for x in parts if _is_float_token(x)]
                if len(nums) >= 4:
                    xc, yc, bw, bh = nums[:4]

            if xc is None:
                continue

            if not (np.isfinite(xc) and np.isfinite(yc) and np.isfinite(bw) and np.isfinite(bh)):
                continue

            boxes.append((xc, yc, bw, bh))
    return boxes


def extract_patch(img, box, expand=0.05, min_box=24):
    h, w = img.shape[:2]
    xc, yc, bw, bh = box

    x1 = (xc - bw / 2.0) * w
    y1 = (yc - bh / 2.0) * h
    x2 = (xc + bw / 2.0) * w
    y2 = (yc + bh / 2.0) * h

    bx = x2 - x1
    by = y2 - y1
    if bx < min_box or by < min_box:
        return None

    ex = bx * expand
    ey = by * expand
    x1 = int(clamp(np.floor(x1 - ex), 0, w - 1))
    y1 = int(clamp(np.floor(y1 - ey), 0, h - 1))
    x2 = int(clamp(np.ceil(x2 + ex), 1, w))
    y2 = int(clamp(np.ceil(y2 + ey), 1, h))
    if x2 <= x1 or y2 <= y1:
        return None
    patch = img[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    return patch


def calc_blockiness(gray):
    g = gray.astype(np.float32)
    if g.shape[0] < 16 or g.shape[1] < 16:
        return 1.0

    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))

    all_x = float(dx.mean() + 1e-6)
    all_y = float(dy.mean() + 1e-6)

    bx = float(dx[:, 7::8].mean()) if dx.shape[1] > 8 else all_x
    by = float(dy[7::8, :].mean()) if dy.shape[0] > 8 else all_y
    return 0.5 * (bx / all_x + by / all_y)


def calc_patch_stats(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    mean_luma = float(gray_f.mean() / 255.0)
    std_luma = float(gray_f.std() / 255.0)

    lap = cv2.Laplacian(gray_f, cv2.CV_32F)
    lap_var = float(lap.var())

    smooth = cv2.GaussianBlur(gray_f, (3, 3), 0)
    noise_std = float((gray_f - smooth).std() / 255.0)

    blockiness = float(calc_blockiness(gray))

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    mean_h = float(hsv[:, :, 0].mean() / 179.0)
    mean_s = float(hsv[:, :, 1].mean() / 255.0)
    mean_v = float(hsv[:, :, 2].mean() / 255.0)

    k = odd_int(min(gray.shape[0], gray.shape[1]) / 8.0)
    illum = cv2.GaussianBlur(gray_f, (k, k), 0)
    ratio = (gray_f + 1.0) / (illum + 1.0)
    illum_std = float(ratio.std())

    return PatchStats(
        mean_luma=mean_luma,
        std_luma=std_luma,
        lap_var=lap_var,
        noise_std=noise_std,
        blockiness=blockiness,
        mean_h=mean_h,
        mean_s=mean_s,
        mean_v=mean_v,
        illum_std=illum_std,
    )


def pctl(arr, q):
    if len(arr) == 0:
        return 0.0
    return float(np.percentile(np.asarray(arr, dtype=np.float32), q))


def summarize_stats(stats_list):
    mean_l = [s.mean_luma for s in stats_list]
    std_l = [s.std_luma for s in stats_list]
    lap_v = [s.lap_var for s in stats_list]
    noise_v = [s.noise_std for s in stats_list]
    block_v = [s.blockiness for s in stats_list]
    illum_v = [s.illum_std for s in stats_list]
    h_v = [s.mean_h for s in stats_list]
    s_v = [s.mean_s for s in stats_list]
    v_v = [s.mean_v for s in stats_list]
    return {
        "num_patches": len(stats_list),
        "mean_luma_p05_p50_p95": [round(pctl(mean_l, 5), 4), round(pctl(mean_l, 50), 4), round(pctl(mean_l, 95), 4)],
        "std_luma_p50": round(pctl(std_l, 50), 4),
        "noise_std_p50_p95": [round(pctl(noise_v, 50), 4), round(pctl(noise_v, 95), 4)],
        "lap_var_p25_p50": [round(pctl(lap_v, 25), 2), round(pctl(lap_v, 50), 2)],
        "blockiness_p90": round(pctl(block_v, 90), 4),
        "illum_std_p90": round(pctl(illum_v, 90), 4),
        "hsv_std": [
            round(float(np.std(np.asarray(h_v, dtype=np.float32))), 4),
            round(float(np.std(np.asarray(s_v, dtype=np.float32))), 4),
            round(float(np.std(np.asarray(v_v, dtype=np.float32))), 4),
        ],
    }


def recommend_profile(stats_list):
    mean_l = [s.mean_luma for s in stats_list]
    lap_v = [s.lap_var for s in stats_list]
    noise_v = [s.noise_std for s in stats_list]
    block_v = [s.blockiness for s in stats_list]
    h_v = [s.mean_h for s in stats_list]
    s_v = [s.mean_s for s in stats_list]
    v_v = [s.mean_v for s in stats_list]
    illum_v = [s.illum_std for s in stats_list]

    m5, m50, m95 = pctl(mean_l, 5), pctl(mean_l, 50), pctl(mean_l, 95)
    n50, n95 = pctl(noise_v, 50), pctl(noise_v, 95)
    l25, l50 = pctl(lap_v, 25), pctl(lap_v, 50)
    b90 = pctl(block_v, 90)
    sh90 = pctl(illum_v, 90)

    low_b = int(round(clamp((m5 - m50) * 255.0 * 1.6, -60, -6)))
    high_b = int(round(clamp((m95 - m50) * 255.0 * 1.6, 6, 60)))

    dyn = float(clamp(pctl(mean_l, 90) - pctl(mean_l, 10), 0.05, 0.45))
    c_span = float(clamp(0.12 + dyn * 0.7, 0.12, 0.42))
    contrast_range = [round(1.0 - c_span, 2), round(1.0 + c_span, 2)]

    noise_low = round(clamp(n50 * 0.75, 0.003, 0.15), 3)
    noise_high = round(clamp(max(noise_low + 0.008, n95 * 1.35), 0.01, 0.2), 3)

    if l50 < 45:
        blur_k = [3, 5, 7, 9, 11]
        motion_kr = [3, 13]
    elif l50 < 120:
        blur_k = [3, 5, 7, 9]
        motion_kr = [3, 11]
    else:
        blur_k = [3, 5, 7]
        motion_kr = [3, 9]

    hsv_h_change = int(round(clamp(np.std(h_v) * 180.0 * 2.2, 6, 35)))
    hsv_s_change = int(round(clamp(np.std(s_v) * 100.0 * 2.8, 12, 60)))
    hsv_v_change = int(round(clamp(np.std(v_v) * 100.0 * 2.8, 10, 50)))

    gamma_span = float(clamp(0.1 + dyn * 0.5, 0.1, 0.35))
    gamma_range = [round(1.0 - gamma_span, 2), round(1.0 + gamma_span, 2)]

    shade_low = round(clamp(0.9 - sh90 * 0.7, 0.55, 0.9), 2)
    shade_high = round(clamp(shade_low + 0.2, 0.72, 0.98), 2)
    shadow_num = [1, 3] if sh90 > 0.28 else [1, 2]

    q_low = int(round(clamp(95 - (b90 - 1.0) * 36.0, 45, 90)))
    q_high = int(clamp(max(q_low + 10, 90), 70, 95))

    hard_flags = 0
    for s in stats_list:
        if s.mean_luma < 0.25 or s.noise_std > 0.06 or s.lap_var < 35 or s.blockiness > 1.3:
            hard_flags += 1
    hard_ratio = hard_flags / max(1, len(stats_list))

    aug_extra_prob = round(clamp(0.20 + hard_ratio * 0.65, 0.2, 0.65), 2)
    aug_num_max = 6 if hard_ratio >= 0.18 else 5

    final_sharpen_prob = round(clamp(0.75 - max(0.0, (70.0 - l25) / 180.0), 0.25, 0.8), 2)
    final_noise_prob = round(clamp(0.25 + n50 * 8.0, 0.2, 0.85), 2)
    final_noise_low = round(clamp(noise_low * 0.8, 0.003, 0.12), 3)
    final_noise_high = round(clamp(noise_high * 1.05, final_noise_low + 0.006, 0.18), 3)

    profile = {
        "augmentation": {
            "aug_num_min": 2,
            "aug_num_max": aug_num_max,
            "aug_extra_prob": aug_extra_prob,
            "brightness_range": [low_b, high_b],
            "contrast_range": contrast_range,
            "noise_factor_range": [noise_low, noise_high],
            "motion_blur_kernel_range": motion_kr,
            "hsv_h_change": hsv_h_change,
            "hsv_s_change": hsv_s_change,
            "hsv_v_change": hsv_v_change,
            "blur_kernel_choices": blur_k,
            "gamma_range": gamma_range,
            "shadow_num_range": shadow_num,
            "shadow_shade_range": [shade_low, shade_high],
            "cutout_num_holes_range": [1, 4],
            "cutout_hole_ratio_range": [0.05, 0.2],
            "jpeg_artifact_quality_range": [q_low, q_high],
            "final_sharpen_prob": final_sharpen_prob,
            "sharpen_amount_range": [0.7, 1.0],
            "sharpen_sigma_range": [0.8, 1.2],
            "final_gaussian_noise_prob": final_noise_prob,
            "final_gaussian_noise_range": [final_noise_low, final_noise_high],
        },
        "strategy": {
            "hard_case_ratio": round(hard_ratio, 4),
            "recommend_two_stage_sampling": hard_ratio > 0.15,
            "hard_case_weight": round(clamp(0.2 + hard_ratio * 0.9, 0.2, 0.8), 2),
            "notes": [
                "基础增强用于覆盖常规光照/清晰度分布",
                "困难增强建议聚焦低照度、高噪声、强压缩样本",
                "建议每轮训练保留 10%-20% 真实现场图用于验证",
            ],
        },
    }

    summary = summarize_stats(stats_list)
    return profile, summary


def collect_stats(images_dir, labels_dir, max_samples, expand, min_box, seed):
    label_files = list_label_files(labels_dir)
    if not label_files:
        raise RuntimeError(f"未找到标注文件: {labels_dir}")

    rnd = random.Random(seed)
    rnd.shuffle(label_files)

    stats_list = []
    used_images = 0
    for lb in label_files:
        img_path = find_image_for_label(lb, labels_dir, images_dir)
        if not img_path:
            continue
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        boxes = load_yolo_boxes(lb)
        if not boxes:
            continue

        used_images += 1
        for box in boxes:
            patch = extract_patch(img, box, expand=expand, min_box=min_box)
            if patch is None:
                continue
            stats_list.append(calc_patch_stats(patch))
            if len(stats_list) >= max_samples:
                break
        if len(stats_list) >= max_samples:
            break

    return stats_list, used_images, len(label_files)


def build_aligned_profile(real_stats, synth_stats, align_strength):
    real_profile, real_summary = recommend_profile(real_stats)
    synth_profile, synth_summary = recommend_profile(synth_stats)

    out_profile = copy.deepcopy(synth_profile)
    out_profile["augmentation"] = {}
    for k in synth_profile["augmentation"].keys():
        sv = synth_profile["augmentation"][k]
        rv = real_profile["augmentation"].get(k, sv)
        out_profile["augmentation"][k] = blend_value(sv, rv, align_strength)

    out_profile["augmentation"] = sanitize_augmentation(out_profile["augmentation"])

    hard_s = synth_profile.get("strategy", {}).get("hard_case_ratio", 0.0)
    hard_r = real_profile.get("strategy", {}).get("hard_case_ratio", hard_s)
    hard_mix = float(blend_value(hard_s, hard_r, align_strength))

    out_profile["strategy"] = {
        "hard_case_ratio": round(hard_mix, 4),
        "recommend_two_stage_sampling": hard_mix > 0.15,
        "hard_case_weight": round(clamp(0.2 + hard_mix * 0.9, 0.2, 0.8), 2),
        "notes": [
            "本配置由真实域与合成域统计差异自动对齐得到",
            "align_strength 越大，增强参数越靠近真实域目标分布",
            "建议用小规模试训验证后再扩大数据生成规模",
        ],
    }

    out_profile["calibration"] = {
        "mode": "compare",
        "align_strength": round(float(clamp(align_strength, 0.0, 1.0)), 3),
        "real_summary": real_summary,
        "synthetic_summary": synth_summary,
        "delta_real_minus_synth": {
            "mean_luma_p50": round(real_summary["mean_luma_p05_p50_p95"][1] - synth_summary["mean_luma_p05_p50_p95"][1], 4),
            "noise_std_p50": round(real_summary["noise_std_p50_p95"][0] - synth_summary["noise_std_p50_p95"][0], 4),
            "lap_var_p50": round(real_summary["lap_var_p25_p50"][1] - synth_summary["lap_var_p25_p50"][1], 3),
            "blockiness_p90": round(real_summary["blockiness_p90"] - synth_summary["blockiness_p90"], 4),
            "illum_std_p90": round(real_summary["illum_std_p90"] - synth_summary["illum_std_p90"], 4),
        },
    }

    return out_profile, real_summary, synth_summary


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    mode = args.mode
    auto_compare = any([
        bool(args.real_dataset_root), bool(args.real_images_dir), bool(args.real_labels_dir),
        bool(args.synthetic_dataset_root), bool(args.synthetic_images_dir), bool(args.synthetic_labels_dir),
    ])
    if mode == "auto":
        mode = "compare" if auto_compare else "single"

    if mode == "single":
        images_dir, labels_dir = resolve_dirs(args.dataset_root, args.images_dir, args.labels_dir)
        stats_list, used_images, label_count = collect_stats(
            images_dir=images_dir,
            labels_dir=labels_dir,
            max_samples=args.max_samples,
            expand=args.expand,
            min_box=args.min_box,
            seed=args.seed,
        )
        if len(stats_list) < 80:
            raise RuntimeError(f"有效标注框太少: {len(stats_list)}，建议至少 80")

        profile, summary = recommend_profile(stats_list)
        observed = {
            "mode": "single",
            "images_dir": images_dir,
            "labels_dir": labels_dir,
            "label_files": label_count,
            "used_images": used_images,
            **summary,
        }
    else:
        real_root = args.real_dataset_root or args.dataset_root
        synth_root = args.synthetic_dataset_root or args.dataset_root

        real_images_dir, real_labels_dir = resolve_dirs(real_root, args.real_images_dir, args.real_labels_dir)
        synth_images_dir, synth_labels_dir = resolve_dirs(synth_root, args.synthetic_images_dir, args.synthetic_labels_dir)

        real_stats, real_used_images, real_label_count = collect_stats(
            images_dir=real_images_dir,
            labels_dir=real_labels_dir,
            max_samples=args.max_samples,
            expand=args.expand,
            min_box=args.min_box,
            seed=args.seed,
        )
        synth_stats, synth_used_images, synth_label_count = collect_stats(
            images_dir=synth_images_dir,
            labels_dir=synth_labels_dir,
            max_samples=args.max_samples,
            expand=args.expand,
            min_box=args.min_box,
            seed=args.seed + 17,
        )

        if len(real_stats) < 80:
            raise RuntimeError(f"真实域有效标注框太少: {len(real_stats)}，建议至少 80")
        if len(synth_stats) < 80:
            raise RuntimeError(f"合成域有效标注框太少: {len(synth_stats)}，建议至少 80")

        profile, real_summary, synth_summary = build_aligned_profile(
            real_stats=real_stats,
            synth_stats=synth_stats,
            align_strength=args.align_strength,
        )
        observed = {
            "mode": "compare",
            "real": {
                "images_dir": real_images_dir,
                "labels_dir": real_labels_dir,
                "label_files": real_label_count,
                "used_images": real_used_images,
                **real_summary,
            },
            "synthetic": {
                "images_dir": synth_images_dir,
                "labels_dir": synth_labels_dir,
                "label_files": synth_label_count,
                "used_images": synth_used_images,
                **synth_summary,
            },
        }

    out_yaml = os.path.abspath(args.out_yaml)
    out_report = os.path.abspath(args.out_report)
    os.makedirs(os.path.dirname(out_yaml) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_report) or ".", exist_ok=True)

    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(profile, f, sort_keys=False, allow_unicode=True)

    report = {
        "inputs": {
            "mode": mode,
            "dataset_root": os.path.abspath(args.dataset_root),
            "images_dir": os.path.abspath(args.images_dir) if args.images_dir else "",
            "labels_dir": os.path.abspath(args.labels_dir) if args.labels_dir else "",
            "real_dataset_root": os.path.abspath(args.real_dataset_root) if args.real_dataset_root else "",
            "real_images_dir": os.path.abspath(args.real_images_dir) if args.real_images_dir else "",
            "real_labels_dir": os.path.abspath(args.real_labels_dir) if args.real_labels_dir else "",
            "synthetic_dataset_root": os.path.abspath(args.synthetic_dataset_root) if args.synthetic_dataset_root else "",
            "synthetic_images_dir": os.path.abspath(args.synthetic_images_dir) if args.synthetic_images_dir else "",
            "synthetic_labels_dir": os.path.abspath(args.synthetic_labels_dir) if args.synthetic_labels_dir else "",
            "max_samples": args.max_samples,
            "min_box": args.min_box,
            "expand": args.expand,
            "align_strength": args.align_strength,
            "seed": args.seed,
        },
        "observed": observed,
        "profile_path": out_yaml,
        "how_to_use": [
            "python craic/7.py --aug_profile_yaml <out_yaml> 其余参数照常",
            "或用于 real.py / 10.py 的参数区做同名字段替换",
            "建议每次新增现场数据后重新运行本脚本更新配置",
        ],
    }
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if mode == "single":
        print(f"[OK] 模式: single")
        print(f"[OK] 已统计图片数: {observed['used_images']}")
        print(f"[OK] 已统计目标框数: {observed['num_patches']}")
    else:
        print(f"[OK] 模式: compare")
        print(f"[OK] 真实域图片/框: {observed['real']['used_images']} / {observed['real']['num_patches']}")
        print(f"[OK] 合成域图片/框: {observed['synthetic']['used_images']} / {observed['synthetic']['num_patches']}")
    print(f"[OK] 增强配置已输出: {out_yaml}")
    print(f"[OK] 统计报告已输出: {out_report}")


if __name__ == "__main__":
    main()
