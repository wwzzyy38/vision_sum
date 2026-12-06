import argparse
import importlib.util
import os
import random

import cv2
import numpy as np
import yaml
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from tqdm import tqdm


_BASE_PATH = os.path.join(os.path.dirname(__file__), "7.py")
_BASE_SPEC = importlib.util.spec_from_file_location("craic7_base", _BASE_PATH)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise ImportError(f"无法加载基础脚本: {_BASE_PATH}")
base = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(base)


IMAGE_EXTS = base.IMAGE_EXTS
GPU_CONTEXT = base.GPU_CONTEXT

DEFAULT_SAVE_ROOT = base.DEFAULT_SAVE_ROOT
DEFAULT_GENERATED_FOLDER_NAME = base.DEFAULT_GENERATED_FOLDER_NAME
DEFAULT_OUTPUT_DIR = base.DEFAULT_OUTPUT_DIR
DEFAULT_TARGET_DIR = base.DEFAULT_TARGET_DIR
DEFAULT_BACKGROUND_DIR = base.DEFAULT_BACKGROUND_DIR
DEFAULT_OBJECT_DIR = base.DEFAULT_OBJECT_DIR
DEFAULT_NUM_SAMPLES = base.DEFAULT_NUM_SAMPLES
DEFAULT_TRAIN_RATIO = base.DEFAULT_TRAIN_RATIO
DEFAULT_MAX_WORKERS = base.DEFAULT_MAX_WORKERS
DEFAULT_JPEG_QUALITY = base.DEFAULT_JPEG_QUALITY
DEFAULT_QUEUE_FACTOR = base.DEFAULT_QUEUE_FACTOR
DEFAULT_EXECUTOR_MODE = base.DEFAULT_EXECUTOR_MODE
DEFAULT_DEBUG_DRAW_LABELS = base.DEFAULT_DEBUG_DRAW_LABELS
DEFAULT_DEBUG_MAX_IMAGES = base.DEFAULT_DEBUG_MAX_IMAGES
DEFAULT_USE_GPU_OPTIMIZE = base.DEFAULT_USE_GPU_OPTIMIZE
DEFAULT_GPU_DEVICE_ID = base.DEFAULT_GPU_DEVICE_ID
DEFAULT_GPU_MIN_PIXELS = base.DEFAULT_GPU_MIN_PIXELS
DEFAULT_TORCH_GPU_BLUR = base.DEFAULT_TORCH_GPU_BLUR


def str2bool(v):
    return base.str2bool(v)


def resolve_output_dir(output_dir, save_root, generated_folder_name):
    return base.resolve_output_dir(output_dir, save_root, generated_folder_name)


def init_gpu_context(use_gpu_optimize, gpu_device_id=0, gpu_min_pixels=512 * 512, torch_gpu_blur=False):
    return base.init_gpu_context(use_gpu_optimize, gpu_device_id, gpu_min_pixels, torch_gpu_blur)


def create_directories(output_dir):
    return base.create_directories(output_dir)


def load_image_paths(target_dir, background_dir, object_dir):
    return base.load_image_paths(target_dir, background_dir, object_dir)


def load_image(path):
    return base.load_image(path)


def _draw_labels_on_image(image, labels):
    return base._draw_labels_on_image(image, labels, ["target"])


def generate_single_sample(
    target_paths,
    background_paths,
    object_paths,
    forced_object_entry=None,
):
    bg_path = random.choice(background_paths)
    bg = load_image(bg_path)
    if bg is None:
        return None, None, False, set()
    bg = base.crop_background_to_1280(bg)

    if random.random() < 0.5:
        bg = base.add_random_blocks(
            bg,
            num_blocks=random.randint(3, 8),
            block_size_range=(20, 100),
        )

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

        use_forced = forced_object_entry is not None and idx == 0
        if use_forced:
            obj_path, _obj_cls = forced_object_entry
        else:
            obj_path, _obj_cls = random.choice(object_paths)

        obj = load_image(obj_path)
        if obj is None:
            continue

        tar_with_obj, tar_bbox = base.place_object_on_target_center(tar, obj)

        scale = random.uniform(base.DEFAULT_TARGET_SCALE_MIN, base.DEFAULT_TARGET_SCALE_MAX)
        rotation = random.choice(base.DEFAULT_ROTATION_CHOICES)
        placed = base.place_target_on_background(bg, tar_with_obj, scale, rotation, placed_rects)
        if placed is None:
            continue

        bg = placed["bg"]
        global_bbox = base._compute_global_bbox_after_rotation(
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
        labels.append((0, (gcx / bg_w, gcy / bg_h, gw / bg_w, gh / bg_h)))
        used_object_paths.add(obj_path)
        if use_forced:
            forced_labeled = True

    if labels and random.random() < base.DEFAULT_FINAL_GAUSSIAN_NOISE_PROB:
        bg = base.add_gaussian_noise(bg, noise_factor_range=base.DEFAULT_FINAL_GAUSSIAN_NOISE_RANGE)

    if labels and random.random() < base.DEFAULT_FINAL_SHARPEN_PROB:
        bg = base.apply_random_sharpen(bg)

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
    max_generate_retry=base.DEFAULT_GENERATE_RETRY,
):
    force_cls_idx = 0 if forced_object_entry is not None else None

    bg = None
    labels = None
    used_object_paths = set()
    for _ in range(max(1, int(max_generate_retry))):
        bg, labels, forced_labeled, used_object_paths = generate_single_sample(
            target_paths,
            background_paths,
            object_paths,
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
        for cls_idx, bbox in labels:
            ff.write(f"{cls_idx} {' '.join(map(str, bbox))}\n")

    if debug_draw_labels and (debug_max_images <= 0 or sample_idx < debug_max_images):
        dbg = _draw_labels_on_image(bg, labels)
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
    class_names = ["target"]
    class_to_idx = {"target": 0}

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

    if mode == "auto":
        use_process_pool = not GPU_CONTEXT.get("enabled", False)
    else:
        use_process_pool = mode == "process"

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
    generate_yaml_file(output_dir)
    print(f"完成: 生成 {generated} 个样本")


def generate_yaml_file(output_dir):
    yaml_data = {
        "train": os.path.join(output_dir, "images/train"),
        "val": os.path.join(output_dir, "images/val"),
        "nc": 1,
        "names": ["target"],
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
    args = parser.parse_args()

    args.output_dir = resolve_output_dir(
        output_dir=args.output_dir,
        save_root=args.save_root,
        generated_folder_name=args.generated_folder_name,
    )

    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("train_ratio 必须在 (0,1) 区间")

    print(f"输出目录: {args.output_dir}")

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
    )