import os
import cv2
import numpy as np
import random
from tqdm import tqdm
import yaml
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# 创建目录
def create_directories(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "val"), exist_ok=True)

# 随机裁剪背景
def crop_background_to_1280(background):
    h, w = background.shape[:2]
    if h < 1280 or w < 1280:
        scale = max(1280/h, 1280/w)
        background = cv2.resize(background, (int(w*scale), int(h*scale)))
        h, w = background.shape[:2]
    x = random.randint(0, w-1280)
    y = random.randint(0, h-1280)
    return background[y:y+1280, x:x+1280]

# 预加载路径而不是图片
def load_image_paths(target_dir, background_dir, object_dir):
    target_paths = []
    background_paths = []
    object_paths = []
    
    # 加载标靶图片路径
    for file in os.listdir(target_dir):
        if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            target_paths.append(os.path.join(target_dir, file))
    
    # 加载背景图片路径
    for file in os.listdir(background_dir):
        if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            background_paths.append(os.path.join(background_dir, file))
    
    # 加载目标图片路径
    for cls_name in os.listdir(object_dir):
        cls_dir = os.path.join(object_dir, cls_name)
        if os.path.isdir(cls_dir):
            for file in os.listdir(cls_dir):
                if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    object_paths.append((os.path.join(cls_dir, file), cls_name))
    
    print(f"已加载路径: {len(target_paths)} 标靶, {len(background_paths)} 背景, {len(object_paths)} 目标")
    return target_paths, background_paths, object_paths

# 按需加载图片
def load_image(path):
    img = cv2.imread(path)
    if img is None:
        print(f"警告: 无法加载图片 {path}")
        return None
    return img

# 高级数据增强函数
def apply_advanced_augmentations(image):
    """对图像应用高级增强，用于50%的标靶"""
    aug_functions = [
        adjust_brightness_contrast,
        add_gaussian_noise,
        apply_motion_blur,
        change_hsv,
        apply_random_blur
    ]
    
    # 随机选择增强方法
    num_augs = random.randint(1, 3)  # 应用1-3种增强
    selected_augs = random.sample(aug_functions, num_augs)
    
    augmented_image = image.copy()
    for aug_func in selected_augs:
        augmented_image = aug_func(augmented_image)
    
    return augmented_image

def adjust_brightness_contrast(image, brightness_range=(-30, 30), contrast_range=(0.8, 1.2)):
    """调整亮度和对比度"""
    brightness = random.randint(*brightness_range)
    contrast = random.uniform(*contrast_range)
    
    adjusted = image.astype(np.float32)
    adjusted = adjusted * contrast + brightness
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    return adjusted

def add_gaussian_noise(image, noise_factor_range=(0.02, 0.08)):
    """添加高斯噪声"""
    noise_factor = random.uniform(*noise_factor_range)
    noise = np.random.normal(0, noise_factor * 255, image.shape).astype(np.uint8)
    noisy_image = cv2.add(image, noise)
    return noisy_image

def apply_motion_blur(image, kernel_size_range=(3, 7)):
    """运动模糊"""
    kernel_size = random.randint(*kernel_size_range)
    if kernel_size % 2 == 0:
        kernel_size += 1  # 确保是奇数
    
    # 随机选择模糊方向
    direction = random.choice(['horizontal', 'vertical', 'diagonal'])
    
    if direction == 'horizontal':
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
    elif direction == 'vertical':
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[:, int((kernel_size-1)/2)] = np.ones(kernel_size)
    else:  # diagonal
        kernel = np.eye(kernel_size)
    
    kernel = kernel / kernel_size
    blurred = cv2.filter2D(image, -1, kernel)
    return blurred

def change_hsv(image, h_change=15, s_change=25, v_change=25):
    """HSV颜色空间调整"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-h_change, h_change)) % 180  # 色调
    hsv[:, :, 1] *= random.uniform(1-s_change/100, 1+s_change/100)  # 饱和度
    hsv[:, :, 2] *= random.uniform(1-v_change/100, 1+v_change/100)  # 明度
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def apply_random_blur(image, blur_types=['gaussian', 'median', 'bilateral']):
    """随机模糊"""
    blur_type = random.choice(blur_types)
    ksize = random.choice([3, 5, 7])
    
    if blur_type == 'gaussian':
        return cv2.GaussianBlur(image, (ksize, ksize), 0)
    elif blur_type == 'median':
        return cv2.medianBlur(image, ksize)
    else:  # bilateral
        return cv2.bilateralFilter(image, ksize, 75, 75)

# 将物体放置在标靶中心
def place_object_on_target_center(target_image, object_image):
    obj_scaled = cv2.resize(object_image, (0,0), fx=2.5, fy=2.5)
    obj_h, obj_w = obj_scaled.shape[:2]
    tar_h, tar_w = target_image.shape[:2]
    x = max(0, tar_w//2 - obj_w//2)
    y = max(0, tar_h//2 - obj_h//2)
    obj_w_clipped = min(obj_w, tar_w - x)
    obj_h_clipped = min(obj_h, tar_h - y)
    obj_scaled = obj_scaled[:obj_h_clipped, :obj_w_clipped]
    target_image[y:y+obj_h_clipped, x:x+obj_w_clipped] = obj_scaled
    bbox_x = x + obj_w_clipped/2
    bbox_y = y + obj_h_clipped/2
    bbox_w = obj_w_clipped
    bbox_h = obj_h_clipped
    return target_image, (bbox_x, bbox_y, bbox_w, bbox_h)

# 检查重叠
def check_overlap(rect1, rect2):
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    return not (x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1)

# 透明叠加
def overlay_transparent(background, overlay, x, y):
    if background.shape[2] == 3:
        background = cv2.cvtColor(background, cv2.COLOR_BGR2BGRA)
    h, w = overlay.shape[:2]
    y1, y2 = max(0, y), min(background.shape[0], y + h)
    x1, x2 = max(0, x), min(background.shape[1], x + w)
    oy1, oy2 = y1 - y, y2 - y
    ox1, ox2 = x1 - x, x2 - x
    if y1>=y2 or x1>=x2: return background
    alpha = overlay[oy1:oy2, ox1:ox2,3]/255.0
    for c in range(3):
        background[y1:y2, x1:x2,c] = alpha*overlay[oy1:oy2,ox1:ox2,c]+(1-alpha)*background[y1:y2,x1:x2,c]
    return background

# 安全放置标靶在背景上
def place_target_on_background(background, target_with_obj, scale, rotation, placed_rects):
    # 对50%的标靶应用高级增强
    if random.random() < 0.5:
        target_with_obj = apply_advanced_augmentations(target_with_obj)
    
    tar_h, tar_w = target_with_obj.shape[:2]
    tar_scaled = cv2.resize(target_with_obj, (0,0), fx=scale, fy=scale)
    if tar_scaled.shape[2]==3:
        tar_scaled = cv2.cvtColor(tar_scaled, cv2.COLOR_BGR2BGRA)
    tar_scaled_h, tar_scaled_w = tar_scaled.shape[:2]

    angle_rad = np.radians(rotation)
    cos_val, sin_val = abs(np.cos(angle_rad)), abs(np.sin(angle_rad))
    max_w, max_h = int(np.ceil(tar_scaled_w*cos_val + tar_scaled_h*sin_val)), int(np.ceil(tar_scaled_w*sin_val + tar_scaled_h*cos_val))
    expanded_tar = np.zeros((max_h, max_w, 4), dtype=np.uint8)
    y1 = max(0, (max_h - tar_scaled_h)//2)
    x1 = max(0, (max_w - tar_scaled_w)//2)
    y2 = min(max_h, y1 + tar_scaled_h)
    x2 = min(max_w, x1 + tar_scaled_w)
    tar_y2 = y2 - y1
    tar_x2 = x2 - x1
    expanded_tar[y1:y2, x1:x2] = tar_scaled[:tar_y2, :tar_x2]

    M = cv2.getRotationMatrix2D((max_w//2, max_h//2), rotation, 1)
    tar_rotated = cv2.warpAffine(expanded_tar, M, (max_w, max_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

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
        return None, None

    background = overlay_transparent(background, tar_rotated, x_offset, y_offset)
    return background, (x_offset, y_offset, scale, rotation, max_w, max_h, tar_w, tar_h)

# 添加随机色块和噪声
def add_random_noise_and_blocks(background, num_blocks=5, block_size_range=(20, 100), noise_level=0.05):
    bg_h, bg_w = background.shape[:2]
    for _ in range(num_blocks):
        w = random.randint(*block_size_range)
        h = random.randint(*block_size_range)
        x = random.randint(0, bg_w - w)
        y = random.randint(0, bg_h - h)
        color = np.random.randint(0, 256, size=(3,), dtype=np.uint8)
        background[y:y+h, x:x+w] = color

    noise = np.random.randn(bg_h, bg_w, 3) * 255 * noise_level
    background = background.astype(np.float32) + noise.astype(np.float32)
    background = np.clip(background, 0, 255).astype(np.uint8)
    return background

# 单线程生成单样本
def generate_single_sample(target_paths, background_paths, object_paths, class_to_idx):
    # 随机选择并加载背景
    bg_path = random.choice(background_paths)
    bg = load_image(bg_path)
    if bg is None:
        return None, None
    bg = crop_background_to_1280(bg)

    # 50% 概率添加随机色块和噪声
    if random.random() < 0.5:
        bg = add_random_noise_and_blocks(bg, num_blocks=random.randint(3,8), block_size_range=(20,100), noise_level=0.05)

    placed_rects, labels = [], []
    for _ in range(random.randint(1,5)):
        # 随机选择并加载标靶
        tar_path = random.choice(target_paths)
        tar = load_image(tar_path)
        if tar is None:
            continue
            
        # 随机选择并加载目标
        obj_path, obj_cls = random.choice(object_paths)
        obj = load_image(obj_path)
        if obj is None:
            continue
            
        cls_idx = class_to_idx[obj_cls]
        tar_with_obj, (tar_bbox_x, tar_bbox_y, tar_bbox_w, tar_bbox_h) = place_object_on_target_center(tar, obj)
        scale = random.uniform(1.2, 2.0)
        rotation = random.uniform(-180,180)
        res = place_target_on_background(bg, tar_with_obj, scale, rotation, placed_rects)
        if res[0] is None: continue
        bg, (x_offset, y_offset, scale, rotation, max_w, max_h, tar_original_w, tar_original_h) = res
        scale_x, scale_y = max_w/tar_original_w, max_h/tar_original_h
        global_bbox_x = tar_bbox_x*scale_x + x_offset
        global_bbox_y = tar_bbox_y*scale_y + y_offset
        global_bbox_w = tar_bbox_w*scale_x
        global_bbox_h = tar_bbox_h*scale_y
        bbox_x_norm = global_bbox_x/1280
        bbox_y_norm = global_bbox_y/1280
        bbox_w_norm = global_bbox_w/1280
        bbox_h_norm = global_bbox_h/1280
        labels.append((cls_idx, (bbox_x_norm, bbox_y_norm, bbox_w_norm, bbox_h_norm)))
    
    return bg, labels

# 生成数据集（多线程）- 分批处理以控制内存
def generate_dataset(output_dir, target_paths, background_paths, object_paths, num_samples=100):
    class_to_idx = {cls: idx for idx, cls in enumerate(sorted(set([obj[1] for obj in object_paths])))}
    temp_dir = os.path.join(output_dir, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    
    generated = 0
    batch_size = min(1000, num_samples)  # 每批处理1000个样本，可根据内存调整
    
    total_batches = (num_samples + batch_size - 1) // batch_size
    
    for batch_idx in range(total_batches):
        batch_start = batch_idx * batch_size
        batch_end = min((batch_idx + 1) * batch_size, num_samples)
        batch_count = batch_end - batch_start
        
        print(f"处理批次 {batch_idx + 1}/{total_batches}")
        
        # 处理当前批次
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(generate_single_sample, target_paths, background_paths, object_paths, class_to_idx) 
                      for _ in range(batch_count)]
            
            for f in tqdm(as_completed(futures), total=batch_count, desc=f"生成批次 {batch_idx + 1}"):
                bg, labels = f.result()
                if bg is None or labels is None:
                    continue
                    
                img_name = f"image_{generated}.jpg"
                label_name = f"image_{generated}.txt"
                
                cv2.imwrite(os.path.join(temp_dir, img_name), bg)
                with open(os.path.join(temp_dir, label_name), "w") as ff:
                    for cls_idx, bbox in labels:
                        ff.write(f"{cls_idx} {' '.join(map(str, bbox))}\n")
                
                generated += 1
        
        print(f"批次 {batch_idx + 1} 完成，已生成 {generated} 个样本")
    
    split_dataset(temp_dir, output_dir)
    shutil.rmtree(temp_dir)
    generate_yaml_file(output_dir, class_to_idx)
    print(f"完成: 生成 {generated} 个样本")

# 划分训练/验证集
def split_dataset(temp_dir, output_dir, train_ratio=0.8, val_ratio=0.2):
    os.makedirs(os.path.join(output_dir,"images/train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir,"images/val"), exist_ok=True)
    os.makedirs(os.path.join(output_dir,"labels/train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir,"labels/val"), exist_ok=True)
    
    files = [f for f in os.listdir(temp_dir) if f.endswith('.jpg')]
    random.shuffle(files)
    train_size = int(len(files)*train_ratio)
    train_files, val_files = files[:train_size], files[train_size:]
    
    for f in train_files:
        shutil.move(os.path.join(temp_dir,f), os.path.join(output_dir,"images/train",f))
        shutil.move(os.path.join(temp_dir,f.replace('.jpg','.txt')), os.path.join(output_dir,"labels/train",f.replace('.jpg','.txt')))
    
    for f in val_files:
        shutil.move(os.path.join(temp_dir,f), os.path.join(output_dir,"images/val",f))
        shutil.move(os.path.join(temp_dir,f.replace('.jpg','.txt')), os.path.join(output_dir,"labels/val",f.replace('.jpg','.txt')))

# 生成 YAML 文件
def generate_yaml_file(output_dir, class_to_idx):
    yaml_data = {
        "train": os.path.join(output_dir,"images/train"),
        "val": os.path.join(output_dir,"images/val"),
        "nc": len(class_to_idx),
        "names": list(class_to_idx.keys())
    }
    with open(os.path.join(output_dir,"data.yaml"),"w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False)
    print(f"已生成 YAML 文件: {os.path.join(output_dir,'data.yaml')}")

# 主函数
if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="dataset")
    parser.add_argument("--target_dir", type=str, default="targets")
    parser.add_argument("--background_dir", type=str, default="backgrounds")
    parser.add_argument("--object_dir", type=str, default="objects")
    parser.add_argument("--num_samples", type=int, default=100)
    args = parser.parse_args()
    
    create_directories(args.output_dir)
    tar_paths, bg_paths, obj_paths = load_image_paths(args.target_dir, args.background_dir, args.object_dir)
    generate_dataset(args.output_dir, tar_paths, bg_paths, obj_paths, args.num_samples)