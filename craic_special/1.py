import os
import cv2
import numpy as np
import random
from tqdm import tqdm
import yaml
import argparse
import shutil
from sklearn.model_selection import train_test_split

# 创建目录（包含训练集/验证集目录）
def create_directories(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "val"), exist_ok=True)

# 随机裁剪背景图片为1280x1280
def crop_background_to_1280(background):
    h, w = background.shape[:2]
    
    if h < 1280 or w < 1280:
        scale = max(1280/h, 1280/w)
        background = cv2.resize(background, (int(w*scale), int(h*scale)))
        h, w = background.shape[:2]
    
    x = random.randint(0, w - 1280)
    y = random.randint(0, h - 1280)
    
    return background[y:y+1280, x:x+1280]

# 加载图像
def load_images(target_dir, background_dir, object_dir):
    target_images = []
    background_images = []
    object_images = []
    
    for file in os.listdir(target_dir):
        if file.endswith((".jpg", ".png")):
            img = cv2.imread(os.path.join(target_dir, file))
            if img is not None:
                target_images.append(img)
            else:
                print(f"警告: 无法加载标靶图片 {os.path.join(target_dir, file)}")
    
    for file in os.listdir(background_dir):
        if file.endswith((".jpg", ".png")):
            img = cv2.imread(os.path.join(background_dir, file))
            if img is not None:
                cropped_img = crop_background_to_1280(img)
                background_images.append(cropped_img)
            else:
                print(f"警告: 无法加载背景图片 {os.path.join(background_dir, file)}")
    
    for class_name in os.listdir(object_dir):
        class_dir = os.path.join(object_dir, class_name)
        if os.path.isdir(class_dir):
            for file in os.listdir(class_dir):
                if file.endswith((".jpg", ".png")):
                    img = cv2.imread(os.path.join(class_dir, file))
                    if img is not None:
                        object_images.append((img, class_name))
                    else:
                        print(f"警告: 无法加载目标图片 {os.path.join(class_dir, file)}")
    
    print(f"已加载: {len(target_images)} 个标靶图片, {len(background_images)} 个背景图片, {len(object_images)} 个目标图片")
    return target_images, background_images, object_images

# 调整目标物体放置逻辑
def place_object_on_target_center(target_image, object_image):
    obj_scaled = cv2.resize(object_image, (0, 0), fx=3.0, fy=3.0)
    obj_h, obj_w = obj_scaled.shape[:2]
    tar_h, tar_w = target_image.shape[:2]
    center_x = tar_w // 2
    center_y = tar_h // 2
    x = max(0, center_x - obj_w // 2)
    y = max(0, center_y - obj_h // 2)
    obj_w_clipped = min(obj_w, tar_w - x)
    obj_h_clipped = min(obj_h, tar_h - y)
    obj_scaled = obj_scaled[:obj_h_clipped, :obj_w_clipped]
    target_image[y:y+obj_h_clipped, x:x+obj_w_clipped] = obj_scaled
    
    bbox_x = x + obj_w_clipped / 2 
    bbox_y = y + obj_h_clipped / 2 
    bbox_w = obj_w_clipped 
    bbox_h = obj_h_clipped 
    return target_image, (bbox_x, bbox_y, bbox_w, bbox_h)

# 标靶与背景叠加逻辑
def place_target_on_background(background, target_with_obj, scale, rotation, placed_rects):
    tar_h, tar_w = target_with_obj.shape[:2]
    tar_scaled = cv2.resize(target_with_obj, (0, 0), fx=scale, fy=scale)
    tar_scaled_h, tar_scaled_w = tar_scaled.shape[:2]
    
    if tar_scaled.shape[2] == 3:
        tar_scaled = cv2.cvtColor(tar_scaled, cv2.COLOR_BGR2BGRA)
    
    angle_rad = np.radians(rotation)
    cos_val = np.abs(np.cos(angle_rad))
    sin_val = np.abs(np.sin(angle_rad))
    max_w = int(tar_scaled_w * cos_val + tar_scaled_h * sin_val)
    max_h = int(tar_scaled_w * sin_val + tar_scaled_h * cos_val)
    
    expanded_tar = np.zeros((max_h, max_w, 4), dtype=np.uint8)
    x_offset_canvas = (max_w - tar_scaled_w) // 2
    y_offset_canvas = (max_h - tar_scaled_h) // 2
    expanded_tar[y_offset_canvas:y_offset_canvas+tar_scaled_h, x_offset_canvas:x_offset_canvas+tar_scaled_w] = tar_scaled
    
    M = cv2.getRotationMatrix2D((max_w // 2, max_h // 2), rotation, 1)
    tar_rotated = cv2.warpAffine(expanded_tar, M, (max_w, max_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    
    max_attempts = 100
    bg_h, bg_w = background.shape[:2]
    x_offset, y_offset = 0, 0
    for _ in range(max_attempts):
        x = random.randint(0, bg_w - max_w)
        y = random.randint(0, bg_h - max_h)
        new_rect = (x, y, max_w, max_h)
        if all(not check_overlap(new_rect, rect) for rect in placed_rects):
            x_offset, y_offset = x, y
            break
    else:
        x_offset = (bg_w - max_w) // 2
        y_offset = (bg_h - max_h) // 2
    
    background = overlay_transparent(background, tar_rotated, x_offset, y_offset)
    
    return background, (x_offset, y_offset, scale, rotation, max_w, max_h, tar_w, tar_h)

# 检查重叠
def check_overlap(rect1, rect2):
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    return not (x1 + w1 < x2 or x2 + w2 < x1 or y1 + h1 < y2 or y2 + h2 < y1)

# 透明叠加
def overlay_transparent(background, overlay, x, y):
    if background.shape[2] == 3:
        background = cv2.cvtColor(background, cv2.COLOR_BGR2BGRA)
    h, w = overlay.shape[:2]
    y1, y2 = max(0, y), min(background.shape[0], y + h)
    x1, x2 = max(0, x), min(background.shape[1], x + w)
    oy1, oy2 = y1 - y, y2 - y
    ox1, ox2 = x1 - x, x2 - x
    
    if y1 >= y2 or x1 >= x2 or oy1 >= oy2 or ox1 >= ox2:
        return background
    
    alpha = overlay[oy1:oy2, ox1:ox2, 3] / 255.0
    for c in range(3):
        background[y1:y2, x1:x2, c] = alpha * overlay[oy1:oy2, ox1:ox2, c] + (1 - alpha) * background[y1:y2, x1:x2, c]
    return cv2.cvtColor(background, cv2.COLOR_BGRA2BGR) if background.shape[2] == 4 else background

# 生成数据集
def generate_dataset(output_dir, target_images, background_images, object_images, num_samples=1000):
    if not all([target_images, background_images, object_images]):
        print("错误: 缺少必要图像数据")
        return
    
    class_to_idx = {cls: idx for idx, cls in enumerate(sorted(set([obj[1] for obj in object_images])))}
    generated = 0
    failed = 0
    max_failed = num_samples * 5
    temp_dir = os.path.join(output_dir, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    
    print(f"开始生成 {num_samples} 个样本...")
    while generated < num_samples and failed < max_failed:
        bg = random.choice(background_images).copy()
        placed_rects = []
        labels = []
        valid_combinations = 0
        
        for _ in range(random.randint(1, 5)):
            tar = random.choice(target_images).copy()
            obj, obj_cls = random.choice(object_images)
            cls_idx = class_to_idx[obj_cls]
            
            tar_with_obj, (tar_bbox_x, tar_bbox_y, tar_bbox_w, tar_bbox_h) = place_object_on_target_center(tar, obj)
            
            scale = random.uniform(0.4, 1.0)
            rotation = random.uniform(-30, 30)
            
            bg, (x_offset, y_offset, scale, rotation, max_w, max_h, tar_original_w, tar_original_h) = place_target_on_background(
                bg, tar_with_obj, scale, rotation, placed_rects
            )
            
            scale_x = max_w / tar_original_w 
            scale_y = max_h / tar_original_h 
            
            global_bbox_x = (tar_bbox_x * scale_x) + x_offset 
            global_bbox_y = (tar_bbox_y * scale_y) + y_offset 
            global_bbox_w = tar_bbox_w * scale_x 
            global_bbox_h = tar_bbox_h * scale_y 
            
            bg_width, bg_height = 1280, 1280 
            bbox_x_norm = global_bbox_x / bg_width
            bbox_y_norm = global_bbox_y / bg_height
            bbox_w_norm = global_bbox_w / bg_width
            bbox_h_norm = global_bbox_h / bg_height
            
            if not (0 <= bbox_x_norm <= 1 and 0 <= bbox_y_norm <= 1 and 0 < bbox_w_norm <= 1 and 0 < bbox_h_norm <= 1):
                print(f"警告: 无效边界框，跳过样本: {bbox_x_norm}, {bbox_y_norm}, {bbox_w_norm}, {bbox_h_norm}")
                continue
            
            labels.append((cls_idx, (bbox_x_norm, bbox_y_norm, bbox_w_norm, bbox_h_norm)))
            placed_rects.append((x_offset, y_offset, max_w, max_h))
            valid_combinations += 1
        
        if valid_combinations > 0:
            img_name = f"image_{generated}.jpg"
            label_name = f"image_{generated}.txt"
            img_path = os.path.join(temp_dir, img_name)
            label_path = os.path.join(temp_dir, label_name)
            
            cv2.imwrite(img_path, bg)
            with open(label_path, "w") as f:
                for cls_idx, bbox in labels:
                    f.write(f"{cls_idx} {' '.join(map(str, bbox))}\n")
            
            generated += 1
            if generated % 100 == 0:
                print(f"已生成 {generated}/{num_samples} 个样本")
        else:
            failed += 1
    
    if generated > 0:
        # 划分训练集和验证集（0.8:0.2）
        split_dataset(temp_dir, output_dir, train_ratio=0.8, val_ratio=0.2)
        shutil.rmtree(temp_dir)
        generate_yaml_file(output_dir, class_to_idx)
        print(f"完成: 生成 {generated} 个样本，失败 {failed} 次")
    else:
        print("错误: 未生成任何样本")

# 数据集划分函数
def split_dataset(temp_dir, output_dir, train_ratio=0.8, val_ratio=0.2):
    print("开始划分数据集...")
    files = [f for f in os.listdir(temp_dir) if f.endswith(('.jpg', '.txt'))]
    image_files = [f for f in files if f.endswith('.jpg')]
    label_files = [f for f in files if f.endswith('.txt')]
    
    # 确保图像和标签文件一一对应
    if len(image_files) != len(label_files):
        print("警告: 图像和标签数量不一致，可能存在损坏文件")
        return
    
    # 划分索引
    total = len(image_files)
    train_size = int(total * train_ratio)
    val_size = total - train_size
    
    if total == 0:
        print("错误: 无有效样本生成")
        return
    
    # 随机打乱顺序
    random.seed(42)
    random.shuffle(image_files)
    
    train_files = image_files[:train_size]
    val_files = image_files[train_size:]
    
    # 移动训练集
    for file in train_files:
        img_path = os.path.join(temp_dir, file)
        label_path = os.path.join(temp_dir, file.replace('.jpg', '.txt'))
        shutil.move(img_path, os.path.join(output_dir, "images/train", file))
        shutil.move(label_path, os.path.join(output_dir, "labels/train", file.replace('.jpg', '.txt')))
    
    # 移动验证集
    for file in val_files:
        img_path = os.path.join(temp_dir, file)
        label_path = os.path.join(temp_dir, file.replace('.jpg', '.txt'))
        shutil.move(img_path, os.path.join(output_dir, "images/val", file))
        shutil.move(label_path, os.path.join(output_dir, "labels/val", file.replace('.jpg', '.txt')))
    
    print(f"数据集划分完成: 训练集 {len(train_files)} 个, 验证集 {len(val_files)} 个")

# 生成YAML文件（更新训练集/验证集路径）
def generate_yaml_file(output_dir, class_to_idx):
    yaml_data = {
        "train": os.path.join(output_dir, "images/train"),
        "val": os.path.join(output_dir, "images/val"),
        "nc": len(class_to_idx),
        "names": list(class_to_idx.keys())
    }
    with open(os.path.join(output_dir, "data.yaml"), "w") as f:
        yaml.dump(yaml_data, f)
    print(f"已生成YAML配置文件: {os.path.join(output_dir, 'data.yaml')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a dataset with train/val split.")
    parser.add_argument("--output_dir", type=str, default="dataset", help="Output directory for the dataset.")
    parser.add_argument("--target_dir", type=str, default="targets", help="Directory containing target images.")
    parser.add_argument("--background_dir", type=str, default="backgrounds", help="Directory containing background images.")
    parser.add_argument("--object_dir", type=str, default="objects", help="Directory containing object images.")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of samples to generate.")
    args = parser.parse_args()
    
    print("开始处理...")
    create_directories(args.output_dir)
    tar_imgs, bg_imgs, obj_imgs = load_images(args.target_dir, args.background_dir, args.object_dir)
    
    if not tar_imgs:
        print("错误: 无有效标靶图片")
    elif not bg_imgs:
        print("错误: 无有效背景图片")
    elif not obj_imgs:
        print("错误: 无有效目标图片")
    else:
        generate_dataset(args.output_dir, tar_imgs, bg_imgs, obj_imgs, args.num_samples)
        print(f"结果保存至: {args.output_dir}")