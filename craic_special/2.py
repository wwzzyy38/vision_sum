import os
import cv2
import numpy as np
import random
from tqdm import tqdm
import yaml
import argparse
import shutil
from datetime import datetime
from sklearn.model_selection import train_test_split

def create_directories(output_dir):
    """创建YOLO格式的目录结构"""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", "val"), exist_ok=True)

def crop_background_to_1280(background):
    """将背景图像随机裁剪为1280x1280"""
    h, w = background.shape[:2]
    if h < 1280 or w < 1280:
        scale = max(1280/h, 1280/w)
        background = cv2.resize(background, (int(w*scale), int(h*scale)))
        h, w = background.shape[:2]
    x = random.randint(0, w - 1280)
    y = random.randint(0, h - 1280)
    return background[y:y+1280, x:x+1280]

def add_random_color_patches(image, num_patches=5, max_size=200):
    h, w = image.shape[:2]
    result = image.copy()
    for _ in range(num_patches):
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        patch_size = random.randint(50, max_size)
        x = random.randint(0, w - patch_size)
        y = random.randint(0, h - patch_size)
        cv2.rectangle(result, (x, y), (x + patch_size, y + patch_size), color, -1)
        alpha = random.uniform(0.2, 0.7)
        result[y:y+patch_size, x:x+patch_size] = cv2.addWeighted(
            result[y:y+patch_size, x:x+patch_size], alpha,
            np.full((patch_size, patch_size, 3), color, dtype=np.uint8), 1 - alpha, 0
        )
    return result

def add_random_noise(image, noise_type='gaussian'):
    if noise_type == 'gaussian':
        mean = 0
        var = random.uniform(10, 50)
        sigma = var ** 0.5
        gauss = np.random.normal(mean, sigma, image.shape)
        noisy = np.clip(image + gauss, 0, 255).astype(np.uint8)
        return noisy
    elif noise_type == 'salt_pepper':
        amount = random.uniform(0.01, 0.05)
        s_vs_p = 0.5
        out = image.copy()
        num_salt = np.ceil(amount * image.size * s_vs_p)
        coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
        out[tuple(coords)] = 255
        num_pepper = np.ceil(amount * image.size * (1. - s_vs_p))
        coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
        out[tuple(coords)] = 0
        return out
    else:
        return image

def load_images(target_dir, background_dir, object_dir):
    target_images, background_images, object_images = [], [], []
    for file in os.listdir(target_dir):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            img = cv2.imread(os.path.join(target_dir, file))
            if img is not None:
                target_images.append(img)
    for file in os.listdir(background_dir):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            img = cv2.imread(os.path.join(background_dir, file))
            if img is not None:
                background_images.append(crop_background_to_1280(img))
    for cls_name in os.listdir(object_dir):
        cls_dir = os.path.join(object_dir, cls_name)
        if os.path.isdir(cls_dir):
            for file in os.listdir(cls_dir):
                if file.lower().endswith((".jpg", ".png", ".jpeg")):
                    img = cv2.imread(os.path.join(cls_dir, file))
                    if img is not None:
                        object_images.append((img, cls_name))
    print(f"已加载: {len(target_images)} 标靶, {len(background_images)} 背景, {len(object_images)} 目标")
    return target_images, background_images, object_images

def place_object_on_target_center(target_image, object_image):
    obj_scaled = cv2.resize(object_image, (0,0), fx=3, fy=3)
    obj_h, obj_w = obj_scaled.shape[:2]
    tar_h, tar_w = target_image.shape[:2]
    x = max(0, tar_w//2 - obj_w//2)
    y = max(0, tar_h//2 - obj_h//2)
    obj_w_clipped = min(obj_w, tar_w - x)
    obj_h_clipped = min(obj_h, tar_h - y)
    obj_scaled = obj_scaled[:obj_h_clipped, :obj_w_clipped]
    target_image[y:y+obj_h_clipped, x:x+obj_w_clipped] = obj_scaled
    bbox_x = (x + obj_w_clipped/2)/tar_w
    bbox_y = (y + obj_h_clipped/2)/tar_h
    bbox_w = obj_w_clipped/tar_w
    bbox_h = obj_h_clipped/tar_h
    return target_image, (bbox_x, bbox_y, bbox_w, bbox_h)

def check_overlap(rect1, rect2):
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    return not (x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1)

def overlay_transparent(background, overlay, x, y):
    if background.shape[2] == 3:
        background = cv2.cvtColor(background, cv2.COLOR_BGR2BGRA)
    h, w = overlay.shape[:2]
    y1, y2 = max(0, y), min(background.shape[0], y + h)
    x1, x2 = max(0, x), min(background.shape[1], x + w)
    oy1, oy2 = y1 - y, y2 - y
    ox1, ox2 = x1 - x, x2 - x
    if y1 >= y2 or x1 >= x2: return background
    alpha = overlay[oy1:oy2, ox1:ox2,3]/255.0
    for c in range(3):
        background[y1:y2, x1:x2,c] = alpha*overlay[oy1:oy2,ox1:ox2,c]+(1-alpha)*background[y1:y2,x1:x2,c]
    return background

def place_target_on_background(background, target_with_obj, scale, rotation, placed_rects):
    tar_h, tar_w = target_with_obj.shape[:2]
    tar_scaled = cv2.resize(target_with_obj, (0,0), fx=scale, fy=scale)
    tar_scaled_h, tar_scaled_w = tar_scaled.shape[:2]
    if tar_scaled.shape[2]==3: tar_scaled = cv2.cvtColor(tar_scaled, cv2.COLOR_BGR2BGRA)
    angle_rad = np.radians(rotation)
    cos_val = abs(np.cos(angle_rad))
    sin_val = abs(np.sin(angle_rad))
    max_w = int(np.ceil(tar_scaled_w*cos_val+tar_scaled_h*sin_val))
    max_h = int(np.ceil(tar_scaled_w*sin_val+tar_scaled_h*cos_val))
    expanded_tar = np.zeros((max_h,max_w,4), dtype=np.uint8)
    x_offset_canvas = (max_w - tar_scaled_w)//2
    y_offset_canvas = (max_h - tar_scaled_h)//2
    y1 = max(0,y_offset_canvas)
    y2 = min(max_h, y_offset_canvas+tar_scaled_h)
    x1 = max(0,x_offset_canvas)
    x2 = min(max_w, x_offset_canvas+tar_scaled_w)
    oy1, oy2 = y1 - y_offset_canvas, y2 - y_offset_canvas
    ox1, ox2 = x1 - x_offset_canvas, x2 - x_offset_canvas
    if y2>y1 and x2>x1:
        expanded_tar[y1:y2,x1:x2] = tar_scaled[oy1:oy2,ox1:ox2]
    M = cv2.getRotationMatrix2D((max_w//2,max_h//2), rotation,1)
    tar_rotated = cv2.warpAffine(expanded_tar, M, (max_w,max_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

    bg_h,bg_w = background.shape[:2]
    max_attempts = 200
    for _ in range(max_attempts):
        x_offset = random.randint(0, max(0, bg_w-max_w))
        y_offset = random.randint(0, max(0, bg_h-max_h))
        new_rect = (x_offset,y_offset,max_w,max_h)
        if all(not check_overlap(new_rect,r) for r in placed_rects):
            break
    else:
        return None,None,None,None,None,None,None,None # 放置失败
    placed_rects.append(new_rect)
    background = overlay_transparent(background, tar_rotated, x_offset, y_offset)
    return background, (x_offset,y_offset,scale,rotation,max_w,max_h,tar_w,tar_h)

def generate_dataset(output_dir, target_images, background_images, object_images, num_samples=100):
    if not all([target_images, background_images, object_images]):
        print("错误: 缺少图像数据")
        return
    class_to_idx = {cls: idx for idx, cls in enumerate(sorted(set([obj[1] for obj in object_images])))}
    generated, failed = 0,0
    temp_dir = os.path.join(output_dir, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    print(f"开始生成 {num_samples} 个样本...")
    while generated<num_samples and failed<num_samples*5:
        bg = random.choice(background_images).copy()
        if random.random()<0.5:
            if random.random()<0.5: bg=add_random_color_patches(bg)
            else: bg=add_random_noise(bg, random.choice(['gaussian','salt_pepper']))
        placed_rects=[]
        labels=[]
        valid_combinations=0
        for _ in range(random.randint(1,5)):
            tar = random.choice(target_images).copy()
            obj, obj_cls = random.choice(object_images)
            cls_idx = class_to_idx[obj_cls]
            tar_with_obj, (tar_bbox_x, tar_bbox_y, tar_bbox_w, tar_bbox_h) = place_object_on_target_center(tar, obj)
            scale = random.uniform(0.6,1.2)
            rotation = random.uniform(-180,180)
            res = place_target_on_background(bg, tar_with_obj, scale, rotation, placed_rects)
            if res[0] is None: continue
            bg, (x_offset,y_offset,scale,rotation,max_w,max_h,tar_original_w,tar_original_h) = res
            scale_x = max_w/tar_original_w
            scale_y = max_h/tar_original_h
            global_bbox_x = tar_bbox_x*scale_x + x_offset
            global_bbox_y = tar_bbox_y*scale_y + y_offset
            global_bbox_w = tar_bbox_w*scale_x
            global_bbox_h = tar_bbox_h*scale_y
            bbox_x_norm = global_bbox_x/1280
            bbox_y_norm = global_bbox_y/1280
            bbox_w_norm = global_bbox_w/1280
            bbox_h_norm = global_bbox_h/1280
            if not (0<=bbox_x_norm<=1 and 0<=bbox_y_norm<=1 and 0<bbox_w_norm<=1 and 0<bbox_h_norm<=1): continue
            labels.append((cls_idx,(bbox_x_norm,bbox_y_norm,bbox_w_norm,bbox_h_norm)))
            valid_combinations+=1
        if valid_combinations>0:
            img_name = f"image_{generated}.jpg"
            label_name = f"image_{generated}.txt"
            cv2.imwrite(os.path.join(temp_dir,img_name), bg)
            with open(os.path.join(temp_dir,label_name),"w") as f:
                for cls_idx,bbox in labels:
                    f.write(f"{cls_idx} {' '.join(map(str,bbox))}\n")
            generated+=1
            if generated%50==0: print(f"已生成 {generated}/{num_samples} 个样本")
        else: failed+=1
    if generated>0:
        split_dataset(temp_dir, output_dir)
        shutil.rmtree(temp_dir)
        generate_yaml_file(output_dir,class_to_idx)
        print(f"完成: 生成 {generated} 个样本, 失败 {failed} 次")
    else: print("错误: 未生成样本")

def split_dataset(temp_dir, output_dir, train_ratio=0.8, val_ratio=0.2):
    files=[f for f in os.listdir(temp_dir) if f.endswith('.jpg')]
    random.shuffle(files)
    train_size=int(len(files)*train_ratio)
    train_files = files[:train_size]
    val_files = files[train_size:]
    for f in train_files:
        shutil.move(os.path.join(temp_dir,f), os.path.join(output_dir,"images/train",f))
        shutil.move(os.path.join(temp_dir,f.replace('.jpg','.txt')), os.path.join(output_dir,"labels/train",f.replace('.jpg','.txt')))
    for f in val_files:
        shutil.move(os.path.join(temp_dir,f), os.path.join(output_dir,"images/val",f))
        shutil.move(os.path.join(temp_dir,f.replace('.jpg','.txt')), os.path.join(output_dir,"labels/val",f.replace('.jpg','.txt')))
    print(f"数据集划分完成: 训练集 {len(train_files)}, 验证集 {len(val_files)}")

def generate_yaml_file(output_dir, class_to_idx):
    yaml_data = {
        "train":"images/train",
        "val":"images/val",
        "nc":len(class_to_idx),
        "names":list(class_to_idx.keys()),
        "author":"auto-generated by dataset generator",
        "date":datetime.now().strftime("%Y-%m-%d"),
        "version":"1.0",
        "description":"YOLOv11m training dataset"
    }
    yaml_path = os.path.join(output_dir,"data.yaml")
    with open(yaml_path,'w',encoding='utf-8') as f:
        yaml.dump(yaml_data,f,sort_keys=False)
    print(f"已生成YOLO格式配置文件: {yaml_path}")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="dataset")
    parser.add_argument("--target_dir", type=str, default="targets")
    parser.add_argument("--background_dir", type=str, default="backgrounds")
    parser.add_argument("--object_dir", type=str, default="objects")
    parser.add_argument("--num_samples", type=int, default=100)
    args = parser.parse_args()

    create_directories(args.output_dir)
    tar_imgs, bg_imgs, obj_imgs = load_images(args.target_dir, args.background_dir, args.object_dir)
    if not tar_imgs or not bg_imgs or not obj_imgs:
        print("错误: 图像不足")
    else:
        generate_dataset(args.output_dir, tar_imgs, bg_imgs, obj_imgs, args.num_samples)
        print(f"结果保存至: {args.output_dir}")
