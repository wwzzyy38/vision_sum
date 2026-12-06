import os
import cv2

def crop_images_with_fixed_yolo_labels(base_folder):
    """
    遍历指定文件夹下的所有子文件夹，根据固定的YOLO格式标注裁剪图片。
    """
    # 图片尺寸
    image_width = 640
    image_height = 480

    # 固定的YOLO格式标注
    x_center = 0.512500
    y_center = 0.479167
    width = 0.468750
    height = 0.633333

    # 遍历文件夹
    for subdir, dirs, files in os.walk(base_folder):
        for file in files:
            # 检查是否为图片文件
            if file.endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(subdir, file)

                # 读取图片
                image = cv2.imread(image_path)
                if image is None:
                    print(f"无法读取图片：{image_path}")
                    continue

                # 计算裁剪区域
                x1 = int((x_center - width / 2) * image_width)
                y1 = int((y_center - height / 2) * image_height)
                x2 = int((x_center + width / 2) * image_width)
                y2 = int((y_center + height / 2) * image_height)

                # 确保裁剪区域在图片范围内
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(image_width, x2)
                y2 = min(image_height, y2)

                # 裁剪图片
                cropped_image = image[y1:y2, x1:x2]

                # 保存裁剪后的图片
                cropped_image_path = os.path.join(subdir, f"cropped_{file}")
                cv2.imwrite(cropped_image_path, cropped_image)
                print(f"裁剪并保存图片：{cropped_image_path}")

if __name__ == "__main__":
    # 指定文件夹路径
    base_folder = "./"  # 替换为你的文件夹路径
    crop_images_with_fixed_yolo_labels(base_folder)