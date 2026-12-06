import os
import shutil

def organize_images_by_name(source_dir, target_dir):
    """
    将源目录中的图片文件按照文件名（不含后缀）创建同名文件夹并移动图片
    
    参数:
        source_dir (str): 源图片目录路径
        target_dir (str): 目标目录路径
    """
    # 确保目标目录存在
    os.makedirs(target_dir, exist_ok=True)
    
    # 遍历源目录中的所有文件
    for filename in os.listdir(source_dir):
        # 获取文件完整路径
        filepath = os.path.join(source_dir, filename)
        
        # 只处理文件（跳过目录）
        if os.path.isfile(filepath):
            # 分离文件名和后缀
            name, ext = os.path.splitext(filename)
            
            # 检查是否是图片文件（可以根据需要扩展支持的格式）
            if ext.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']:
                # 创建目标文件夹路径
                folder_path = os.path.join(target_dir, name)
                
                # 创建文件夹（如果不存在）
                os.makedirs(folder_path, exist_ok=True)
                
                # 移动文件到目标文件夹
                shutil.move(filepath, os.path.join(folder_path, filename))
                
                print(f"已移动 {filename} 到 {folder_path}/")
            else:
                print(f"跳过非图片文件: {filename}")
        else:
            print(f"跳过目录: {filename}")

if __name__ == "__main__":
    # 设置源目录和目标目录
    source_directory = input("请输入源图片目录路径: ").strip()
    target_directory = input("请输入目标目录路径: ").strip()
    
    # 验证路径是否存在
    if not os.path.isdir(source_directory):
        print(f"错误: 源目录 '{source_directory}' 不存在")
    else:
        organize_images_by_name(source_directory, target_directory)
        print("处理完成!")