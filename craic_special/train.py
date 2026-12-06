
import os
from ultralytics import YOLO


def main():
    # 从 yolo26m.pt 重新开始训练（非 resume），重点抑制类别跳变
    base_ckpt = '/home/airhust/craic/craic/yolo26m.pt'
    if not os.path.exists(base_ckpt):
        raise FileNotFoundError(f'未找到权重: {base_ckpt}')
    model = YOLO(base_ckpt)

    data_yaml = './dataset/data.yaml'
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f'未找到数据集配置: {data_yaml}')

    model.train(
        data=data_yaml,
        epochs=120,
        patience=30,
        batch=20,
        imgsz=640,
        device='0',
        workers=12,
        cache=False,

        # 增强策略：几何扰动进一步收紧，优先分类稳定
        degrees=2.0,
        translate=0.02,
        scale=0.12,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.006,
        hsv_s=0.22,
        hsv_v=0.16,
        mosaic=0.05,
        close_mosaic=20,
        mixup=0.0,
        erasing=0.0,
        label_smoothing=0.03,

        # 输出控制
        project='/home/airhust/craic/runs/detect',
        name='0421_yolo26m',
        exist_ok=False,
        save=True,
        save_period=5,
        val=True,
        split='val',
        plots=True,

        # 训练策略
        pretrained=True,
        optimizer='SGD',
        verbose=True,
        seed=42,
        deterministic=True,
        cos_lr=True,
        amp=False,
        resume=False,
        freeze=0,

        # 推理与验证阈值
        iou=0.65,
        max_det=100,

        # 学习率与损失权重：降低峰值冲击，提升分类稳定性
        lr0=0.003,
        lrf=0.05,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.02,
        box=5.0,
        cls=2.2,
        dfl=1.3,

    )


if __name__ == '__main__':
    main()
