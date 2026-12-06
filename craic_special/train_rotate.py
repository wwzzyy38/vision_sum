
import os
from ultralytics import YOLO


def main():
    # 从 yolo26m.pt 重新开始训练（非 resume），针对 real_rotate 数据优先分类稳定
    base_ckpt = '/home/airhust/craic/runs/detect/0425_yolo26m_real_rotate/weights/best.pt'
    if not os.path.exists(base_ckpt):
        raise FileNotFoundError(f'未找到权重: {base_ckpt}')
    model = YOLO(base_ckpt)

    data_yaml = './dataset/data.yaml'
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f'未找到数据集配置: {data_yaml}')

    model.train(
        data=data_yaml,
        epochs=60,
        patience=15,
        batch=32,
        imgsz=640,
        device='0',
        workers=12,
        cache=False,

        # 增强策略：旋转数据场景下进一步收紧几何和颜色扰动
        degrees=1.5,
        translate=0.015,
        scale=0.10,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.005,
        hsv_s=0.18,
        hsv_v=0.12,
        mosaic=0.03,
        close_mosaic=25,
        mixup=0.0,
        erasing=0.0,
        label_smoothing=0.04,

        # 输出控制
        project='/home/airhust/craic/runs/detect',
        name='0717_yolo26m_real_rotate',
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
        amp=True,
        resume=False,
        freeze=0,

        # 推理与验证阈值
        iou=0.65,
        max_det=100,

        # 学习率与损失权重：降低峰值冲击，优先抑制类别跳变
        lr0=0.002,
        lrf=0.05,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=4.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.02,
        box=5.0,
        cls=2.5,
        dfl=1.3,

    )


if __name__ == '__main__':
    main()
