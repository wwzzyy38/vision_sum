import os

from ultralytics import YOLO


def main():
    best_ckpt = "/home/airhust/craic/runs/detect/0402/weights/best.pt"
    if not os.path.exists(best_ckpt):
        raise FileNotFoundError(f"未找到权重：{best_ckpt}")
    model = YOLO(best_ckpt)

    data_yaml = "./dataset/data.yaml"
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"未找到数据集配置：{data_yaml}")

    model.train(
        data=data_yaml,
        epochs=100,
        patience=15,
        batch=12,
        imgsz=640,
        device="0",
        workers=8,  # 可以调到16
        cache=False,  # 看看能不能true
        # 增强策略
        degrees=5.0,  # 可以调比较高
        perspective=0.001,
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.6,
        erasing=0.6,
        mosaic=1.0,
        mixup=0.0,
        # 输出控制
        project="",
        name="0403_fix_cls_jump1",
        exist_ok=False,
        save=True,
        save_period=10,
        val=True,
        split="val",
        plots=True,  # 🔑 改回 True，生成 labels.jpg
        # 训练策略
        optimizer="SGD",  # 🔑 显式指定，防止 auto 覆盖学习率
        verbose=True,
        seed=0,
        deterministic=False,
        cos_lr=True,
        amp=True,
        resume=False,
        close_mosaic=10,
        # 推理与验证阈值
        iou=0.6,
        max_det=100,
        # 学习率与损失权重（核心修复）
        lr0=0.002,  # 🔑 进一步降低，抵消缩放后实际≈0.002
        momentum=0.937,
        weight_decay=0.001,
        warmup_epochs=1.0,
        nbs=12,
        box=7.5,
        cls=3.0,  # 🔑 强化分类
        dfl=0.1,  # 🔑 合成数据降低权重
    )


if __name__ == "__main__":
    main()
