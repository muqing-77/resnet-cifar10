import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms, datasets

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from models.resnet import build_resnet18

# CIFAR-10 classes
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# 和你 datamodule 里保持一致
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unnormalize(img_tensor):
    """
    把 Normalize 之后的 tensor 恢复成可显示图像
    """
    img = img_tensor.clone().cpu()
    for c in range(3):
        img[c] = img[c] * CIFAR10_STD[c] + CIFAR10_MEAN[c]
    img = img.permute(1, 2, 0).numpy()
    img = np.clip(img, 0, 1)
    return img


def main():
    # 1. 加载模型
    model = build_resnet18(num_classes=10).to(device)
    checkpoint = torch.load("outputs/checkpoints/best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # 2. 选 Grad-CAM 的目标层
    target_layers = [model.layer4[-1]]

    # 3. 准备测试集（注意 transform 要和训练/测试一致）
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_dataset = datasets.CIFAR10(
        root="./datasets",
        train=False,
        download=True,
        transform=transform_test
    )

    save_dir = Path("outputs/gradcam")
    save_dir.mkdir(parents=True, exist_ok=True)

    # 4. 选几张你最关心的类别做可视化
    # 这里先挑 cat / dog / bird 三类，各取若干张
    interested_classes = {2, 3, 5}  # bird, cat, dog
    selected_indices = []

    for idx, (_, label) in enumerate(test_dataset):
        if label in interested_classes:
            selected_indices.append(idx)
        if len(selected_indices) >= 12:
            break

    cam = GradCAM(model=model, target_layers=target_layers)

    for idx in selected_indices:
        input_tensor, label = test_dataset[idx]
        input_batch = input_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_batch)
            pred = torch.argmax(output, dim=1).item()

        grayscale_cam = cam(input_tensor=input_batch)[0]

        rgb_img = unnormalize(input_tensor)
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        # 保存图片
        true_name = CLASSES[label]
        pred_name = CLASSES[pred]
        out_path = save_dir / f"idx{idx}_true_{true_name}_pred_{pred_name}.png"

        Image.fromarray(visualization).save(out_path)
        print(f"Saved: {out_path}")

    print(f"\nGrad-CAM images saved to: {save_dir}")


if __name__ == "__main__":
    main()