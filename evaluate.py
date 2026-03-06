import os
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from data.datamodule import DataConfig, create_dataloaders
from models.resnet import build_resnet18

# CIFAR-10 class names
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device = {device}")

    # ----- paths -----
    ckpt_path = Path("outputs/checkpoints/best.pt")
    out_dir = Path("outputs/eval")
    err_dir = out_dir / "error_cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    err_dir.mkdir(parents=True, exist_ok=True)

    # ----- data -----
    # 评估时不需要太多 worker，稳一点
    cfg = DataConfig(batch_size=256, num_workers=2, data_dir="./datasets")
    _, test_loader = create_dataloaders(cfg)

    # ----- model -----
    model = build_resnet18(num_classes=10).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # ----- eval -----
    all_preds = []
    all_labels = []
    all_probs = []  # max prob for predicted class
    all_images = [] # store a small subset for visualization

    softmax = torch.nn.Softmax(dim=1)

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            probs = softmax(logits)

            pred = probs.argmax(dim=1).cpu().numpy()
            maxp = probs.max(dim=1).values.cpu().numpy()

            all_preds.append(pred)
            all_labels.append(y.numpy())
            all_probs.append(maxp)

            # 只存 CPU tensor，避免占显存
            all_images.append(x.cpu())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    all_images = torch.cat(all_images, dim=0)  # [10000, 3, 32, 32]

    # ----- overall acc -----
    acc = (all_preds == all_labels).mean()
    print(f"[Result] overall acc = {acc:.4f}")

    # ----- per-class acc -----
    per_class_acc = []
    for c in range(10):
        idx = (all_labels == c)
        per_acc = (all_preds[idx] == all_labels[idx]).mean()
        per_class_acc.append(per_acc)
    per_class_acc = np.array(per_class_acc)

    # save per-class acc text
    txt_path = out_dir / "per_class_accuracy.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"overall_acc\t{acc:.4f}\n\n")
        for i, name in enumerate(CLASSES):
            f.write(f"{name}\t{per_class_acc[i]:.4f}\n")
    print(f"[Saved] per-class accuracy -> {txt_path}")

    # ----- confusion matrix -----
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(10)))

    fig = plt.figure(figsize=(9, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("CIFAR-10 Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(CLASSES))
    plt.xticks(tick_marks, CLASSES, rotation=45, ha="right")
    plt.yticks(tick_marks, CLASSES)

    # numbers in cells
    thresh = cm.max() * 0.6
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            plt.text(j, i, str(v),
                     ha="center", va="center",
                     color="white" if v > thresh else "black",
                     fontsize=8)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()

    cm_path = out_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)
    print(f"[Saved] confusion matrix -> {cm_path}")

    # ----- top-k error cases visualization -----
    wrong_idx = np.where(all_preds != all_labels)[0]
    if len(wrong_idx) == 0:
        print("[Info] No wrong predictions found (unlikely).")
        return

    # 按“模型自信但错得离谱”（pred prob 最大）排序，取前 25 个
    wrong_probs = all_probs[wrong_idx]
    topk = 25 if len(wrong_idx) >= 25 else len(wrong_idx)
    top_wrong = wrong_idx[np.argsort(-wrong_probs)[:topk]]

    # 反标准化（如果你在 datamodule 里做了 Normalize，这里会更好看）
    # 由于你当前 datamodule 可能没有 Normalize，这里保持原样显示即可。
    imgs = all_images[top_wrong]  # [K,3,32,32]

    fig = plt.figure(figsize=(10, 10))
    cols = 5
    rows = int(np.ceil(topk / cols))

    for k in range(topk):
        idx = top_wrong[k]
        img = imgs[k].permute(1, 2, 0).numpy()  # HWC
        img = np.clip(img, 0, 1)

        true_name = CLASSES[all_labels[idx]]
        pred_name = CLASSES[all_preds[idx]]
        conf = all_probs[idx]

        ax = plt.subplot(rows, cols, k + 1)
        ax.imshow(img)
        ax.set_title(f"T:{true_name}\nP:{pred_name}\n{conf:.2f}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    err_path = err_dir / "top_wrong_25.png"
    plt.savefig(err_path, dpi=200)
    plt.close(fig)
    print(f"[Saved] top wrong cases -> {err_path}")

    print("[Done] Evaluation finished.")

if __name__ == "__main__":
    main()