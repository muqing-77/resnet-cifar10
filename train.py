# train.py
import os
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import yaml
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

# ====== Your project modules ======
from data.datamodule import DataConfig, create_dataloaders

# models import: try a few common patterns to match your repo
def build_model(num_classes: int) -> nn.Module:
    """
    Try to build resnet from your repo in a robust way.
    Modify here if your model builder has a different name.
    """
    # 1) models/resnet.py with build_resnet(...)
    try:
        from models.resnet import build_resnet  # type: ignore
        return build_resnet(num_classes=num_classes)
    except Exception:
        pass

    # 2) root resnet.py with build_resnet(...)
    try:
        from resnet import build_resnet  # type: ignore
        return build_resnet(num_classes=num_classes)
    except Exception:
        pass

    # 3) torchvision fallback (always works)
    from torchvision.models import resnet18
    m = resnet18(num_classes=num_classes)
    return m


# ====== TensorBoard: safe optional ======
class DummyWriter:
    def add_scalar(self, *args, **kwargs):  # noqa
        return
    def flush(self):  # noqa
        return
    def close(self):  # noqa
        return

def make_writer(log_dir: Path):
    """
    TensorBoard writer that NEVER crashes training.
    If import fails, we fall back to DummyWriter.
    """
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore
        return SummaryWriter(log_dir=str(log_dir))
    except Exception as e:
        print(f"[Warn] TensorBoard not available, fallback to CSV-only. Reason: {e}")
        return DummyWriter()


# ====== helpers ======
def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean().item()

def save_yaml(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)

def append_csv(path: Path, header: str, row: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8") as f:
        if new_file:
            f.write(header + "\n")
        f.write(row + "\n")


# ====== config ======
@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 5
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    batch_size: int = 256
    num_workers: int = 0
    data_dir: str = "./datasets"
    num_classes: int = 10
    amp: bool = True
    log_every: int = 50

def load_config(cfg_path: Path) -> TrainConfig:
    cfg = TrainConfig()
    if not cfg_path.exists():
        print(f"[Warn] config file not found: {cfg_path}, using defaults.")
        return cfg

    with cfg_path.open("r", encoding="utf-8") as f:
        y = yaml.safe_load(f) or {}

    # Support your default.yaml style
    # seed
    if "seed" in y:
        cfg.seed = int(y["seed"])

    # data section
    data = y.get("data", {})
    cfg.data_dir = str(data.get("data_dir", cfg.data_dir))
    cfg.batch_size = int(data.get("batch_size", cfg.batch_size))
    cfg.num_workers = int(data.get("num_workers", cfg.num_workers))

    # model section
    model = y.get("model", {})
    cfg.num_classes = int(model.get("num_classes", cfg.num_classes))

    # train section
    tr = y.get("train", {})
    cfg.epochs = int(tr.get("epochs", cfg.epochs))
    cfg.lr = float(tr.get("lr", cfg.lr))
    cfg.momentum = float(tr.get("momentum", cfg.momentum))
    cfg.weight_decay = float(tr.get("weight_decay", cfg.weight_decay))
    cfg.amp = bool(tr.get("amp", cfg.amp))
    cfg.log_every = int(tr.get("log_every", cfg.log_every))

    return cfg


def set_seed(seed: int) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler],
    log_every: int = 50,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for step, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        acc = accuracy(logits.detach(), y)

        total_loss += loss.item()
        total_acc += acc
        n_batches += 1

        if log_every > 0 and step % log_every == 0:
            print(f"  step {step}/{len(loader)}  loss={loss.item():.4f}  acc={acc:.4f}")

    return total_loss / max(1, n_batches), total_acc / max(1, n_batches)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        acc = accuracy(logits, y)
        total_loss += loss.item()
        total_acc += acc
        n_batches += 1

    return total_loss / max(1, n_batches), total_acc / max(1, n_batches)


def main():
    root = Path(__file__).resolve().parent
    cfg_path = root / "configs" / "default.yaml"
    cfg = load_config(cfg_path)

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device = {device}")

    # outputs
    out_dir = root / "outputs"
    ckpt_dir = out_dir / "checkpoints"
    log_dir = root / "runs" / f"resnet_cifar10_{int(time.time())}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # save resolved config
    save_yaml(out_dir / "resolved_config.yaml", cfg.__dict__)
    print(f"[Info] logdir = {log_dir}")

    writer = make_writer(log_dir)
    metrics_csv = out_dir / "metrics.csv"

    # data
    data_cfg = DataConfig(
        data_dir=cfg.data_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    train_loader, val_loader = create_dataloaders(data_cfg)

    # model
    model = build_model(num_classes=cfg.num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=True,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    scaler = torch.cuda.amp.GradScaler() if (device.type == "cuda" and cfg.amp) else None

    best_acc = -1.0

    header = "epoch,train_loss,train_acc,val_loss,val_acc,lr"
    for epoch in range(1, cfg.epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"\nEpoch {epoch}/{cfg.epochs}  lr={lr_now:.6f}")
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, log_every=cfg.log_every
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # console
        print(f"[Epoch {epoch:03d}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        # CSV (always works)
        row = f"{epoch},{train_loss:.6f},{train_acc:.6f},{val_loss:.6f},{val_acc:.6f},{lr_now:.8f}"
        append_csv(metrics_csv, header, row)

        # TensorBoard (safe)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("acc/train", train_acc, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        writer.add_scalar("lr", lr_now, epoch)
        writer.flush()

        # save last
        last_path = ckpt_dir / "last.pt"
        torch.save(
            {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_acc": best_acc},
            last_path,
        )

        # save best
        if val_acc > best_acc:
            best_acc = val_acc
            best_path = ckpt_dir / "best.pt"
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_acc": best_acc},
                best_path,
            )
            print(f"[Info] New best acc: {best_acc:.4f} saved to {best_path}")

        scheduler.step()

    writer.close()
    print(f"\n[Done] best_acc={best_acc:.4f}")
    print(f"[Saved] metrics -> {metrics_csv}")


if __name__ == "__main__":
    main()