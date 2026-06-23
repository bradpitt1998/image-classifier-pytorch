"""
Train CIFAR-10 image classifier.
Usage: python train.py --model resnet18 --epochs 30 --batch-size 128
"""

import argparse, random, time, os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from model import get_model, CIFAR10_CLASSES
from dataset import get_dataloaders
from utils import accuracy, save_checkpoint
from config import Config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device(pref):
    if pref == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_acc, n = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        total_acc += accuracy(out, y) * y.size(0)
        n += y.size(0)
    return total_loss / n, total_acc / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_acc, n = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        total_loss += loss.item() * y.size(0)
        total_acc += accuracy(out, y) * y.size(0)
        n += y.size(0)
    return total_loss / n, total_acc / n


def main():
    cfg = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=cfg.model, choices=["simplecnn", "resnet18", "resnet34"]
    )
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--data-root", default=cfg.data_root)
    parser.add_argument("--output-dir", default=cfg.output_dir)
    parser.add_argument("--pretrained", action="store_true", default=cfg.pretrained)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    args = parser.parse_args()

    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"Device: {device}")

    train_loader, test_loader = get_dataloaders(
        args.data_root, args.batch_size, cfg.num_workers
    )
    model = get_model(args.model, num_classes=10, pretrained=args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=True,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - start
        print(
            f"Epoch {epoch}/{args.epochs}  {elapsed:.1f}s  train loss {tr_loss:.4f} acc {tr_acc:.3f}  "
            f"val loss {te_loss:.4f} acc {te_acc:.3f}  lr {scheduler.get_last_lr()[0]:.5f}"
        )
        if te_acc > best_acc:
            best_acc = te_acc
            save_checkpoint(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "classes": CIFAR10_CLASSES,
                    "model_name": args.model,
                },
                os.path.join(args.output_dir, "best.pt"),
            )
            print(f"  -> saved best {best_acc:.4f}")

    print(f"Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    main()
