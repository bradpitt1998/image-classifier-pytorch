"""
Evaluate saved checkpoint on CIFAR-10 test set.
Usage: python eval.py --checkpoint checkpoints/best.pt
"""

import argparse, torch
import torch.nn as nn
from model import get_model, CIFAR10_CLASSES
from dataset import get_dataloaders
from utils import accuracy


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_name = ckpt.get("model_name", "resnet18")
    model = get_model(model_name, num_classes=10, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    _, test_loader = get_dataloaders(args.data_root, args.batch_size, num_workers=4)
    criterion = nn.CrossEntropyLoss()
    total, correct, loss_sum = 0, 0, 0.0
    class_correct = [0] * 10
    class_total = [0] * 10

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += criterion(out, y).item() * y.size(0)
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for i in range(10):
            mask = y == i
            class_correct[i] += (pred[mask] == i).sum().item()
            class_total[i] += mask.sum().item()

    print(f"Test loss {loss_sum / total:.4f}  acc {correct / total:.4f}")
    for i, name in enumerate(CIFAR10_CLASSES):
        acc = class_correct[i] / class_total[i] if class_total[i] else 0
        print(f"  {name:12s} {acc:.3f}")


if __name__ == "__main__":
    main()
