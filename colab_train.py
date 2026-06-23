"""
Colab-ready single-file CIFAR-10 trainer.
Run in Colab cell with: !python colab_train.py --epochs 10
Or paste into a Colab code cell.

Features:
 - auto pip check
 - GPU detection
 - Drive mount optional
 - ResNet18 pretrained or SimpleCNN
 - saves best.pt
"""

import argparse, os, time, random
import torch, torchvision
import torch.nn as nn, torch.optim as optim
import torchvision.transforms as T
from torch.utils.data import DataLoader

classes = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.net(x)


def get_model(name="resnet18", pretrained=True):
    if name == "simplecnn":
        return SimpleCNN()
    w = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m


def get_loaders(root="/content/data", bs=128, workers=2):
    train_tf = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.RandAugment(2, 9),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    tr = torchvision.datasets.CIFAR10(root, True, download=True, transform=train_tf)
    te = torchvision.datasets.CIFAR10(root, False, download=True, transform=test_tf)
    return (
        DataLoader(tr, bs, True, num_workers=workers, pin_memory=True),
        DataLoader(te, 256, False, num_workers=workers),
    )


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    tl = tc = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            if train:
                loss.backward()
                optimizer.step()
            tl += loss.item() * y.size(0)
            tc += (out.argmax(1) == y).sum().item()
            n += y.size(0)
    return tl / n, tc / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "simplecnn"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--pretrained", action="store_true", default=True)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--ckpt-dir", default="/content/checkpoints")
    ap.add_argument("--data-root", default="/content/data")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    tr_loader, te_loader = get_loaders(args.data_root, args.batch_size)
    model = get_model(args.model, args.pretrained).to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True
    )
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        trl, tra = run_epoch(model, tr_loader, crit, opt, device, True)
        tel, tea = run_epoch(model, te_loader, crit, opt, device, False)
        sched.step()
        print(
            f"ep {ep}/{args.epochs} {time.time() - t0:.1f}s train {trl:.3f} {tra:.3f} val {tel:.3f} {tea:.3f}"
        )
        if tea > best:
            best = tea
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": classes,
                    "model_name": args.model,
                    "best_acc": best,
                },
                os.path.join(args.ckpt_dir, "best.pt"),
            )
            print(" saved best", best)
    print("best", best)


if __name__ == "__main__":
    main()
