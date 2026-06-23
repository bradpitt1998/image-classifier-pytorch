"""
Single image inference.
Usage: python infer.py --checkpoint checkpoints/best.pt --image path/to/img.jpg
"""

import argparse, torch
from PIL import Image
import torchvision.transforms as T
from model import get_model, CIFAR10_CLASSES
from dataset import CIFAR_MEAN, CIFAR_STD


def get_transform():
    return T.Compose(
        [
            T.Resize((32, 32)),
            T.ToTensor(),
            T.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_name = ckpt.get("model_name", "resnet18")
    model = get_model(model_name, 10, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    img = Image.open(args.image).convert("RGB")
    x = get_transform()(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        topk = probs.topk(args.topk)

    for i, (p, idx) in enumerate(zip(topk.values, topk.indices)):
        print(f"{i + 1}. {CIFAR10_CLASSES[idx]}  {p.item():.4f}")


if __name__ == "__main__":
    main()
