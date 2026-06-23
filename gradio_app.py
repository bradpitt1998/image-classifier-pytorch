"""
Gradio demo for CIFAR-10 image classifier.
Run locally: python gradio_app.py --checkpoint checkpoints/best.pt
Run on HF Spaces: set checkpoint path in repo or download on startup.

Requires: pip install gradio pillow torch torchvision
"""

import argparse, torch
from PIL import Image
import torchvision.transforms as T
import gradio as gr

# import local model definition; fallback to inline if run standalone
try:
    from model import get_model, CIFAR10_CLASSES
except ImportError:
    import torch.nn as nn, torchvision.models as models

    CIFAR10_CLASSES = [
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

    def get_model(name="resnet18", num_classes=10, pretrained=False):
        if name == "simplecnn":
            raise NotImplementedError("Use repo model.py for SimpleCNN")
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m


mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)
tf = T.Compose([T.Resize((32, 32)), T.ToTensor(), T.Normalize(mean, std)])


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    name = ckpt.get("model_name", "resnet18")
    classes = ckpt.get("classes", CIFAR10_CLASSES)
    model = get_model(name, len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, classes


def predict(img_pil, model, classes, device, topk=5):
    x = tf(img_pil.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0]
    vals, idx = p.topk(min(topk, len(classes)))
    return {classes[i]: float(v) for v, i in zip(vals, idx)}


def build_demo(ckpt_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(ckpt_path, device)

    def infer(img):
        return predict(img, model, classes, device)

    demo = gr.Interface(
        fn=infer,
        inputs=gr.Image(type="pil", label="Upload 32x32 or any size image"),
        outputs=gr.Label(num_top_classes=3, label="Prediction"),
        title="CIFAR-10 Image Classifier",
        description="PyTorch ResNet18 / SimpleCNN trained on CIFAR-10. Classes: airplane automobile bird cat deer dog frog horse ship truck. Upload an image to classify.",
        examples=[],  # add example image paths if desired
        allow_flagging="never",
    )
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--share", action="store_true", help="gradio share link")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    demo = build_demo(args.checkpoint)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)
