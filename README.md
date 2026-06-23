# Image Classifier – PyTorch CIFAR-10

Full PyTorch project scaffold: train + eval + infer + Gradio + Colab.

**GitHub:** https://github.com/bradpitt1998/image-classifier-pytorch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bradpitt1998/image-classifier-pytorch/blob/main/colab_demo.ipynb)

**Colab one-click GitHub:** https://colab.research.google.com/github/bradpitt1998/image-classifier-pytorch/blob/main/colab_demo.ipynb

**Colab gist mirror:** https://colab.research.google.com/gist/bradpitt1998/72e5c1670d6ed969c990a827ec216a29
Gist: https://gist.github.com/bradpitt1998/72e5c1670d6ed969c990a827ec216a29

## Structure
```
image_classifier/
  model.py       – SimpleCNN and ResNet18/34 wrappers, 10 classes
  dataset.py     – CIFAR-10 loaders with RandAugment
  train.py       – training loop, cosine scheduler, checkpointing
  eval.py        – test set evaluation with per-class accuracy
  infer.py       – single image prediction
  utils.py       – accuracy, checkpoint save/load
  config.py      – dataclass defaults
  gradio_app.py  – Gradio UI for HF Spaces / local demo
  demo.ipynb     – local Jupyter demo
  colab_demo.ipynb – Colab ready with ImageFolder + fine-tune cells
  colab_train.py – single-file Colab script
  requirements.txt , requirements_spaces.txt
  README_HF_spaces.md – HF Spaces metadata template
```

## Setup
```bash
cd ~/image_classifier
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Train
```bash
python train.py --model resnet18 --epochs 30 --batch-size 128 --pretrained
# or simple CNN from scratch:
python train.py --model simplecnn --no-pretrained --epochs 50
```
Saves best checkpoint to `checkpoints/best.pt`. CIFAR-10 auto-downloads to `./data`.

Classes: airplane automobile bird cat deer dog frog horse ship truck

Expected accuracy:
- SimpleCNN ~78-82% after 50 epochs
- ResNet18 pretrained ~93-95% after 30 epochs
- ResNet18 from scratch ~88-90%

## Evaluate
```bash
python eval.py --checkpoint checkpoints/best.pt
```

## Infer
```bash
python infer.py --checkpoint checkpoints/best.pt --image test.jpg --topk 3
```

## Custom ImageFolder
To switch from CIFAR-10 to your own folders, edit `dataset.py`:
replace `torchvision.datasets.CIFAR10` with `ImageFolder(root, transform=...)`
expected layout:
```
data/
  train/class_a/...  train/class_b/...
  val/class_a/...    val/class_b/...
```
Update `num_classes` in model.py and classes list.

## Gradio demo
```bash
pip install gradio
python gradio_app.py --checkpoint checkpoints/best.pt --share
```
Opens local UI at http://localhost:7860 , `--share` creates public gradio.live link.

Files for Hugging Face Spaces:
- `gradio_app.py` – Gradio Interface loading checkpoint, top-3 label output
- `requirements_spaces.txt` – cpu torch + gradio deps
- `README_HF_spaces.md` – rename to README.md in Space repo for metadata (sdk gradio, etc.)

To deploy to HF Spaces:
1. Create new Space → Gradio SDK
2. Upload `gradio_app.py`, `model.py`, `checkpoints/best.pt`, `requirements.txt` (or requirements_spaces.txt renamed), and Space README
3. Space auto-builds and serves UI.

## Colab
One-click notebook includes CIFAR-10 train, ImageFolder variant cell 9b, and one-click custom zip fine-tune cell 9c. See badge above.

## Notes
- Uses SGD + momentum 0.9, wd 5e-4, cosine LR, RandAugment.
- Device auto-selects cuda if available else cpu.
- Checkpoint contains model state, optimizer, epoch, best_acc, classes, model_name.
