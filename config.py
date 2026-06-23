from dataclasses import dataclass


@dataclass
class Config:
    model: str = "resnet18"  # simplecnn | resnet18 | resnet34
    pretrained: bool = True
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    scheduler: str = "cosine"  # cosine | step
    data_root: str = "./data"
    output_dir: str = "./checkpoints"
    num_workers: int = 4
    device: str = "cuda"  # auto fallback to cpu
    seed: int = 42
