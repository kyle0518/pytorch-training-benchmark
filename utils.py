import math
import multiprocessing as mp

import psutil
import torch
import torchvision.models
import torchvision.transforms.v2 as v2
from torch.utils.data import DataLoader
from torchvision import datasets

MODELS = {
    "resnet": "resnet50",
    "swintransformer": "swin_v2_t",
    "vit": "vit_b_16",
}


def _device(device):
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def get_data_loader(batch_size, *, device=None, workers=None, batches=None):
    device = _device(device)
    if workers is None:
        workers = get_num_workers(device)
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    dataset = datasets.FakeData(
        size=10000 if batches is None else batches * batch_size,
        image_size=(3, 224, 224),
        num_classes=10,
        transform=transform,
    )
    # The default prefetch_factor is None for a synchronous loader and 2
    # for worker processes. Passing an explicit 2 with zero workers fails.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        timeout=60 if workers else 0,
        drop_last=True,
    )


def get_batch_size(task, device=None):
    device = _device(device)
    if device.type == "cpu":
        return 8

    # Approximate activation budget, not a guarantee of available memory.
    memory_mb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
    budget = memory_mb * (0.5 if memory_mb <= 12 * 1024 else 0.6)
    per_sample = {"resnet": 50, "swintransformer": 120, "vit": 100}
    estimate = max(1, min(int(budget / per_sample[task]), 128))
    return 2 ** int(math.log2(estimate))


def get_num_workers(device=None):
    device = _device(device)
    # CPU training already uses a thread pool. Avoid extra worker processes
    # by default, especially in environments without shared-memory IPC.
    if device.type == "cpu":
        return 0
    # A single-device run should not scale its workers with other GPUs.
    cores = max(0, mp.cpu_count() - 2)
    memory_limit = psutil.virtual_memory().available // (512 * 1024 ** 2)
    return min(cores, memory_limit, 8)


def get_model(task, compile_model=False, *, device='cpu'):
    model = getattr(torchvision.models, MODELS[task])(weights=None).to(device)
    if compile_model:
        model = torch.compile(model, mode="reduce-overhead", fullgraph=True)
    return model


def get_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)


def get_criterion():
    return torch.nn.CrossEntropyLoss()
