import argparse
import time
import sys
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.torch_lecer import PeriodicLECER


def resolve_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False. "
            "Check NVIDIA driver/PyTorch CUDA compatibility."
        )
    return device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atoms", type=int, default=64)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_build={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu_name={torch.cuda.get_device_name(0)}")
        print(f"gpu_capability={torch.cuda.get_device_capability(0)}")

    device = resolve_device(args.device)
    dtype = torch.float32
    model = PeriodicLECER(hidden=32, rank=4, cutoff=3.5, image_range=1).to(
        device=device, dtype=dtype
    )
    z = torch.randint(1, 119, (args.atoms,), device=device)
    pos = torch.rand((args.atoms, 3), device=device, dtype=dtype) * 6.0
    cell = torch.eye(3, device=device, dtype=dtype) * 10.0

    for _ in range(5):
        p = pos.detach().clone().requires_grad_(True)
        e = model(z, p, cell)
        _ = torch.autograd.grad(e, p, create_graph=False)[0]

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    for _ in range(args.steps):
        p = pos.detach().clone().requires_grad_(True)
        e = model(z, p, cell)
        _ = torch.autograd.grad(e, p, create_graph=False)[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    params = sum(p.numel() for p in model.parameters())
    print(f"device={device}")
    print(f"atoms={args.atoms} steps={args.steps}")
    print(f"parameters={params}")
    print(f"seconds={elapsed:.6f}")
    print(f"milliseconds_per_step={1000*elapsed/args.steps:.3f}")
    print(f"atoms_per_second={args.atoms*args.steps/elapsed:.1f}")
    if device.type == "cuda":
        print(f"peak_memory_bytes={torch.cuda.max_memory_allocated(device)}")


if __name__ == "__main__":
    main()
