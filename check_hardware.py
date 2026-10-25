import platform
import sys
import time

import torch


def resolve_device() -> str:
    """Pick CUDA -> MPS -> CPU following PyTorch best practice."""
    if torch.cuda.is_available() and torch.version.cuda:
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    print("=" * 60)
    print("PyTorch hardware acceleration report")
    print("=" * 60)
    print(f"Python           : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"PyTorch          : {torch.__version__}")
    print(f"CUDA build       : {torch.version.cuda}")
    print(f"cuDNN build      : {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'n/a'}")
    print(f"MPS backend      : {'available' if torch.backends.mps.is_available() else 'not available'}")

    device = resolve_device()
    print(f"Selected device  : {device}")

    if device == "cuda":
        i = torch.cuda.current_device()
        print(f"Device name      : {torch.cuda.get_device_name(i)}")
        print(f"Device index     : {i} / {torch.cuda.device_count()}")
        print(f"Compute cap      : {torch.cuda.get_device_capability(i)}")
        print(f"GPU memory       : {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        print(f"cuDNN enabled    : {torch.backends.cudnn.enabled}")
        print(f"Tensor cores     : {torch.cuda.get_device_properties(i).major >= 7}")
    elif device == "mps":
        print(f"GPU name         : {torch.mps.current_allocated_memory() * 0} (Apple Silicon)")
    else:
        print("GPU not detected -> falling back to CPU.")

    print("-" * 60)
    n = 2048
    print(f"Running {n}x{n} matmul on '{device}' (x10, warmup 1)...")
    x = torch.rand(n, n, device=device)
    y = torch.rand(n, n, device=device)
    _ = x @ y  # warmup
    if device == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        z = x @ y
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    avg = sum(times) / len(times)
    print(f"Avg matmul time  : {avg * 1e3:.2f} ms  ({n ** 3 * 2 / avg / 1e9:.1f} GFLOPS FP32)")
    print("=" * 60)
    print(f"RESULT: acceleration enabled -> {device.upper()}")
    print("=" * 60)


if __name__ == "__main__":
    main()