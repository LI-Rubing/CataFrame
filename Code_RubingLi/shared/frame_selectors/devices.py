"""Device for selector helper models. Override with CATAFRAME_SELECTOR_DEVICE."""
import os


def selector_device() -> str:
    import torch
    device = os.environ.get("CATAFRAME_SELECTOR_DEVICE")
    if device:
        return device
    if not torch.cuda.is_available():
        return "cpu"
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return f"cuda:{max(range(len(free)), key=free.__getitem__)}"


def half_dtype(device: str):
    """bf16 on GPUs with compute capability >= 8, fp16 on older GPUs, fp32 on CPU
    (the same rule as vlm.pick_dtype)."""
    import torch
    if not device.startswith("cuda"):
        return torch.float32
    major, _ = torch.cuda.get_device_capability(torch.device(device))
    return torch.bfloat16 if major >= 8 else torch.float16
