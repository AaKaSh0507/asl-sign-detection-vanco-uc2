"""CPU/GPU auto-detection. Lazy-imports torch so importing this module is cheap."""
from __future__ import annotations


def select_device(requested: str = "auto") -> str:
    """Resolve a device string for ultralytics/torch.

    requested:
      "auto"  -> "cuda:0" if a CUDA GPU is available, else "mps" on Apple
                  Silicon, else "cpu".
      "cpu" / "cuda" / "cuda:0" / "mps" / "0" -> passed through (validated).

    Returns a string ultralytics accepts (e.g. "cpu", "cuda:0", "mps", "0").
    """
    req = (requested or "auto").strip().lower()

    try:
        import torch  # lazy: only needed at runtime, not for --help
    except Exception:
        # torch missing (e.g. during --help in a bare env): default to cpu.
        return "cpu"

    if req == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    # Explicit request: sanity-check availability, fall back gracefully.
    if req.startswith("cuda") or req.isdigit():
        if torch.cuda.is_available():
            return req if req.startswith("cuda") else f"cuda:{req}"
        print(f"[device] CUDA requested ('{requested}') but unavailable; using CPU.")
        return "cpu"
    if req == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        print("[device] MPS requested but unavailable; using CPU.")
        return "cpu"
    return "cpu"


def device_summary(device: str) -> str:
    """Human-readable one-liner describing the resolved device (for logs/overlay)."""
    try:
        import torch
    except Exception:
        return f"{device} (torch not installed)"
    if device.startswith("cuda"):
        idx = 0
        if ":" in device:
            idx = int(device.split(":")[1])
        try:
            return f"{device} ({torch.cuda.get_device_name(idx)})"
        except Exception:
            return device
    if device == "mps":
        return "mps (Apple Silicon GPU)"
    return "cpu"
