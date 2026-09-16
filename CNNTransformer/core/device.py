import torch


class Device:
    """Explicit device selection; no silent fallback after a failed training step."""

    def __init__(self, name: str = "auto"):
        mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        available = {"cpu": True, "mps": mps, "cuda": torch.cuda.is_available()}
        if name == "auto":
            name = "mps" if mps else "cuda" if available["cuda"] else "cpu"
        if not available.get(name, False):
            raise RuntimeError(
                f"Device {name!r} is unavailable; choose cpu or install a compatible PyTorch build."
            )
        self.value = torch.device(name)

    def __str__(self) -> str:
        return str(self.value)
