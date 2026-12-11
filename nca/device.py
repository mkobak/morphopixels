"""Choose where tensors live and computations run: the Apple GPU (mps) or the CPU."""

import torch


def get_device(name: str | torch.device | None = None) -> torch.device:
    """Return the device to use.

    With no argument, prefer the Apple GPU ("mps") and fall back to the CPU.
    Pass a name such as "cpu" to force a device, e.g. to compare results.
    """
    if name is not None:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
