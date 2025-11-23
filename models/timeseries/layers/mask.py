import torch


class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.tril(torch.ones(mask_shape, dtype=torch.bool)).to(device)

    @property
    def mask(self):
        return self._mask