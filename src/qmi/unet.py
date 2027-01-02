"""Optional PyTorch 2-D and patch-based 3-D U-Net segmentation baselines (QMI-009/010).

Core patch/slice geometry helpers use NumPy only so they remain testable without PyTorch.
Model training and inference require the optional ``[torch]`` dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util

import numpy as np

from .geometry import Volume, binary_array


def torch_available() -> bool:
    """Return True if PyTorch can be imported in the active environment."""
    return importlib.util.find_spec("torch") is not None


def require_torch():
    """Import and return torch, raising an informative ImportError if unavailable."""
    if not torch_available():
        raise ImportError(
            "PyTorch is required for U-Net baselines; install with "
            "`pip install 'quantitative-medical-imaging[torch]'`."
        )
    import torch

    return torch


def normalize_volume(
    data: np.ndarray,
    mean: float | None = None,
    std: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Standardize volume intensities using train-fitted statistics."""
    arr = np.asarray(data, dtype=np.float32)
    m = float(np.mean(arr)) if mean is None else float(mean)
    s = float(np.std(arr)) if std is None else float(std)
    if not np.isfinite(s) or s < 1e-6:
        s = 1.0
    return ((arr - m) / s).astype(np.float32, copy=False), m, s


def _axis_starts(length: int, window: int, stride: int) -> list[int]:
    if window <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive")
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def extract_3d_patches(
    data: np.ndarray,
    patch_size: tuple[int, int, int] = (16, 16, 16),
    stride: tuple[int, int, int] = (8, 8, 8),
) -> tuple[list[tuple[slice, slice, slice]], list[np.ndarray]]:
    """Extract overlapping 3-D patches covering the entire volume deterministically.

    If any volume axis is smaller than ``patch_size``, the patch is zero-padded
    on the right and trimmed back during reconstruction.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError("expected a 3-D volume array")
    starts = [_axis_starts(arr.shape[a], patch_size[a], stride[a]) for a in range(3)]
    slices: list[tuple[slice, slice, slice]] = []
    patches: list[np.ndarray] = []
    for i0 in starts[0]:
        i1 = min(i0 + patch_size[0], arr.shape[0])
        for j0 in starts[1]:
            j1 = min(j0 + patch_size[1], arr.shape[1])
            for k0 in starts[2]:
                k1 = min(k0 + patch_size[2], arr.shape[2])
                sl = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
                sub = arr[sl]
                if sub.shape != tuple(patch_size):
                    pad = [(0, patch_size[a] - sub.shape[a]) for a in range(3)]
                    sub = np.pad(sub, pad, mode="constant", constant_values=0.0)
                slices.append(sl)
                patches.append(sub)
    return slices, patches


def reconstruct_3d_from_patches(
    shape: tuple[int, int, int],
    slices: list[tuple[slice, slice, slice]],
    patches: list[np.ndarray],
) -> np.ndarray:
    """Reconstruct a full 3-D volume by overlap-averaging patch predictions."""
    if len(slices) != len(patches) or not slices:
        raise ValueError("slices and patches must be non-empty and equal length")
    accum = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.float64)
    for sl, patch in zip(slices, patches, strict=True):
        target_shape = tuple(s.stop - s.start for s in sl)
        trimmed = np.asarray(patch, dtype=np.float64)[
            : target_shape[0], : target_shape[1], : target_shape[2]
        ]
        accum[sl] += trimmed
        counts[sl] += 1.0
    if np.any(counts <= 0):
        raise ValueError("patch set does not cover the full volume shape")
    return (accum / counts).astype(np.float32)


def reconstruct_2d_slices(slices_2d: list[np.ndarray]) -> np.ndarray:
    """Stack axial 2-D slice predictions ``(H, W)`` into a 3-D volume ``(H, W, D)``."""
    if not slices_2d:
        raise ValueError("slices_2d must be non-empty")
    first_shape = np.asarray(slices_2d[0]).shape
    if len(first_shape) != 2:
        raise ValueError("each 2-D slice must have shape (H, W)")
    for sl in slices_2d:
        if np.asarray(sl).shape != first_shape:
            raise ValueError("all 2-D slices must share the same (H, W) shape")
    return np.stack([np.asarray(sl, dtype=np.float32) for sl in slices_2d], axis=2)


@dataclass(frozen=True)
class UNetConfig:
    mode: str = "2d"
    epochs: int = 8
    lr: float = 1e-2
    base_channels: int = 8
    patch_size: tuple[int, int, int] = (16, 16, 16)
    stride: tuple[int, int, int] = (8, 8, 8)
    max_patches_per_volume: int = 12
    seed: int = 17
    device: str = "cpu"


@dataclass
class TrainedUNet:
    model: object
    mode: str
    mean: float
    std: float
    patch_size: tuple[int, int, int]
    stride: tuple[int, int, int]
    device: str
    param_count: int


def _build_unet_module(mode: str, base_channels: int):
    torch = require_torch()
    nn = torch.nn
    conv = nn.Conv2d if mode == "2d" else nn.Conv3d
    pool = nn.MaxPool2d if mode == "2d" else nn.MaxPool3d
    up = nn.ConvTranspose2d if mode == "2d" else nn.ConvTranspose3d

    def block(c_in: int, c_out: int):
        return nn.Sequential(
            conv(c_in, c_out, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            conv(c_out, c_out, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    class CompactUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = block(1, base_channels)
            self.pool1 = pool(2)
            self.bottleneck = block(base_channels, base_channels * 2)
            self.up1 = up(base_channels * 2, base_channels, kernel_size=2, stride=2)
            self.dec1 = block(base_channels * 2, base_channels)
            self.head = conv(base_channels, 1, kernel_size=1)

        def forward(self, x):
            e1 = self.enc1(x)
            b = self.bottleneck(self.pool1(e1))
            u1 = self.up1(b)
            # Align odd spatial dimensions if present before skip concatenation.
            if u1.shape[2:] != e1.shape[2:]:
                slices = [slice(None), slice(None)] + [slice(0, s) for s in e1.shape[2:]]
                pad = []
                for dim in reversed(range(2, len(e1.shape))):
                    diff = e1.shape[dim] - u1.shape[dim]
                    pad.extend([0, max(diff, 0)])
                if any(pad):
                    u1 = nn.functional.pad(u1, pad)
                u1 = u1[tuple(slices)]
            return self.head(self.dec1(torch.cat([u1, e1], dim=1)))

    return CompactUNet()


def _bce_dice_loss(logits, targets, torch):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum()
    dice = (2.0 * inter + 1.0) / (probs.sum() + targets.sum() + 1.0)
    return bce + (1.0 - dice)


def fit_unet(
    train_pairs,
    mode: str,
    seed: int = 17,
    *,
    epochs: int = 8,
    lr: float = 1e-2,
    base_channels: int = 8,
    patch_size: tuple[int, int, int] = (16, 16, 16),
    stride: tuple[int, int, int] = (8, 8, 8),
    max_patches_per_volume: int = 12,
    device: str = "cpu",
) -> TrainedUNet:
    """Train a compact 2-D or patch 3-D U-Net on complete training volumes."""
    if mode not in {"2d", "3d"}:
        raise ValueError("mode must be 2d or 3d")
    torch = require_torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    pairs = list(train_pairs)
    if not pairs:
        raise ValueError("training requires at least one volume pair")
    all_voxels = []
    has_fg, has_bg = False, False
    for image, mask in pairs:
        if not image.aligned(mask):
            raise ValueError("mask geometry mismatch")
        y = binary_array(mask.data)
        has_fg = has_fg or bool(np.any(y))
        has_bg = has_bg or bool(np.any(~y))
        all_voxels.append(np.asarray(image.data, dtype=np.float32).ravel())
    if not (has_fg and has_bg):
        raise ValueError("training requires both voxel classes")

    concat = np.concatenate(all_voxels)
    mean = float(np.mean(concat))
    std = float(np.std(concat))
    if not np.isfinite(std) or std < 1e-6:
        std = 1.0

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for image, mask in pairs:
        norm, _, _ = normalize_volume(image.data, mean=mean, std=std)
        y = binary_array(mask.data).astype(np.float32)
        if mode == "2d":
            for z in range(norm.shape[2]):
                xs.append(norm[:, :, z][None, :, :])
                ys.append(y[:, :, z][None, :, :])
        else:
            slices, img_patches = extract_3d_patches(norm, patch_size=patch_size, stride=stride)
            _, msk_patches = extract_3d_patches(y, patch_size=patch_size, stride=stride)
            order = list(range(len(slices)))
            if len(order) > max_patches_per_volume:
                fg_idx = [i for i in order if np.any(msk_patches[i] > 0.5)]
                bg_idx = [i for i in order if i not in fg_idx]
                chosen: list[int] = []
                if fg_idx:
                    n_fg = min(len(fg_idx), max(1, max_patches_per_volume // 2))
                    chosen.extend(rng.choice(fg_idx, size=n_fg, replace=False).tolist())
                rem = max_patches_per_volume - len(chosen)
                pool_idx = [i for i in bg_idx] if len(bg_idx) >= rem else [
                    i for i in order if i not in chosen
                ]
                if rem > 0 and pool_idx:
                    chosen.extend(
                        rng.choice(pool_idx, size=min(rem, len(pool_idx)), replace=False).tolist()
                    )
                order = chosen
            for idx in order:
                xs.append(img_patches[idx][None, ...])
                ys.append(msk_patches[idx][None, ...])

    model = _build_unet_module(mode, base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x_tensor = torch.from_numpy(np.stack(xs, axis=0)).to(device)
    y_tensor = torch.from_numpy(np.stack(ys, axis=0)).to(device)

    model.train()
    batch_size = 16 if mode == "2d" else 4
    n_items = x_tensor.shape[0]
    for _ in range(max(1, int(epochs))):
        perm = rng.permutation(n_items)
        for start in range(0, n_items, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(x_tensor[idx])
            loss = _bce_dice_loss(logits, y_tensor[idx], torch)
            loss.backward()
            optimizer.step()

    model.eval()
    param_count = int(sum(p.numel() for p in model.parameters()))
    return TrainedUNet(
        model=model,
        mode=mode,
        mean=mean,
        std=std,
        patch_size=tuple(patch_size),
        stride=tuple(stride),
        device=device,
        param_count=param_count,
    )


def predict_unet_probs(trained: TrainedUNet, volume: Volume) -> Volume:
    """Predict full-volume foreground probabilities restored to native physical geometry."""
    torch = require_torch()
    norm, _, _ = normalize_volume(volume.data, mean=trained.mean, std=trained.std)
    trained.model.eval()
    with torch.no_grad():
        if trained.mode == "2d":
            slices_out = []
            for z in range(norm.shape[2]):
                inp = torch.from_numpy(norm[:, :, z][None, None, :, :]).to(trained.device)
                prob = torch.sigmoid(trained.model(inp))[0, 0].cpu().numpy()
                slices_out.append(prob)
            probs = reconstruct_2d_slices(slices_out)
        else:
            slices, patches = extract_3d_patches(
                norm, patch_size=trained.patch_size, stride=trained.stride
            )
            preds = []
            for patch in patches:
                inp = torch.from_numpy(patch[None, None, ...]).to(trained.device)
                prob = torch.sigmoid(trained.model(inp))[0, 0].cpu().numpy()
                preds.append(prob)
            probs = reconstruct_3d_from_patches(norm.shape, slices, preds)
    return Volume(probs.astype(float), volume.affine)


def predict_unet(trained: TrainedUNet, volume: Volume, threshold: float = 0.5) -> Volume:
    """Predict a binary mask volume restored to the input volume's physical affine."""
    probs = predict_unet_probs(trained, volume)
    return Volume(probs.data >= threshold, volume.affine)
