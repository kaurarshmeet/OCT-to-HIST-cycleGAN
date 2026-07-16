#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch import optim
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # Allows --help and syntax checks without torch installed.
    torch = None
    F = None
    optim = None
    Dataset = object
    DataLoader = None

    class _NNStub:
        Module = object

    nn = _NNStub()
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

BACKGROUND_BLACK_THRESHOLD = 0.03
BACKGROUND_WHITE_THRESHOLD = 0.97
CONVERT_BACKGROUND_TO_BLACK = True


def require_torch() -> None:
    if torch is None:
        raise SystemExit(
            "PyTorch is required for training/inference. Install the dependencies with:\n"
            "  python -m pip install -r requirements-cyclegan.txt\n"
            f"\nOriginal import error: {TORCH_IMPORT_ERROR}"
        )


def split_csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def split_prefixes(value: str) -> tuple[str, ...]:
    return tuple(part.strip().lower() for part in value.split(",") if part.strip())


def list_images(root: Path, suffixes: tuple[str, ...], recursive: bool) -> list[Path]:
    if root.is_file():
        return [root]
    iterator: Iterable[Path] = root.rglob("*") if recursive else root.iterdir()
    paths = []
    lowered_suffixes = tuple(item.lower() for item in suffixes)
    for path in iterator:
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        name = path.name.lower()
        if lowered_suffixes and not any(name.endswith(suffix) for suffix in lowered_suffixes):
            continue
        paths.append(path)
    return sorted(paths)


def read_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            return tifffile.imread(path)
        except TypeError as exc:
            if "copy" not in str(exc):
                raise
            try:
                from PIL import Image
            except ImportError as pil_exc:
                raise RuntimeError("Pillow is required for the fallback TIFF reader.") from pil_exc
            with Image.open(path) as image:
                return np.asarray(image)
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for non-TIFF image formats.") from exc
    with Image.open(path) as image:
        return np.asarray(image)


def as_hwc(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    array = np.squeeze(array)
    if array.ndim == 2:
        return array[:, :, None]
    if array.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, got shape {array.shape}.")
    if array.shape[-1] in {1, 3, 4}:
        return array[:, :, :3] if array.shape[-1] == 4 else array
    if array.shape[0] in {1, 3, 4} and array.shape[1] > 8 and array.shape[2] > 8:
        array = np.moveaxis(array, 0, -1)
        return array[:, :, :3] if array.shape[-1] == 4 else array
    raise ValueError(
        f"Cannot infer channel axis for shape {array.shape}. "
        "If this is a volume, export a 2D slice/projection first."
    )


def convert_channels(array: np.ndarray, channels: int) -> np.ndarray:
    array = as_hwc(array)
    if channels not in {1, 3}:
        raise ValueError("This script supports 1-channel or 3-channel domains.")
    if array.shape[-1] == channels:
        return array
    if channels == 3 and array.shape[-1] == 1:
        return np.repeat(array, 3, axis=-1)
    if channels == 1 and array.shape[-1] == 3:
        rgb = array.astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        return gray[:, :, None]
    raise ValueError(f"Cannot convert {array.shape[-1]} channels to {channels}.")


def normalize_to_unit(
    array: np.ndarray,
    channels: int,
    low_pct: float,
    high_pct: float,
    percentile_uint8: bool,
    background_black_threshold: float = 0.03,
    background_white_threshold: float = 0.97,
    background_mode: str = "auto",
    convert_background_to_black: bool = True,
    return_mask: bool = False,
) -> np.ndarray:
    array = convert_channels(array, channels)
    original_dtype = array.dtype
    array = array.astype(np.float32, copy=False)

    if original_dtype == np.uint8 and not percentile_uint8:
        unit = array / 255.0
    else:
        flat = array.reshape(-1, channels)
        low = np.percentile(flat, low_pct, axis=0).astype(np.float32)
        high = np.percentile(flat, high_pct, axis=0).astype(np.float32)
        high = np.maximum(high, low + 1e-6)
        unit = (array - low.reshape(1, 1, channels)) / (high - low).reshape(1, 1, channels)

    unit = np.clip(unit, 0.0, 1.0)
    foreground = foreground_mask_hwc(
        unit,
        channels,
        background_black_threshold,
        background_white_threshold,
        background_mode,
    )
    if convert_background_to_black:
        unit = unit.copy()
        unit[~foreground] = 0.0

    data = np.moveaxis(unit, -1, 0).astype(np.float32, copy=False)
    mask = foreground[None, :, :].astype(np.float32, copy=False)
    if return_mask:
        return data, mask
    return data


def foreground_mask_hwc(
    unit: np.ndarray,
    channels: int,
    black_threshold: float,
    white_threshold: float,
    background_mode: str = "auto",
) -> np.ndarray:
    mode = background_mode.lower().strip()
    if mode == "auto":
        mode = "black" if channels == 1 else "white"
    if mode not in {"black", "white"}:
        raise ValueError(f"Unsupported background mode: {background_mode!r}. Use auto, black, or white.")
    if channels == 1 and mode == "black":
        return unit[:, :, 0] > black_threshold
    if channels == 1 and mode == "white":
        return unit[:, :, 0] < white_threshold
    if mode == "black":
        return ~np.all(unit[:, :, :channels] <= black_threshold, axis=-1)
    return ~np.all(unit[:, :, :channels] >= white_threshold, axis=-1)


def pad_chw_reflect(array: np.ndarray, min_height: int, min_width: int) -> np.ndarray:
    _, height, width = array.shape
    pad_h = max(0, min_height - height)
    pad_w = max(0, min_width - width)
    if pad_h == 0 and pad_w == 0:
        return array
    mode = "reflect" if height > 1 and width > 1 else "edge"
    return np.pad(array, ((0, 0), (0, pad_h), (0, pad_w)), mode=mode)


def content_fraction(patch: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        return float(mask[0].mean())
    if patch.shape[0] == 1:
        return float((patch[0] > 0.03).mean())
    gray = patch.mean(axis=0)
    return float((gray < 0.95).mean())


def black_or_white_fraction(
    patch: np.ndarray,
    black_threshold: float = 0.03,
    white_threshold: float = 0.97,
    mask: np.ndarray | None = None,
) -> float:
    if mask is not None:
        return float(1.0 - mask[0].mean())
    if patch.shape[0] == 1:
        background = patch[0] <= black_threshold
    else:
        white = np.all(patch >= white_threshold, axis=0)
        background = white
    return float(background.mean())


def random_augment(patch: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        patch = patch[:, :, ::-1]
        if mask is not None:
            mask = mask[:, :, ::-1]
    if random.random() < 0.5:
        patch = patch[:, ::-1, :]
        if mask is not None:
            mask = mask[:, ::-1, :]
    rotations = random.randint(0, 3)
    if rotations:
        patch = np.rot90(patch, rotations, axes=(1, 2))
        if mask is not None:
            mask = np.rot90(mask, rotations, axes=(1, 2))
    patch = np.ascontiguousarray(patch)
    if mask is None:
        return patch
    return patch, np.ascontiguousarray(mask)


@dataclass
class CachedImage:
    data: np.ndarray
    mask: np.ndarray
    nbytes: int


class ImageCache:
    def __init__(
        self,
        channels: int,
        low_pct: float,
        high_pct: float,
        percentile_uint8: bool,
        background_black_threshold: float,
        background_white_threshold: float,
        background_mode: str,
        convert_background_to_black: bool,
        max_gb: float,
    ) -> None:
        self.channels = channels
        self.low_pct = low_pct
        self.high_pct = high_pct
        self.percentile_uint8 = percentile_uint8
        self.background_black_threshold = background_black_threshold
        self.background_white_threshold = background_white_threshold
        self.background_mode = background_mode
        self.convert_background_to_black = convert_background_to_black
        self.max_bytes = int(max_gb * 1024**3)
        self.current_bytes = 0
        self.images: OrderedDict[Path, CachedImage] = OrderedDict()

    def get(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        path = path.resolve()
        cached = self.images.get(path)
        if cached is not None:
            self.images.move_to_end(path)
            return cached.data, cached.mask

        data, mask = normalize_to_unit(
            read_image(path),
            channels=self.channels,
            low_pct=self.low_pct,
            high_pct=self.high_pct,
            percentile_uint8=self.percentile_uint8,
            background_black_threshold=self.background_black_threshold,
            background_white_threshold=self.background_white_threshold,
            background_mode=self.background_mode,
            convert_background_to_black=self.convert_background_to_black,
            return_mask=True,
        )
        if self.max_bytes <= 0:
            return data, mask
        cached = CachedImage(data=data, mask=mask, nbytes=int(data.nbytes + mask.nbytes))
        self.images[path] = cached
        self.current_bytes += cached.nbytes
        self._trim()
        return data, mask

    def _trim(self) -> None:
        if self.max_bytes <= 0:
            self.images.clear()
            self.current_bytes = 0
            return
        while self.current_bytes > self.max_bytes and len(self.images) > 1:
            _, cached = self.images.popitem(last=False)
            self.current_bytes -= cached.nbytes


class UnpairedPatchDataset(Dataset):
    def __init__(
        self,
        a_paths: list[Path],
        b_paths: list[Path],
        patch_size: int,
        samples_per_epoch: int,
        min_content_fraction: float,
        max_background_fraction: float,
        cache_gb: float,
        a_channels: int,
        b_channels: int,
        a_low_pct: float,
        a_high_pct: float,
        b_low_pct: float,
        b_high_pct: float,
        percentile_uint8: bool,
        background_black_threshold: float,
        background_white_threshold: float,
        a_background_mode: str,
        b_background_mode: str,
        convert_background_to_black: bool,
        paired_paths: list[tuple[Path, Path]] | None = None,
    ) -> None:
        self.a_paths = a_paths
        self.b_paths = b_paths
        self.paired_paths = paired_paths or []
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.min_content_fraction = min_content_fraction
        self.max_background_fraction = max_background_fraction
        self.background_black_threshold = background_black_threshold
        self.background_white_threshold = background_white_threshold
        self.a_cache = ImageCache(
            a_channels,
            a_low_pct,
            a_high_pct,
            percentile_uint8,
            background_black_threshold,
            background_white_threshold,
            a_background_mode,
            convert_background_to_black,
            cache_gb / 2,
        )
        self.b_cache = ImageCache(
            b_channels,
            b_low_pct,
            b_high_pct,
            percentile_uint8,
            background_black_threshold,
            background_white_threshold,
            b_background_mode,
            convert_background_to_black,
            cache_gb / 2,
        )

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, _index: int) -> dict[str, torch.Tensor]:
        if self.paired_paths:
            a_patch, a_mask, b_patch, b_mask = self._sample_weakly_paired_patches()
        else:
            a_patch, a_mask = self._sample_patch(self.a_paths, self.a_cache)
            b_patch, b_mask = self._sample_patch(self.b_paths, self.b_cache)
        return {
            "A": torch.from_numpy(a_patch * 2.0 - 1.0),
            "B": torch.from_numpy(b_patch * 2.0 - 1.0),
            "A_mask": torch.from_numpy(a_mask),
            "B_mask": torch.from_numpy(b_mask),
        }

    def _sample_weakly_paired_patches(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        last_error = None
        for _attempt in range(40):
            a_path, b_path = random.choice(self.paired_paths)
            try:
                a_patch, a_mask = self._sample_patch([a_path], self.a_cache)
                b_patch, b_mask = self._sample_patch([b_path], self.b_cache)
                return a_patch, a_mask, b_patch, b_mask
            except RuntimeError as exc:
                last_error = exc
        raise RuntimeError(
            "Could not sample a valid weakly paired OCT/H&E patch pair. "
            "Try increasing --max_background_fraction or lowering --min_content_fraction."
        ) from last_error

    def _sample_patch(self, paths: list[Path], cache: ImageCache) -> tuple[np.ndarray, np.ndarray]:
        max_attempts = 200
        for _attempt in range(max_attempts):
            path = random.choice(paths)
            image, mask = cache.get(path)
            image = pad_chw_reflect(image, self.patch_size, self.patch_size)
            mask = pad_chw_reflect(mask, self.patch_size, self.patch_size)
            _, height, width = image.shape
            y = random.randint(0, height - self.patch_size)
            x = random.randint(0, width - self.patch_size)
            patch = image[:, y : y + self.patch_size, x : x + self.patch_size]
            patch_mask = mask[:, y : y + self.patch_size, x : x + self.patch_size]
            if (
                content_fraction(patch, patch_mask) >= self.min_content_fraction
                and black_or_white_fraction(
                    patch,
                    self.background_black_threshold,
                    self.background_white_threshold,
                    patch_mask,
                )
                <= self.max_background_fraction
            ):
                return random_augment(patch, patch_mask)
        raise RuntimeError(
            f"Could not sample a valid patch after {max_attempts} attempts. "
            "Try increasing --max_background_fraction or lowering --min_content_fraction."
        )


MASKED_INSTANCE_NORM_ENABLED = True
_ACTIVE_INSTANCE_NORM_MASK: torch.Tensor | None = None


def set_masked_instance_norm_enabled(enabled: bool) -> None:
    global MASKED_INSTANCE_NORM_ENABLED
    MASKED_INSTANCE_NORM_ENABLED = enabled


def resize_mask_for_tensor(mask: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
    if mask.shape[-2:] != tensor.shape[-2:]:
        mask = F.interpolate(mask, size=tensor.shape[-2:], mode="nearest")
    if mask.shape[1] != 1:
        mask = mask.mean(dim=1, keepdim=True)
    return mask.to(device=tensor.device, dtype=tensor.dtype)


class masked_instance_norm_mask:
    def __init__(self, mask: torch.Tensor | None) -> None:
        self.mask = mask
        self.previous: torch.Tensor | None = None

    def __enter__(self) -> None:
        global _ACTIVE_INSTANCE_NORM_MASK
        self.previous = _ACTIVE_INSTANCE_NORM_MASK
        _ACTIVE_INSTANCE_NORM_MASK = self.mask

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        global _ACTIVE_INSTANCE_NORM_MASK
        _ACTIVE_INSTANCE_NORM_MASK = self.previous


class MaskedInstanceNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = _ACTIVE_INSTANCE_NORM_MASK
        if not MASKED_INSTANCE_NORM_ENABLED or mask is None:
            return F.instance_norm(x, eps=self.eps)

        mask = resize_mask_for_tensor(mask, x)
        valid = mask.sum(dim=(2, 3), keepdim=True)
        fallback = valid < 1.0
        valid = valid.clamp_min(1.0)
        mean = (x * mask).sum(dim=(2, 3), keepdim=True) / valid
        variance = (((x - mean) * mask) ** 2).sum(dim=(2, 3), keepdim=True) / valid
        normalized = (x - mean) * torch.rsqrt(variance + self.eps)

        if fallback.any():
            standard = F.instance_norm(x, eps=self.eps)
            normalized = torch.where(fallback, standard, normalized)
        return normalized * mask


class ResnetBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            MaskedInstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            MaskedInstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, ngf: int, n_blocks: int) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, ngf, kernel_size=7, bias=False),
            MaskedInstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
        ]
        channels = ngf
        for _ in range(2):
            layers += [
                nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
                MaskedInstanceNorm2d(channels * 2),
                nn.ReLU(inplace=True),
            ]
            channels *= 2
        for _ in range(n_blocks):
            layers.append(ResnetBlock(channels))
        for _ in range(2):
            layers += [
                nn.ConvTranspose2d(
                    channels,
                    channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    bias=False,
                ),
                MaskedInstanceNorm2d(channels // 2),
                nn.ReLU(inplace=True),
            ]
            channels //= 2
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(channels, out_channels, kernel_size=7),
            nn.Tanh(),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        with masked_instance_norm_mask(mask):
            output = self.model(x)
        if mask is None:
            return output
        output_mask = resize_mask_for_tensor(mask, output)
        return output * output_mask - (1.0 - output_mask)


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels: int, ndf: int, n_layers: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        channels = ndf
        for layer_index in range(1, n_layers):
            next_channels = min(ndf * 2**layer_index, ndf * 8)
            layers += [
                nn.Conv2d(channels, next_channels, kernel_size=4, stride=2, padding=1, bias=False),
                MaskedInstanceNorm2d(next_channels),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            channels = next_channels
        next_channels = min(channels * 2, ndf * 8)
        layers += [
            nn.Conv2d(channels, next_channels, kernel_size=4, stride=1, padding=1, bias=False),
            MaskedInstanceNorm2d(next_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(next_channels, 1, kernel_size=4, stride=1, padding=1),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        with masked_instance_norm_mask(mask):
            return self.model(x)


def init_weights(module: nn.Module) -> None:
    classname = module.__class__.__name__
    if hasattr(module, "weight") and ("Conv" in classname):
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif "InstanceNorm" in classname and getattr(module, "weight", None) is not None:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


class ImagePool:
    def __init__(self, size: int) -> None:
        self.size = size
        self.images: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    def query(
        self,
        batch: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.size <= 0:
            return batch, masks
        output = []
        output_masks = [] if masks is not None else None
        for index, image in enumerate(batch):
            image = image.detach().unsqueeze(0)
            mask = masks[index : index + 1].detach() if masks is not None else None
            if len(self.images) < self.size:
                self.images.append((image, mask))
                output.append(image)
                if output_masks is not None:
                    output_masks.append(mask)
            elif random.random() > 0.5:
                pool_index = random.randrange(len(self.images))
                old, old_mask = self.images[pool_index]
                old = old.clone()
                old_mask = old_mask.clone() if old_mask is not None else None
                self.images[pool_index] = (image, mask)
                output.append(old)
                if output_masks is not None:
                    output_masks.append(old_mask)
            else:
                output.append(image)
                if output_masks is not None:
                    output_masks.append(mask)
        mask_batch = None
        if output_masks is not None:
            mask_batch = torch.cat(output_masks, dim=0)
        return torch.cat(output, dim=0), mask_batch


def set_requires_grad(models: Iterable[nn.Module], value: bool) -> None:
    for model in models:
        for parameter in model.parameters():
            parameter.requires_grad = value


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_grad_scaler(use_amp: bool):
    if hasattr(torch, "amp"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def amp_autocast(use_amp: bool):
    if hasattr(torch, "amp"):
        return torch.amp.autocast("cuda", enabled=use_amp)
    return torch.cuda.amp.autocast(enabled=use_amp)


def linear_lr(base_lr: float, step: int, total_steps: int, decay_after: int) -> float:
    if step <= decay_after:
        return base_lr
    span = max(1, total_steps - decay_after)
    return base_lr * max(0.0, 1.0 - (step - decay_after) / span)


def update_lr(optimizer: optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def tensor_to_rgb_uint8(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().float().cpu().clamp(-1, 1)
    array = ((array + 1.0) * 127.5).byte().numpy()
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    array = array[:3]
    return np.moveaxis(array, 0, -1)


def save_preview(
    output_path: Path,
    real_a: torch.Tensor,
    fake_b: torch.Tensor,
    rec_a: torch.Tensor,
    real_b: torch.Tensor,
    fake_a: torch.Tensor,
    rec_b: torch.Tensor,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row = [
        tensor_to_rgb_uint8(real_a[0]),
        tensor_to_rgb_uint8(fake_b[0]),
        tensor_to_rgb_uint8(rec_a[0]),
        tensor_to_rgb_uint8(real_b[0]),
        tensor_to_rgb_uint8(fake_a[0]),
        tensor_to_rgb_uint8(rec_b[0]),
    ]
    preview = np.concatenate(row, axis=1)
    tifffile.imwrite(output_path, preview, photometric="rgb")


def candidate_paired_names(a_path: Path, a_suffixes: tuple[str, ...], b_suffixes: tuple[str, ...]) -> list[str]:
    lowered_name = a_path.name.lower()
    names = []
    for a_suffix in a_suffixes:
        if not lowered_name.endswith(a_suffix.lower()):
            continue
        base = a_path.name[: -len(a_suffix)]
        names.extend(base + b_suffix for b_suffix in b_suffixes)
    return names


def choose_full_preview_pairs(
    a_paths: list[Path],
    b_paths: list[Path],
    a_suffixes: tuple[str, ...],
    b_suffixes: tuple[str, ...],
    limit: int | None = None,
) -> list[tuple[Path, Path]]:
    b_by_name = {path.name.lower(): path for path in b_paths}
    pairs = []
    for a_path in a_paths:
        for candidate_name in candidate_paired_names(a_path, a_suffixes, b_suffixes):
            paired = b_by_name.get(candidate_name.lower())
            if paired is not None:
                pairs.append((a_path, paired))
                break
        if limit is not None and len(pairs) >= limit:
            break
    return pairs


def is_roi_preview_path(path: Path) -> bool:
    return path.name.lower().startswith("roi_")


def choose_roi_preview_pairs(
    a_paths: list[Path],
    b_paths: list[Path],
    a_suffixes: tuple[str, ...],
    b_suffixes: tuple[str, ...],
) -> list[tuple[Path, Path]]:
    roi_a_paths = [path for path in a_paths if is_roi_preview_path(path)]
    return choose_full_preview_pairs(roi_a_paths, b_paths, a_suffixes, b_suffixes, limit=len(roi_a_paths))


def unique_preview_pairs(pairs: list[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    seen: set[tuple[Path, Path]] = set()
    unique = []
    for pair in pairs:
        key = (pair[0].resolve(), pair[1].resolve())
        if key in seen:
            continue
        seen.add(key)
        unique.append(pair)
    return unique


def build_weakly_paired_paths(
    a_paths: list[Path],
    b_paths: list[Path],
    a_suffixes: tuple[str, ...],
    b_suffixes: tuple[str, ...],
) -> list[tuple[Path, Path]]:
    b_by_name = {path.name.lower(): path for path in b_paths}
    pairs = []
    for a_path in a_paths:
        for candidate_name in candidate_paired_names(a_path, a_suffixes, b_suffixes):
            paired = b_by_name.get(candidate_name.lower())
            if paired is not None:
                pairs.append((a_path, paired))
                break
    return pairs


def unit_chw_to_rgb_uint8(array: np.ndarray) -> np.ndarray:
    array = np.clip(array, 0.0, 1.0)
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    array = array[:3]
    return np.moveaxis(np.round(array * 255.0).astype(np.uint8), 0, -1)


def resize_rgb_for_preview(array: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0 or max(array.shape[:2]) <= max_side:
        return array
    from PIL import Image

    image = Image.fromarray(array)
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    image.thumbnail((max_side, max_side), resampling)
    return np.asarray(image)


def save_side_by_side_rgb(path: Path, left: np.ndarray, right: np.ndarray, max_side: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    left = resize_rgb_for_preview(left, max_side)
    right = resize_rgb_for_preview(right, max_side)
    height = max(left.shape[0], right.shape[0])
    width = left.shape[1] + 10 + right.shape[1]
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    start_x = left.shape[1] + 10
    canvas[: right.shape[0], start_x : start_x + right.shape[1]] = right

    from PIL import Image

    Image.fromarray(canvas).save(path)


def save_full_paired_preview(
    output_dir: Path,
    step: int,
    model: nn.Module,
    a_path: Path,
    b_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    step_dir = output_dir / "full_previews" / f"step_{step:07d}"
    a_image, a_mask = normalize_to_unit(
        read_image(a_path),
        channels=args.a_channels,
        low_pct=args.a_low_pct,
        high_pct=args.a_high_pct,
        percentile_uint8=args.percentile_uint8,
        background_black_threshold=args.background_black_threshold,
        background_white_threshold=args.background_white_threshold,
        background_mode=args.a_background_mode,
        convert_background_to_black=args.convert_background_to_black,
        return_mask=True,
    )
    prediction = run_generator_on_tiles(
        model=model,
        image=a_image,
        mask=a_mask,
        patch_size=args.patch_size,
        overlap=args.full_preview_overlap,
        batch_size=args.full_preview_batch_size,
        device=device,
        max_background_fraction=args.max_background_fraction,
        background_output_value=1.0,
    )
    fake_path = step_dir / f"{a_path.stem}_fake_B_full.tiff"
    save_prediction(fake_path, prediction, "uint8")

    real_b = normalize_to_unit(
        read_image(b_path),
        channels=args.b_channels,
        low_pct=args.b_low_pct,
        high_pct=args.b_high_pct,
        percentile_uint8=args.percentile_uint8,
        background_black_threshold=args.background_black_threshold,
        background_white_threshold=args.background_white_threshold,
        background_mode=args.b_background_mode,
        convert_background_to_black=False,
    )
    comparison_path = step_dir / f"{a_path.stem}_fake_B_vs_{b_path.stem}.png"
    save_side_by_side_rgb(
        comparison_path,
        unit_chw_to_rgb_uint8(prediction),
        unit_chw_to_rgb_uint8(real_b),
        args.full_preview_max_side,
    )
    my_print(f"Saved full paired preview: {fake_path}", flush=True)
    my_print(f"Saved full paired comparison: {comparison_path}", flush=True)


def checkpoint_payload(
    step: int,
    config: dict,
    g_ab: nn.Module,
    g_ba: nn.Module,
    d_a: nn.Module,
    d_b: nn.Module,
    opt_g: optim.Optimizer,
    opt_d: optim.Optimizer,
) -> dict:
    return {
        "step": step,
        "config": config,
        "G_AB": g_ab.state_dict(),
        "G_BA": g_ba.state_dict(),
        "D_A": d_a.state_dict(),
        "D_B": d_b.state_dict(),
        "opt_G": opt_g.state_dict(),
        "opt_D": opt_d.state_dict(),
    }


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def train(args: argparse.Namespace) -> None:
    require_torch()
    if args.patch_size % 4 != 0:
        raise SystemExit("--patch_size must be divisible by 4 for the CycleGAN down/up-sampling path.")
    args.background_black_threshold = BACKGROUND_BLACK_THRESHOLD
    args.background_white_threshold = BACKGROUND_WHITE_THRESHOLD
    args.convert_background_to_black = CONVERT_BACKGROUND_TO_BLACK
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    a_suffixes = split_csv(args.a_suffixes)
    b_suffixes = split_csv(args.b_suffixes)
    a_paths = list_images(Path(args.domain_a), a_suffixes, args.recursive)
    b_paths = list_images(Path(args.domain_b), b_suffixes, args.recursive)
    if not a_paths:
        raise SystemExit(f"No domain A images found in {args.domain_a}.")
    if not b_paths:
        raise SystemExit(f"No domain B images found in {args.domain_b}.")

    paired_paths: list[tuple[Path, Path]] | None = None
    if args.weakly_paired_sampling:
        paired_paths = build_weakly_paired_paths(a_paths, b_paths, a_suffixes, b_suffixes)
        if not paired_paths:
            raise SystemExit(
                "Weakly paired sampling is enabled, but no matching OCT/H&E filenames were found. "
                "Expected names like sample_oct.tiff and sample_section.tiff. "
                "Use --no_weakly_paired_sampling to fall back to fully unpaired sampling."
            )
        my_print(f"Weakly paired sampling enabled: {len(paired_paths)} matched OCT/H&E pairs", flush=True)
    else:
        my_print("Weakly paired sampling disabled: OCT and H&E images are sampled independently", flush=True)

    full_preview_pairs: list[tuple[Path, Path]] = []
    if args.full_preview_every > 0:
        regular_preview_pairs = choose_full_preview_pairs(
            [path for path in a_paths if not is_roi_preview_path(path)],
            b_paths,
            a_suffixes,
            b_suffixes,
            None,
        )
        roi_preview_pairs = choose_roi_preview_pairs(a_paths, b_paths, a_suffixes, b_suffixes)
        full_preview_pairs = unique_preview_pairs(regular_preview_pairs + roi_preview_pairs)
        if not regular_preview_pairs:
            my_print(
                "WARNING: No paired OCT/H&E names found for full-image previews; "
                "expected names like sample_oct.tiff and sample_section.tiff.",
                flush=True,
            )
        else:
            names = ", ".join(f"{preview_a.name}->{preview_b.name}" for preview_a, preview_b in regular_preview_pairs)
            my_print(f"Full-image paired previews will use {len(regular_preview_pairs)} matched examples: {names}", flush=True)
        if roi_preview_pairs:
            my_print(f"ROI paired previews will include {len(roi_preview_pairs)} ROI patch pairs at every full-preview step", flush=True)

    config = {key: value for key, value in vars(args).items() if key != "func"}
    config["domain_a_count"] = len(a_paths)
    config["domain_b_count"] = len(b_paths)
    (work_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    device = choose_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = make_grad_scaler(use_amp)

    dataset = UnpairedPatchDataset(
        a_paths=a_paths,
        b_paths=b_paths,
        patch_size=args.patch_size,
        samples_per_epoch=args.samples_per_epoch,
        min_content_fraction=args.min_content_fraction,
        max_background_fraction=args.max_background_fraction,
        cache_gb=args.cache_gb,
        a_channels=args.a_channels,
        b_channels=args.b_channels,
        a_low_pct=args.a_low_pct,
        a_high_pct=args.a_high_pct,
        b_low_pct=args.b_low_pct,
        b_high_pct=args.b_high_pct,
        percentile_uint8=args.percentile_uint8,
        background_black_threshold=args.background_black_threshold,
        background_white_threshold=args.background_white_threshold,
        a_background_mode=args.a_background_mode,
        b_background_mode=args.b_background_mode,
        convert_background_to_black=args.convert_background_to_black,
        paired_paths=paired_paths,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
    )

    g_ab = ResnetGenerator(args.a_channels, args.b_channels, args.ngf, args.n_blocks).to(device)
    g_ba = ResnetGenerator(args.b_channels, args.a_channels, args.ngf, args.n_blocks).to(device)
    d_a = PatchDiscriminator(args.a_channels, args.ndf).to(device)
    d_b = PatchDiscriminator(args.b_channels, args.ndf).to(device)
    set_masked_instance_norm_enabled(args.masked_instance_norm)
    for model in (g_ab, g_ba, d_a, d_b):
        model.apply(init_weights)

    opt_g = optim.Adam(
        list(g_ab.parameters()) + list(g_ba.parameters()),
        lr=args.lr,
        betas=(0.5, 0.999),
    )
    opt_d = optim.Adam(
        list(d_a.parameters()) + list(d_b.parameters()),
        lr=args.lr,
        betas=(0.5, 0.999),
    )
    gan_loss = nn.MSELoss()
    cycle_loss = nn.L1Loss()
    pool_a = ImagePool(args.pool_size)
    pool_b = ImagePool(args.pool_size)
    start_step = 0

    if args.resume:
        checkpoint = load_checkpoint(args.resume, map_location=device)
        g_ab.load_state_dict(checkpoint["G_AB"])
        g_ba.load_state_dict(checkpoint["G_BA"])
        d_a.load_state_dict(checkpoint["D_A"])
        d_b.load_state_dict(checkpoint["D_B"])
        opt_g.load_state_dict(checkpoint["opt_G"])
        opt_d.load_state_dict(checkpoint["opt_D"])
        start_step = int(checkpoint.get("step", 0))

    my_print(f"Training on {device}: {len(a_paths)} A images, {len(b_paths)} B images")
    my_print(f"Patch size {args.patch_size}, batch size {args.batch_size}, total steps {args.steps}")
    step = start_step
    last_log = time.time()
    training_started = last_log

    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            step += 1
            lr = linear_lr(args.lr, step, args.steps, args.decay_after)
            update_lr(opt_g, lr)
            update_lr(opt_d, lr)

            real_a = batch["A"].to(device, non_blocking=True)
            real_b = batch["B"].to(device, non_blocking=True)
            mask_a = batch["A_mask"].to(device, non_blocking=True)
            mask_b = batch["B_mask"].to(device, non_blocking=True)

            set_requires_grad((d_a, d_b), False)
            opt_g.zero_grad(set_to_none=True)
            with amp_autocast(use_amp):
                fake_b = g_ab(real_a, mask_a)
                rec_a = g_ba(fake_b, mask_a)
                fake_a = g_ba(real_b, mask_b)
                rec_b = g_ab(fake_a, mask_b)

                pred_fake_b_for_g = d_b(fake_b, mask_a)
                pred_fake_a_for_g = d_a(fake_a, mask_b)
                loss_g_ab = gan_loss(pred_fake_b_for_g, torch.ones_like(pred_fake_b_for_g))
                loss_g_ba = gan_loss(pred_fake_a_for_g, torch.ones_like(pred_fake_a_for_g))
                loss_cycle_a = cycle_loss(rec_a, real_a) * args.lambda_cycle
                loss_cycle_b = cycle_loss(rec_b, real_b) * args.lambda_cycle
                loss_identity = torch.zeros((), device=device)
                if args.lambda_identity > 0 and args.a_channels == args.b_channels:
                    loss_identity = (
                        cycle_loss(g_ba(real_a, mask_a), real_a)
                        + cycle_loss(g_ab(real_b, mask_b), real_b)
                    ) * args.lambda_cycle * args.lambda_identity
                loss_g = loss_g_ab + loss_g_ba + loss_cycle_a + loss_cycle_b + loss_identity

            scaler.scale(loss_g).backward()
            scaler.step(opt_g)

            set_requires_grad((d_a, d_b), True)
            opt_d.zero_grad(set_to_none=True)
            with amp_autocast(use_amp):
                pred_real_a = d_a(real_a, mask_a)
                fake_a_for_d, fake_a_mask_for_d = pool_a.query(fake_a.detach(), mask_b)
                pred_fake_a = d_a(fake_a_for_d, fake_a_mask_for_d)
                loss_d_a = 0.5 * (
                    gan_loss(pred_real_a, torch.ones_like(pred_real_a))
                    + gan_loss(pred_fake_a, torch.zeros_like(pred_fake_a))
                )

                pred_real_b = d_b(real_b, mask_b)
                fake_b_for_d, fake_b_mask_for_d = pool_b.query(fake_b.detach(), mask_a)
                pred_fake_b = d_b(fake_b_for_d, fake_b_mask_for_d)
                loss_d_b = 0.5 * (
                    gan_loss(pred_real_b, torch.ones_like(pred_real_b))
                    + gan_loss(pred_fake_b, torch.zeros_like(pred_fake_b))
                )
                loss_d = loss_d_a + loss_d_b

            scaler.scale(loss_d).backward()
            scaler.step(opt_d)
            scaler.update()

            if (args.log_every > 0 and step % args.log_every == 0) or step == 1:
                now = time.time()
                elapsed_steps = 1 if step == 1 else args.log_every
                steps_per_sec = elapsed_steps / max(1e-6, now - last_log)
                last_log = now
                completed = max(1, step - start_step)
                total_elapsed = max(1e-6, now - training_started)
                global_rate = completed / total_elapsed
                remaining = max(0, args.steps - step)
                eta_hours = (remaining / global_rate) / 3600.0 if global_rate > 0 else float("inf")
                pct = 100.0 * step / max(1, args.steps)
                my_print(
                    f"step {step:07d} lr={lr:.2e} "
                    f"G={loss_g.item():.3f} D={loss_d.item():.3f} "
                    f"cycleA={loss_cycle_a.item():.3f} cycleB={loss_cycle_b.item():.3f} "
                    f"{steps_per_sec:.2f} step/s | {pct:.2f}% | ETA {eta_hours:.2f} h",
                    flush=True,
                )

            if args.preview_every > 0 and (step % args.preview_every == 0 or step == 1):
                save_preview(
                    work_dir / "previews" / f"step_{step:07d}.tiff",
                    real_a,
                    fake_b,
                    rec_a,
                    real_b,
                    fake_a,
                    rec_b,
                )

            if (args.save_every > 0 and step % args.save_every == 0) or step == args.steps:
                payload = checkpoint_payload(step, config, g_ab, g_ba, d_a, d_b, opt_g, opt_d)
                save_checkpoint(work_dir / "checkpoints" / "latest.pt", payload)
                save_checkpoint(work_dir / "checkpoints" / f"step_{step:07d}.pt", payload)

            if args.full_preview_every > 0 and full_preview_pairs and step % args.full_preview_every == 0:
                was_training = g_ab.training
                g_ab.eval()
                try:
                    for preview_a, preview_b in full_preview_pairs:
                        save_full_paired_preview(work_dir, step, g_ab, preview_a, preview_b, args, device)
                finally:
                    g_ab.train(was_training)


def tile_coordinates(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    coords = list(range(0, length - tile + 1, stride))
    final = length - tile
    if coords[-1] != final:
        coords.append(final)
    return coords


def blend_window(tile: int, overlap: int) -> np.ndarray:
    if overlap <= 0:
        return np.ones((tile, tile), dtype=np.float32)
    edge = min(overlap, tile // 2)
    ramp = np.ones(tile, dtype=np.float32)
    soft = np.linspace(0.15, 1.0, edge, dtype=np.float32)
    ramp[:edge] = soft
    ramp[-edge:] = soft[::-1]
    return np.outer(ramp, ramp).astype(np.float32)


def run_generator_on_tiles(
    model: nn.Module,
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    overlap: int,
    batch_size: int,
    device: torch.device,
    max_background_fraction: float | None = None,
    background_output_value: float = 1.0,
) -> np.ndarray:
    stride = patch_size - overlap
    if stride <= 0:
        raise ValueError("--overlap must be smaller than --patch_size.")
    channels, height, width = image.shape
    padded = pad_chw_reflect(image, patch_size, patch_size)
    padded_mask = pad_chw_reflect(mask, patch_size, patch_size)
    _, padded_height, padded_width = padded.shape
    ys = tile_coordinates(padded_height, patch_size, stride)
    xs = tile_coordinates(padded_width, patch_size, stride)
    output_channels = model.model[-2].out_channels
    output = np.zeros((output_channels, padded_height, padded_width), dtype=np.float32)
    weights = np.zeros((1, padded_height, padded_width), dtype=np.float32)
    window = blend_window(patch_size, overlap)

    pending: list[np.ndarray] = []
    pending_masks: list[np.ndarray] = []
    pending_coords: list[tuple[int, int]] = []

    def add_tile(tile_out: np.ndarray, y: int, x: int) -> None:
        output[:, y : y + patch_size, x : x + patch_size] += tile_out * window
        weights[:, y : y + patch_size, x : x + patch_size] += window

    def flush() -> None:
        nonlocal pending, pending_masks, pending_coords
        if not pending:
            return
        batch = np.stack(pending, axis=0)
        mask_batch = np.stack(pending_masks, axis=0)
        tensor = torch.from_numpy(batch * 2.0 - 1.0).to(device)
        mask_tensor = torch.from_numpy(mask_batch).to(device)
        with torch.no_grad():
            predicted = model(tensor, mask_tensor).detach().float().cpu().numpy()
        predicted = np.clip((predicted + 1.0) * 0.5, 0.0, 1.0)
        for tile_out, tile_mask, (y, x) in zip(predicted, mask_batch, pending_coords):
            tile_out[:, tile_mask[0] <= 0.5] = background_output_value
            add_tile(tile_out, y, x)
        pending = []
        pending_masks = []
        pending_coords = []

    for y in ys:
        for x in xs:
            tile = padded[:, y : y + patch_size, x : x + patch_size]
            tile_mask = padded_mask[:, y : y + patch_size, x : x + patch_size]
            if (
                max_background_fraction is not None
                and black_or_white_fraction(tile, mask=tile_mask) > max_background_fraction
            ):
                background_tile = np.full(
                    (output_channels, patch_size, patch_size),
                    background_output_value,
                    dtype=np.float32,
                )
                add_tile(background_tile, y, x)
                continue
            pending.append(tile)
            pending_masks.append(tile_mask)
            pending_coords.append((y, x))
            if len(pending) == batch_size:
                flush()
    flush()
    output = output / np.maximum(weights, 1e-6)
    return output[:, :height, :width]


def save_prediction(path: Path, array: np.ndarray, output_dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = array.shape[0]
    if output_dtype == "auto":
        output_dtype = "uint8" if channels == 3 else "uint16"
    if output_dtype == "uint8":
        output = np.round(array * 255.0).clip(0, 255).astype(np.uint8)
    elif output_dtype == "uint16":
        output = np.round(array * 65535.0).clip(0, 65535).astype(np.uint16)
    else:
        output = array.astype(np.float32)

    if channels == 1:
        output = output[0]
        photometric = "minisblack"
    elif channels == 3:
        output = np.moveaxis(output, 0, -1)
        photometric = "rgb"
    else:
        raise ValueError(f"Unsupported output channels: {channels}")
    tifffile.imwrite(path, output, photometric=photometric, bigtiff=output.nbytes > 4_000_000_000)


def predict(args: argparse.Namespace) -> None:
    require_torch()
    if args.patch_size % 4 != 0:
        raise SystemExit("--patch_size must be divisible by 4 for the CycleGAN down/up-sampling path.")
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    device = choose_device(args.device)
    direction = args.direction.upper()

    a_channels = int(config["a_channels"])
    b_channels = int(config["b_channels"])
    ngf = int(config["ngf"])
    n_blocks = int(config["n_blocks"])
    percentile_uint8 = bool(config.get("percentile_uint8", False))

    if direction == "A2B":
        model = ResnetGenerator(a_channels, b_channels, ngf, n_blocks)
        model.load_state_dict(checkpoint["G_AB"])
        input_channels = a_channels
        low_pct = float(config["a_low_pct"])
        high_pct = float(config["a_high_pct"])
        background_mode = str(config.get("a_background_mode", "auto"))
        suffix = "_fake_B.tiff"
    elif direction == "B2A":
        model = ResnetGenerator(b_channels, a_channels, ngf, n_blocks)
        model.load_state_dict(checkpoint["G_BA"])
        input_channels = b_channels
        low_pct = float(config["b_low_pct"])
        high_pct = float(config["b_high_pct"])
        background_mode = str(config.get("b_background_mode", "auto"))
        suffix = "_fake_A.tiff"
    else:
        raise SystemExit("--direction must be A2B or B2A.")

    model.to(device)
    model.eval()

    input_path = Path(args.input)
    input_suffixes = split_csv(args.input_suffixes)
    paths = list_images(input_path, input_suffixes, args.recursive)
    include_prefixes = split_prefixes(args.include_prefix)
    exclude_prefixes = split_prefixes(args.exclude_prefix)
    if include_prefixes:
        paths = [path for path in paths if path.name.lower().startswith(include_prefixes)]
    if exclude_prefixes:
        paths = [path for path in paths if not path.name.lower().startswith(exclude_prefixes)]
    if not paths:
        raise SystemExit(f"No input images found at {input_path}.")

    output_path = Path(args.output)
    output_is_file = len(paths) == 1 and output_path.suffix.lower() in {".tif", ".tiff"}
    if len(paths) > 1 and output_is_file:
        raise SystemExit("When predicting multiple images, --output must be a directory.")

    if args.max_background_fraction is None:
        max_background_fraction = float(config.get("max_background_fraction", 0.5))
    else:
        max_background_fraction = args.max_background_fraction
    background_black_threshold = float(config.get("background_black_threshold", BACKGROUND_BLACK_THRESHOLD))
    background_white_threshold = float(config.get("background_white_threshold", BACKGROUND_WHITE_THRESHOLD))
    convert_background_to_black = bool(config.get("convert_background_to_black", CONVERT_BACKGROUND_TO_BLACK))
    masked_instance_norm = bool(config.get("masked_instance_norm", True))
    set_masked_instance_norm_enabled(masked_instance_norm)
    if args.background_output_value is None:
        background_output_value = 1.0 if direction == "A2B" else 0.0
    else:
        background_output_value = args.background_output_value

    for index, path in enumerate(paths, start=1):
        my_print(f"[{index}/{len(paths)}] Predicting {path.name}", flush=True)
        image, mask = normalize_to_unit(
            read_image(path),
            channels=input_channels,
            low_pct=low_pct,
            high_pct=high_pct,
            percentile_uint8=percentile_uint8,
            background_black_threshold=background_black_threshold,
            background_white_threshold=background_white_threshold,
            background_mode=background_mode,
            convert_background_to_black=convert_background_to_black,
            return_mask=True,
        )
        prediction = run_generator_on_tiles(
            model=model,
            image=image,
            mask=mask,
            patch_size=args.patch_size,
            overlap=args.overlap,
            batch_size=args.batch_size,
            device=device,
            max_background_fraction=max_background_fraction,
            background_output_value=background_output_value,
        )
        if output_is_file:
            destination = output_path
        else:
            destination = output_path / f"{path.stem}{suffix}"
        save_prediction(destination, prediction, args.output_dtype)
        my_print(f"  wrote {destination}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Patch-based CycleGAN for large OCT and H&E TIFF images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train CycleGAN from random full-resolution patches.")
    train_parser.add_argument("--domain_a", type=str, default="input_images")
    train_parser.add_argument("--domain_b", type=str, default="input_images")
    train_parser.add_argument("--a_suffixes", type=str, default="_oct.tif,_oct.tiff")
    train_parser.add_argument("--b_suffixes", type=str, default="_section.tif,_section.tiff")
    train_parser.add_argument("--weakly_paired_sampling", dest="weakly_paired_sampling", action="store_true", default=True)
    train_parser.add_argument("--no_weakly_paired_sampling", dest="weakly_paired_sampling", action="store_false")
    train_parser.add_argument("--recursive", action="store_true")
    train_parser.add_argument("--work_dir", type=str, default="runs/oct_he_cyclegan")
    train_parser.add_argument("--resume", type=str, default="")
    train_parser.add_argument("--a_channels", type=int, default=1)
    train_parser.add_argument("--b_channels", type=int, default=3)
    train_parser.add_argument("--patch_size", type=int, default=512)
    train_parser.add_argument("--batch_size", type=int, default=1)
    train_parser.add_argument("--samples_per_epoch", type=int, default=2000)
    train_parser.add_argument("--steps", type=int, default=100000)
    train_parser.add_argument("--lr", type=float, default=2e-4)
    train_parser.add_argument("--decay_after", type=int, default=50000)
    train_parser.add_argument("--lambda_cycle", type=float, default=10.0)
    train_parser.add_argument("--lambda_identity", type=float, default=0.0)
    train_parser.add_argument("--ngf", type=int, default=64)
    train_parser.add_argument("--ndf", type=int, default=64)
    train_parser.add_argument("--n_blocks", type=int, default=9)
    train_parser.add_argument("--pool_size", type=int, default=50)
    train_parser.add_argument("--min_content_fraction", type=float, default=0.05)
    train_parser.add_argument(
        "--max_background_fraction",
        type=float,
        default=0.5,
        help="Reject patches when this fraction is pure/near black or pure/near white.",
    )
    train_parser.add_argument(
        "--a_background_mode",
        type=str,
        choices=["auto", "black", "white"],
        default="auto",
        help="How to infer domain A background before building foreground masks. Use white for inverted OCT with white background.",
    )
    train_parser.add_argument(
        "--b_background_mode",
        type=str,
        choices=["auto", "black", "white"],
        default="auto",
        help="How to infer domain B background before building foreground masks.",
    )
    train_parser.add_argument("--cache_gb", type=float, default=4.0)
    train_parser.add_argument("--num_workers", type=int, default=0)
    train_parser.add_argument("--device", type=str, default="auto")
    train_parser.add_argument("--amp", action="store_true")
    train_parser.add_argument("--a_low_pct", type=float, default=0.5)
    train_parser.add_argument("--a_high_pct", type=float, default=99.5)
    train_parser.add_argument("--b_low_pct", type=float, default=0.5)
    train_parser.add_argument("--b_high_pct", type=float, default=99.5)
    train_parser.add_argument(
        "--percentile_uint8",
        action="store_true",
        help="Use percentile normalization even for uint8 images. Default keeps RGB H&E as raw 0..255/255.",
    )
    train_parser.add_argument(
        "--masked_instance_norm",
        dest="masked_instance_norm",
        action="store_true",
        default=True,
        help="Compute instance normalization statistics from foreground pixels only.",
    )
    train_parser.add_argument(
        "--no_masked_instance_norm",
        dest="masked_instance_norm",
        action="store_false",
        help="Use ordinary CycleGAN instance normalization over the whole patch.",
    )
    train_parser.add_argument("--log_every", type=int, default=50)
    train_parser.add_argument("--preview_every", type=int, default=500)
    train_parser.add_argument("--save_every", type=int, default=5000)
    train_parser.add_argument("--full_preview_every", type=int, default=1000)
    train_parser.add_argument("--full_preview_overlap", type=int, default=64)
    train_parser.add_argument("--full_preview_batch_size", type=int, default=1)
    train_parser.add_argument("--full_preview_max_side", type=int, default=1800)
    train_parser.set_defaults(func=train)

    predict_parser = subparsers.add_parser("predict", help="Run tiled full-resolution inference and reassemble.")
    predict_parser.add_argument("--checkpoint", type=str, required=True)
    predict_parser.add_argument("--input", type=str, required=True)
    predict_parser.add_argument("--output", type=str, default="predictions")
    predict_parser.add_argument("--direction", type=str, choices=["A2B", "B2A"], default="A2B")
    predict_parser.add_argument("--input_suffixes", type=str, default="")
    predict_parser.add_argument("--include_prefix", type=str, default="")
    predict_parser.add_argument("--exclude_prefix", type=str, default="")
    predict_parser.add_argument("--recursive", action="store_true")
    predict_parser.add_argument("--patch_size", type=int, default=512)
    predict_parser.add_argument("--overlap", type=int, default=128)
    predict_parser.add_argument("--batch_size", type=int, default=4)
    predict_parser.add_argument("--device", type=str, default="auto")
    predict_parser.add_argument("--output_dtype", type=str, choices=["auto", "uint8", "uint16", "float32"], default="auto")
    predict_parser.add_argument(
        "--max_background_fraction",
        type=float,
        default=None,
        help="During tiled inference, replace input-background tiles above this fraction with pure white output. Defaults to the checkpoint training value.",
    )
    predict_parser.add_argument(
        "--background_output_value",
        type=float,
        default=None,
        help="Unit-scale value for masked output background. Default is 1.0 for A2B/H&E and 0.0 for B2A/OCT.",
    )
    predict_parser.set_defaults(func=predict)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
