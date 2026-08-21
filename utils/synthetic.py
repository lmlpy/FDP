from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy.ndimage import gaussian_filter
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


def _fade(t: np.ndarray) -> np.ndarray:
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def perlin_noise_2d(shape: Tuple[int, int], res: Tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Numpy Perlin noise adapted for DRAEM-style mask generation.

    Arbitrary image sizes are padded to a resolution-divisible canvas and cropped
    back, avoiding the divisibility assumption in many compact Perlin snippets.
    """
    h, w = shape
    ry, rx = res
    ry = max(1, min(ry, h))
    rx = max(1, min(rx, w))
    padded_h = int(math.ceil(h / ry) * ry)
    padded_w = int(math.ceil(w / rx) * rx)
    delta = (ry / padded_h, rx / padded_w)
    d = (padded_h // ry, padded_w // rx)
    grid = np.mgrid[0:ry:delta[0], 0:rx:delta[1]].transpose(1, 2, 0) % 1
    angles = 2 * np.pi * rng.random((ry + 1, rx + 1))
    gradients = np.dstack((np.cos(angles), np.sin(angles)))

    def tile_grads(slice_y, slice_x):
        g = gradients[slice_y, slice_x]
        return g.repeat(d[0], 0).repeat(d[1], 1)[:padded_h, :padded_w]

    g00 = tile_grads(slice(0, -1), slice(0, -1))
    g10 = tile_grads(slice(1, None), slice(0, -1))
    g01 = tile_grads(slice(0, -1), slice(1, None))
    g11 = tile_grads(slice(1, None), slice(1, None))
    n00 = np.sum(grid * g00, axis=2)
    n10 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1])) * g10, axis=2)
    n01 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1] - 1)) * g01, axis=2)
    n11 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1] - 1)) * g11, axis=2)
    t = _fade(grid)
    n0 = n00 * (1 - t[:, :, 0]) + t[:, :, 0] * n10
    n1 = n01 * (1 - t[:, :, 0]) + t[:, :, 0] * n11
    noise = math.sqrt(2) * ((1 - t[:, :, 1]) * n0 + t[:, :, 1] * n1)
    return noise[:h, :w]


def random_source_augmentation(image: Image.Image, rng: random.Random) -> Image.Image:
    """Photometric/source transforms inspired by the DRAEM anomaly pipeline."""
    ops = []
    ops.append(lambda x: ImageEnhance.Brightness(x).enhance(rng.uniform(0.6, 1.4)))
    ops.append(lambda x: ImageEnhance.Contrast(x).enhance(rng.uniform(0.6, 1.5)))
    ops.append(lambda x: ImageEnhance.Color(x).enhance(rng.uniform(0.2, 1.8)))
    ops.append(lambda x: ImageEnhance.Sharpness(x).enhance(rng.uniform(0.2, 2.0)))
    ops.append(lambda x: x.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 2.0))))
    ops.append(lambda x: ImageOps.solarize(x, threshold=rng.randint(64, 192)))
    ops.append(lambda x: ImageOps.posterize(x, bits=rng.randint(3, 7)))
    rng.shuffle(ops)
    out = image
    for op in ops[: rng.randint(1, 3)]:
        out = op(out)
    return out


def random_affine_source(image: Image.Image, size: Tuple[int, int], rng: random.Random) -> Image.Image:
    image = image.resize(size[::-1], Image.Resampling.BILINEAR)
    angle = rng.uniform(-45, 45)
    translate = [rng.uniform(-0.1, 0.1) * size[1], rng.uniform(-0.1, 0.1) * size[0]]
    scale = rng.uniform(0.7, 1.4)
    shear = [rng.uniform(-15, 15), rng.uniform(-15, 15)]
    tensor = TF.pil_to_tensor(image).float() / 255.0
    tensor = TF.affine(
        tensor, angle=angle, translate=[int(translate[0]), int(translate[1])],
        scale=scale, shear=shear, interpolation=InterpolationMode.BILINEAR,
    )
    return TF.to_pil_image(tensor.clamp(0, 1))


def make_draem_anomaly(
    normal: Image.Image,
    source: Image.Image,
    foreground: np.ndarray | None,
    rng: random.Random,
    np_rng: np.random.Generator,
    min_area_ratio: float = 0.001,
    max_tries: int = 20,
) -> Tuple[Image.Image, Image.Image, dict]:
    normal = normal.convert("RGB")
    h, w = normal.height, normal.width
    source = random_source_augmentation(source.convert("RGB"), rng)
    source = random_affine_source(source, (h, w), rng)
    normal_np = np.asarray(normal, dtype=np.float32) / 255.0
    source_np = np.asarray(source, dtype=np.float32) / 255.0

    chosen = None
    res_used = None
    for _ in range(max_tries):
        sx = 2 ** rng.randint(0, max(0, int(math.log2(max(w // 8, 1)))))
        sy = 2 ** rng.randint(0, max(0, int(math.log2(max(h // 8, 1)))))
        noise = perlin_noise_2d((h, w), (sy, sx), np_rng)
        noise = gaussian_filter(noise, sigma=rng.uniform(0.0, 1.5))
        threshold = rng.uniform(-0.15, 0.35)
        mask = (noise > threshold).astype(np.float32)
        if foreground is not None:
            fg = cv2.resize(foreground.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            mask *= (fg > 0.5).astype(np.float32)
        area = float(mask.mean())
        if area >= min_area_ratio:
            chosen = mask
            res_used = (sy, sx)
            break
    if chosen is None:
        chosen = np.zeros((h, w), dtype=np.float32)
        cy, cx = rng.randrange(h), rng.randrange(w)
        radius = max(2, min(h, w) // 40)
        cv2.circle(chosen, (cx, cy), radius, 1.0, -1)
        if foreground is not None:
            chosen *= (foreground > 0.5).astype(np.float32)
        res_used = (1, 1)

    # DRAEM-style convex blending plus a weak local intensity perturbation.
    beta = rng.uniform(0.1, 0.8)
    local_gain = rng.uniform(0.7, 1.3)
    anomaly = np.clip(source_np * local_gain, 0, 1)
    mask3 = chosen[..., None]
    mixed_region = beta * anomaly + (1.0 - beta) * normal_np
    output = normal_np * (1.0 - mask3) + mixed_region * mask3
    output = np.clip(output * 255.0, 0, 255).astype(np.uint8)
    mask_u8 = (chosen * 255).astype(np.uint8)
    metadata = {"beta": beta, "perlin_resolution": list(res_used), "area_ratio": float(chosen.mean())}
    return Image.fromarray(output), Image.fromarray(mask_u8), metadata


class BiRefNetPredictor:
    def __init__(
        self,
        model_id: str = "ZhengPeng7/BiRefNet_512x512",
        device: str | torch.device = "cuda",
        input_size: int = 512,
        threshold: float = 0.5,
    ):
        self.device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
        from transformers import AutoModelForImageSegmentation
        self.model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True)
        self.model.to(self.device).eval()
        self.input_size = input_size
        self.threshold = threshold
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @staticmethod
    def _extract_tensor(output):
        if torch.is_tensor(output):
            return output
        if isinstance(output, dict):
            for key in ("logits", "pred", "out", "mask"):
                if key in output:
                    return BiRefNetPredictor._extract_tensor(output[key])
            for value in reversed(list(output.values())):
                try:
                    return BiRefNetPredictor._extract_tensor(value)
                except (TypeError, ValueError):
                    pass
        if isinstance(output, (list, tuple)):
            for value in reversed(output):
                try:
                    return BiRefNetPredictor._extract_tensor(value)
                except (TypeError, ValueError):
                    pass
        raise TypeError(f"cannot extract BiRefNet logits from output type {type(output)}")

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> np.ndarray:
        original_size = (image.height, image.width)
        x = TF.pil_to_tensor(image.convert("RGB").resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)).float() / 255.0
        x = x.unsqueeze(0)
        x = (x - self.mean) / self.std
        output = self.model(x.to(self.device))
        logits = self._extract_tensor(output)
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
        logits = F.interpolate(logits.float(), size=original_size, mode="bilinear", align_corners=False)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        return (prob >= self.threshold).astype(np.uint8)


def load_foreground_mask(path: Path, expected_size: Tuple[int, int]) -> np.ndarray:
    mask = np.asarray(Image.open(path).convert("L").resize(expected_size, Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    return (mask > 0.5).astype(np.uint8)
