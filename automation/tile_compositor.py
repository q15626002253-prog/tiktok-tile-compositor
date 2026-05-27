from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

from automation.paths import CACHE_DIR, ROOT_DIR


def _require_cv2():
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV dependencies are missing. Install them with: "
            "python -m pip install -r requirements.txt"
        ) from exc
    return cv2, np


def _localize_asset(uri: str) -> Path:
    if not uri:
        raise ValueError("Asset URL/path is empty.")

    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme in {"http", "https"}:
        filename = Path(parsed.path).name or "downloaded_asset"
        target = CACHE_DIR / "downloads" / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            urllib.request.urlretrieve(uri, target)
        return target

    if parsed.scheme == "file":
        return Path(urllib.request.url2pathname(parsed.path))

    path = Path(uri)
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path


def _load_image(path_or_url: str):
    cv2, np = _require_cv2()
    path = _localize_asset(path_or_url)
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def _load_mask(path_or_url: str, shape: tuple[int, int]):
    cv2, np = _require_cv2()
    if not path_or_url:
        return None

    path = _localize_asset(path_or_url)
    if not path.exists():
        raise FileNotFoundError(path)

    data = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read mask: {path}")
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8) * 255


def _write_image(path: Path, image) -> None:
    cv2, _np = _require_cv2()
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"Could not encode image: {path}")
    data.tofile(str(path))


def _order_quad(points):
    _cv2, np = _require_cv2()
    pts = np.asarray(points, dtype="float32")
    if pts.shape != (4, 2):
        raise ValueError("floor_points_json must contain exactly four [x, y] points.")

    ordered = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(4)

    ordered[0] = pts[sums.argmin()]
    ordered[2] = pts[sums.argmax()]
    ordered[1] = pts[diffs.argmin()]
    ordered[3] = pts[diffs.argmax()]
    return ordered


def parse_floor_points(raw: str):
    _cv2, np = _require_cv2()
    if not raw:
        raise ValueError("floor_points_json is empty.")

    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("points") or data.get("floor_points")

    points = np.asarray(data, dtype="float32")
    if points.ndim != 2 or points.shape[1] != 2 or len(points) != 4:
        raise ValueError(
            "floor_points_json must be four points in TL/TR/BR/BL order, "
            'for example [[120,980],[940,900],[1080,1600],[0,1650]].'
        )
    return _order_quad(points)


def _repeat_pattern_exact(pattern, width: int, height: int):
    _cv2, np = _require_cv2()
    if width <= 0 or height <= 0:
        raise ValueError("Output tile canvas must have positive dimensions.")

    tile_h, tile_w = pattern.shape[:2]
    if tile_w <= 0 or tile_h <= 0:
        raise ValueError("Pattern image has invalid dimensions.")

    repeat_x = math.ceil(width / tile_w)
    repeat_y = math.ceil(height / tile_h)
    tiled = np.tile(pattern, (repeat_y, repeat_x, 1))
    return tiled[:height, :width].copy()


def _as_float(value, default: float) -> float:
    if value in (None, ""):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value, default: bool) -> bool:
    if value in (None, ""):
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _rotate_pattern(pattern, angle_degrees: float):
    cv2, np = _require_cv2()
    if abs(angle_degrees) < 0.001:
        return pattern

    h, w = pattern.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        pattern,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def _resize_pattern_for_floor(pattern, canvas_width: int, tile_scale: float):
    cv2, _np = _require_cv2()
    # A 9:16 floor foreground usually reads well with about six 30 cm tiles
    # across the lower visible floor. tile_scale > 1 makes each tile larger.
    target_tile_width = max(48, int((canvas_width / 6.0) * max(tile_scale, 0.2)))
    ratio = target_tile_width / max(pattern.shape[1], 1)
    target_tile_height = max(48, int(pattern.shape[0] * ratio))
    return cv2.resize(pattern, (target_tile_width, target_tile_height), interpolation=cv2.INTER_AREA)


def _match_brightness(tile_float, before_float, mask, strength: float):
    cv2, np = _require_cv2()
    if not np.any(mask > 0):
        return tile_float

    floor = before_float[mask > 0]
    tile = tile_float[mask > 0]
    floor_mean = floor.mean(axis=0)
    tile_mean = tile.mean(axis=0)
    scale = floor_mean / np.maximum(tile_mean, 1.0)
    scale = np.clip(scale, 0.55, 1.05)
    matched = tile_float * (1.0 - strength) + (tile_float * scale.reshape(1, 1, 3)) * strength
    return np.clip(matched, 0, 255)


def _apply_luminance(tile_float, before, mask, shadow_strength: float):
    cv2, np = _require_cv2()
    gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shade = cv2.GaussianBlur(gray, (0, 0), sigmaX=45, sigmaY=45)
    floor_pixels = shade[mask > 0]
    mean_floor = float(floor_pixels.mean()) if floor_pixels.size else 128.0
    luminance = np.clip(shade / max(mean_floor, 1.0), 0.58, 1.12)
    luminance = (1.0 - shadow_strength) + (luminance * shadow_strength)
    return np.clip(tile_float * luminance[:, :, None], 0, 255)


def _soft_light(base_float, blend_float):
    _cv2, np = _require_cv2()
    base = np.clip(base_float / 255.0, 0, 1)
    blend = np.clip(blend_float / 255.0, 0, 1)
    result = np.where(
        blend < 0.5,
        2 * base * blend + base * base * (1 - 2 * blend),
        2 * base * (1 - blend) + np.sqrt(base) * (2 * blend - 1),
    )
    return np.clip(result * 255.0, 0, 255)


def _blend_floor(before, tile_float, mask, opacity: float, blend_mode: str, blur_amount: float, grain_amount: float):
    cv2, np = _require_cv2()
    before_float = before.astype(np.float32)

    if blur_amount > 0:
        sigma = max(0.01, blur_amount)
        tile_float = cv2.GaussianBlur(tile_float, (0, 0), sigmaX=sigma, sigmaY=sigma)

    tile_hsv = cv2.cvtColor(np.clip(tile_float, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    tile_hsv[:, :, 1] *= 0.88
    tile_hsv[:, :, 2] *= 0.92
    tile_float = cv2.cvtColor(np.clip(tile_hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    if blend_mode == "soft_light_multiply":
        blended = _soft_light(before_float, tile_float)
        blended = blended * 0.82 + tile_float * 0.18
    else:
        before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32)
        before_gray = cv2.GaussianBlur(before_gray, (0, 0), sigmaX=9, sigmaY=9)
        floor_pixels = before_gray[mask > 0]
        mean_floor = float(floor_pixels.mean()) if floor_pixels.size else 128.0
        multiplier = np.clip(before_gray / max(mean_floor, 1.0), 0.72, 1.05)
        blended = tile_float * multiplier[:, :, None]

    if grain_amount > 0:
        rng = np.random.default_rng(12345)
        noise = rng.normal(0, grain_amount * 255.0, tile_float.shape).astype(np.float32)
        blended = blended + noise

    alpha = cv2.GaussianBlur(mask, (0, 0), sigmaX=5, sigmaY=5).astype(np.float32) / 255.0
    alpha = np.clip(alpha * np.clip(opacity, 0.0, 1.0), 0.0, 1.0)[:, :, None]
    output = blended * alpha + before_float * (1.0 - alpha)
    return np.clip(output, 0, 255).astype(np.uint8)


def composite_floor(
    before_image_url: str,
    pattern_image_url: str,
    floor_points_json: str,
    output_path: Path,
    mask_output_path: Path | None = None,
    floor_mask_url: str = "",
    occlusion_mask_url: str = "",
    tile_scale: float | str = 1.0,
    tile_rotation: float | str = 0.0,
    opacity: float | str = 0.85,
    blend_mode: str = "multiply_luminance",
    shadow_strength: float | str = 0.25,
    brightness_match: bool | str = True,
    blur_amount: float | str = 0.4,
    grain_amount: float | str = 0.02,
) -> Path:
    """Composite the real tile pattern onto the floor using perspective warp.

    This function never generates or redraws the tile pattern. It only repeats
    the source pattern pixels, warps them into perspective, and blends local
    luminance from the original floor back onto the result.
    """

    cv2, np = _require_cv2()

    before = _load_image(before_image_url)
    pattern = _load_image(pattern_image_url)
    points = parse_floor_points(floor_points_json)

    img_h, img_w = before.shape[:2]
    tile_scale_value = _as_float(tile_scale, 1.0)
    tile_rotation_value = _as_float(tile_rotation, 0.0)
    opacity_value = _as_float(opacity, 0.85)
    shadow_strength_value = _as_float(shadow_strength, 0.25)
    brightness_match_value = _as_bool(brightness_match, True)
    blur_amount_value = _as_float(blur_amount, 0.4)
    grain_amount_value = _as_float(grain_amount, 0.02)

    top = np.linalg.norm(points[1] - points[0])
    bottom = np.linalg.norm(points[2] - points[3])
    left = np.linalg.norm(points[3] - points[0])
    right = np.linalg.norm(points[2] - points[1])
    canvas_w = max(64, int(max(top, bottom)))
    canvas_h = max(64, int(max(left, right)))

    scaled_pattern = _resize_pattern_for_floor(pattern, canvas_w, tile_scale_value)
    rotated_pattern = _rotate_pattern(scaled_pattern, tile_rotation_value)
    tiled = _repeat_pattern_exact(rotated_pattern, canvas_w, canvas_h)
    src_quad = np.array(
        [[0, 0], [canvas_w - 1, 0], [canvas_w - 1, canvas_h - 1], [0, canvas_h - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(src_quad, points)
    warped_tile = cv2.warpPerspective(
        tiled,
        matrix,
        (img_w, img_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, points.astype(np.int32), 255)
    floor_mask = _load_mask(floor_mask_url, (img_h, img_w))
    if floor_mask is not None:
        mask = cv2.bitwise_and(mask, floor_mask)

    occlusion_mask = _load_mask(occlusion_mask_url, (img_h, img_w))
    if occlusion_mask is not None:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(occlusion_mask))

    # Light erosion avoids painting over cabinet/fridge borders even when a
    # hand-drawn mask is slightly generous.
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)

    tile_float = warped_tile.astype(np.float32)
    if brightness_match_value:
        tile_float = _match_brightness(tile_float, before.astype(np.float32), mask, strength=0.72)
    tile_float = _apply_luminance(tile_float, before, mask, shadow_strength_value)
    output = _blend_floor(
        before,
        tile_float,
        mask,
        opacity=opacity_value,
        blend_mode=blend_mode or "multiply_luminance",
        blur_amount=blur_amount_value,
        grain_amount=grain_amount_value,
    )

    _write_image(output_path, output)

    if mask_output_path:
        _write_image(mask_output_path, mask)

    return output_path
