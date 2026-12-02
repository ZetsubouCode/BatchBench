import numpy as np
from PIL import Image, ImageEnhance

# Slider inputs follow Windows Photos semantics: [-1, 1] ~= [-100, 100].


def _clamp(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except Exception:
        return 0.0


def _clip01(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, 1.0)


def _apply_exposure(arr: np.ndarray, ev: float) -> np.ndarray:
    if ev == 0:
        return arr
    return arr * pow(2.0, ev)


def _apply_contrast(arr: np.ndarray, contrast: float) -> np.ndarray:
    if contrast == 0:
        return arr
    pivot = 0.5
    factor = max(0.4, 1.0 + 0.6 * contrast)  # gentle range, avoid inversion
    return (arr - pivot) * factor + pivot


def _apply_brightness(arr: np.ndarray, brightness: float) -> np.ndarray:
    if brightness == 0:
        return arr
    # Midtone-weighted lift so highlights retain detail. Range capped to avoid washout.
    mid_weight = 1.0 - np.abs(arr - 0.5) * 2.0
    delta = brightness * 0.22 * (0.5 + 0.5 * mid_weight)
    return arr + delta


def _apply_highlights_shadows(arr: np.ndarray, highlights: float, shadows: float) -> np.ndarray:
    if highlights == 0 and shadows == 0:
        return arr
    lum = arr @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    out = arr
    if highlights != 0:
        mask = np.clip((lum - 0.5) / 0.5, 0.0, 1.0)
        adj = highlights * 0.35
        if highlights > 0:
            out = out + adj * mask[..., None] * (1.0 - out)
        else:
            out = out - (-adj) * mask[..., None] * out
    if shadows != 0:
        mask = np.clip((0.5 - lum) / 0.5, 0.0, 1.0)
        adj = shadows * 0.35
        if shadows > 0:
            out = out + adj * mask[..., None] * (1.0 - out)
        else:
            out = out - (-adj) * mask[..., None] * out
    return out


def _apply_white_balance(arr: np.ndarray, warmth: float, tint: float) -> np.ndarray:
    if warmth == 0 and tint == 0:
        return arr
    # Use a stronger, continuous opponent-channel curve so small slider moves
    # remain visible while preserving average brightness.
    temp = 0.55 * warmth
    green_magenta = 0.38 * tint
    r_gain = 1.0 + temp - 0.22 * green_magenta
    g_gain = 1.0 + green_magenta
    b_gain = 1.0 - temp - 0.22 * green_magenta
    gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32)
    gains = np.maximum(gains, 0.25)
    gains /= np.mean(gains)
    return arr * gains


def _apply_saturation(arr: np.ndarray, saturation: float) -> np.ndarray:
    if saturation == 0:
        return arr
    lum = arr @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    if saturation >= 0:
        factor = 1.0 + saturation
    else:
        factor = 1.0 + saturation * 0.85
    return lum[..., None] + (arr - lum[..., None]) * factor


def _apply_vignette(arr: np.ndarray, vig: float) -> np.ndarray:
    if vig <= 0:
        return arr
    h, w, _ = arr.shape
    y, x = np.ogrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    norm = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / np.sqrt(cx**2 + cy**2)
    mask = 1.0 - vig * (norm**2)
    mask = np.clip(mask, 0.0, 1.0)[..., None]
    return arr * mask


def _apply_legacy_preset(img: Image.Image, cfg: dict) -> Image.Image:
    ev = _clamp(cfg.get("exposure_ev", 0), -4.0, 4.0)
    brightness = _clamp(cfg.get("brightness", 0))
    contrast = _clamp(cfg.get("contrast", 0))
    highlights = _clamp(cfg.get("highlights", 0))
    shadows = _clamp(cfg.get("shadows", 0))
    saturation = _clamp(cfg.get("saturation", 0))
    warmth = _clamp(cfg.get("warmth", 0))
    tint = _clamp(cfg.get("tint", 0))
    sharpness = _clamp(cfg.get("sharpness", 0))
    vignette = max(0.0, float(cfg.get("vignette", 0)))

    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0

    arr = _clip01(_apply_exposure(arr, ev))
    arr = _clip01(_apply_brightness(arr, brightness))
    arr = _clip01(_apply_contrast(arr, contrast))
    arr = _clip01(_apply_highlights_shadows(arr, highlights, shadows))
    arr = _clip01(_apply_saturation(arr, saturation))
    arr = _clip01(_apply_white_balance(arr, warmth, tint))
    arr = _clip01(_apply_vignette(arr, vignette))

    out = Image.fromarray((arr * 255.0 + 0.5).astype("uint8"), mode="RGB")

    if sharpness != 0:
        out = ImageEnhance.Sharpness(out).enhance(max(0.0, 1.0 + sharpness * 1.5))
    return out

# Version 1 is deliberately unchanged for existing JSON presets and Pipeline.
# New studio presets explicitly opt into version 2.
ADJUSTMENT_KEYS = ("exposure_ev", "brightness", "contrast", "highlights",
                   "shadows", "saturation", "warmth", "tint", "sharpness", "vignette")


def normalize_adjustments(cfg, default_version=1):
    import math
    if not isinstance(cfg, dict):
        raise ValueError("Adjustments must be an object.")
    version = cfg.get("engine_version", default_version)
    if version not in (1, 2):
        raise ValueError("Unsupported adjustment engine.")
    out = {"engine_version": int(version)}
    for key in ADJUSTMENT_KEYS:
        value = float(cfg.get(key, 0))
        if not math.isfinite(value):
            raise ValueError(f"Invalid {key} value.")
        lo, hi = (-4, 4) if key == "exposure_ev" else ((0, 1) if key == "vignette" else (-1, 1))
        out[key] = max(lo, min(hi, value))
    return out


def _apply_v2(img, cfg):
    from PIL import ImageFilter
    c = normalize_adjustments(cfg, 2)
    rgb = img.convert("RGB")
    if not any(c[k] for k in ADJUSTMENT_KEYS):
        return rgb
    a = np.asarray(rgb, dtype=np.float32) / 255.0
    # Exposure is physical EV in linear light, then return to perceptual RGB.
    if c["exposure_ev"]:
        a = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
        a *= 2.0 ** c["exposure_ev"]
        a = np.where(a <= .0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - .055)
    weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    lum = a @ weights
    t = np.clip(lum, 0, 1)
    # Smooth tonal masks and a shared luminance delta preserve channel differences.
    mid = 4 * t * (1 - t)
    target = lum + c["brightness"] * .28 * mid
    target += c["shadows"] * .38 * (1 - t) ** 2 * (1 - .5 * t)
    target += c["highlights"] * .38 * t ** 2
    target += c["contrast"] * .65 * (t - .5) * (4 * t * (1 - t))
    a = a + (target - lum)[..., None]
    if c["warmth"] or c["tint"]:
        w, m = c["warmth"], c["tint"]
        gains = np.array([1 + .32*w + .13*m, 1 - .24*m, 1 - .32*w + .13*m], dtype=np.float32)
        gains /= gains @ weights
        a *= gains
    if c["saturation"]:
        lum = a @ weights
        a = lum[..., None] + (a - lum[..., None]) * (1 + c["saturation"])
    if max(a.shape[:2]) > 1:
        a = _apply_vignette(a, c["vignette"])
    out = Image.fromarray((_clip01(a) * 255 + .5).astype("uint8"), "RGB")
    sharp = c["sharpness"]
    if sharp > 0:
        # Modest radius and threshold to limit line-art halos.
        out = out.filter(ImageFilter.UnsharpMask(radius=1.1, percent=round(110*sharp), threshold=3))
    elif sharp < 0:
        out = ImageEnhance.Sharpness(out).enhance(1 + sharp)
    return out


def apply_preset(img: Image.Image, cfg: dict) -> Image.Image:
    if cfg.get("engine_version", 1) == 2:
        return _apply_v2(img, cfg)
    return _apply_legacy_preset(img, cfg)
