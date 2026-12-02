"""Compact, local fingerprints for duplicate review and future comparisons."""
import hashlib
import warnings

import numpy as np
from PIL import Image, ImageOps
from services.dataset_inspection import DECODE_LOCK, MAX_PIXELS

VERSION = 1
CHUNK = 1024 * 1024
# DCT basis: eight low-frequency coefficients from 32 samples.
_x = np.arange(32) + .5
_DCT = np.cos(np.pi * np.arange(8)[:, None] * _x / 32)
_DCT[0] /= np.sqrt(2)


def sha256_file(path, cancelled=lambda: False):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            if cancelled():
                raise InterruptedError("Cancelled")
            block = stream.read(CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _bits(values):
    result = 0
    for value in values.flat:
        result = (result << 1) | int(value)
    return result


def _perceptual(im):
    gray = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = _DCT @ gray @ _DCT.T
    median = np.median(low.flatten()[1:])
    ph = _bits(low > median)
    dh = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    color = np.asarray(im.resize((8, 8), Image.Resampling.BOX), dtype=np.float64).mean(axis=(0, 1))
    return [ph, _bits(dh[:, 1:] > dh[:, :-1]), [round(float(v), 1) for v in color]]


def visual(path, mirrored=False):
    with DECODE_LOCK, warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as source:
            w, h = source.size
            if w * h > MAX_PIXELS:
                raise ValueError("Image exceeds safe decode pixel budget")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Animated image: exact scan only")
            fmt = source.format
            source.load()
            # Compare displayed orientation; transparent pixels are retained for
            # pixel identity, but composited for perceptual comparison.
            with ImageOps.exif_transpose(source) as oriented:
                with oriented.convert("RGBA") as rgba:
                    w, h = rgba.size
                    digest = hashlib.sha256(f"RGBA:{w}:{h}:".encode())
                    # Hash small strips, not an additional full-size bytes buffer.
                    for top in range(0, h, 32):
                        with rgba.crop((0, top, w, min(h, top+32))) as strip:
                            digest.update(strip.tobytes())
                    alpha = rgba.getchannel("A").getextrema()[0] < 255
                    rgba.thumbnail((128, 128), Image.Resampling.LANCZOS)
                    with Image.new("RGBA", rgba.size, "white") as background:
                        background.alpha_composite(rgba)
                        with background.convert("RGB") as rgb:
                            fp = _perceptual(rgb)
                            flipped = _perceptual(ImageOps.mirror(rgb)) if mirrored else None
                    return dict(width=w,height=h,format=fmt,alpha=alpha,pixel=digest.hexdigest(),perceptual=fp,mirror=flipped)


LIMITS = {"strict": (4, 6, 20, 1.12), "balanced": (8, 12, 38, 1.25), "broad": (12, 18, 65, 1.5)}


def distance(a, b, preset):
    ph, dh, color, ratio = LIMITS[preset]
    if max(a["width"]/a["height"], b["width"]/b["height"]) / min(a["width"]/a["height"], b["width"]/b["height"]) > ratio:
        return None
    best = None
    for variant in (b["perceptual"], b.get("mirror")):
        if variant is None:
            continue
        p = (a["perceptual"][0] ^ variant[0]).bit_count()
        d = (a["perceptual"][1] ^ variant[1]).bit_count()
        c = max(abs(x-y) for x,y in zip(a["perceptual"][2],variant[2]))
        if p <= ph and d <= dh and c <= color:
            candidate = (p,d,round(c,1),variant is b.get("mirror"))
            if best is None or candidate < best:
                best = candidate
    return best


def bands(value, threshold):
    """Pigeonhole index: at least one of threshold+1 bands matches."""
    offset = 0
    for i in range(threshold+1):
        width = 64//(threshold+1) + (i < 64%(threshold+1))
        yield i, (value >> offset) & ((1 << width)-1)
        offset += width
