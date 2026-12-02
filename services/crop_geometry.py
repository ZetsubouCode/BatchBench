"""Full-resolution crop geometry and safe single-image decoding."""
from contextlib import contextmanager
import warnings

import numpy as np
from PIL import Image, ImageOps
from services import dataset_inspection as fs

FORMATS = {"PNG","JPEG","WEBP","BMP"}
ROTATIONS = {0,90,180,270}


def geometry(box, width, height):
    if not isinstance(box,list) or len(box)!=4 or any(type(v)!=int for v in box):
        raise ValueError("Crop requires four integer source-pixel boundaries")
    x1,y1,x2,y2=box
    if not (0<=x1<x2<=width and 0<=y1<y2<=height):
        raise ValueError("Crop is outside the image or has zero area")
    return tuple(box)


def dimensions(width,height,rotation):
    if type(rotation)!=int or rotation not in ROTATIONS:
        raise ValueError("Rotation must be 0, 90, 180 or 270")
    return (height,width) if rotation in (90,270) else (width,height)


def header(path):
    with fs.DECODE_LOCK,warnings.catch_warnings():
        warnings.simplefilter("error",Image.DecompressionBombWarning)
        with Image.open(path) as source:
            if source.width*source.height>fs.MAX_PIXELS:
                raise ValueError("Image exceeds 16 MP decode safety limit")
            if getattr(source,"n_frames",1)!=1:
                raise ValueError("Animated image: keep original or defer")
            if source.format not in FORMATS:
                raise ValueError("Unsupported crop format: "+str(source.format))
            w,h=source.size
            if source.getexif().get(274,1) in (5,6,7,8):
                w,h=h,w
            return w,h,source.format


@contextmanager
def opened(path):
    with fs.DECODE_LOCK,warnings.catch_warnings():
        warnings.simplefilter("error",Image.DecompressionBombWarning)
        with Image.open(path) as source:
            if source.width*source.height>fs.MAX_PIXELS:
                raise ValueError("Image exceeds 16 MP decode safety limit")
            if getattr(source,"n_frames",1)!=1:
                raise ValueError("Animated image: keep original or defer")
            if source.format not in FORMATS:
                raise ValueError("Unsupported crop format: "+str(source.format))
            source.load()
            with ImageOps.exif_transpose(source) as oriented:
                yield oriented,source.format


def rotate(image,rotation):
    dimensions(*image.size,rotation)
    return image.transpose({90:Image.Transpose.ROTATE_270,180:Image.Transpose.ROTATE_180,270:Image.Transpose.ROTATE_90}[rotation]) if rotation else image.copy()


def encode(image,path,fmt):
    """No resize. Preserve ICC/DPI when supported; discard stale EXIF thumbnails."""
    if fmt not in FORMATS:
        raise ValueError("Unsupported output format")
    options={}
    if fmt in {"PNG","JPEG","WEBP"} and image.info.get("icc_profile"):
        options["icc_profile"]=image.info["icc_profile"]
    if fmt in {"PNG","JPEG","BMP"} and image.info.get("dpi"):
        options["dpi"]=image.info["dpi"]
    if fmt=="JPEG":
        if image.mode not in {"L","RGB","CMYK"}:
            raise ValueError("JPEG encoding would discard transparency or unsupported color mode")
        options.update(quality=95,subsampling=0)
    elif fmt=="WEBP":
        options.update(lossless=True,method=2)
    elif fmt=="PNG" and "transparency" in image.info:
        options["transparency"]=image.info["transparency"]
    # Preserve compatible palette and transparency; explicitly reject unsupported modes.
    if fmt=="BMP" and ("A" in image.getbands() or "transparency" in image.info):
        raise ValueError("BMP output cannot safely preserve alpha; choose PNG")
    image.info.pop("exif",None)
    image.info.pop("Raw profile type exif",None)
    image.save(path,format=fmt,**options)


def verify(path,expected,fmt):
    with Image.open(path) as im:
        if im.size!=expected or im.format!=fmt or getattr(im,"n_frames",1)!=1:
            raise ValueError("Encoded image validation failed")
        im.load()


def border_suggestion(image):
    """Conservative uniform edge runs. Returns draft only, never writes."""
    w,h=image.size
    with image.copy() as sample:
        sample.thumbnail((512,512),Image.Resampling.BOX)
        with sample.convert("RGBA") as rgba:
            a=np.asarray(rgba,dtype=np.int16)
    sh,sw=a.shape[:2]
    if min(sw,sh)<16:
        return None
    def run(lines):
        ref=lines[0]
        transparent=bool(np.max(ref[:,3])<=5)
        if not transparent and (np.max(ref,axis=0)-np.min(ref,axis=0)).max()>12:
            return 0
        color=np.median(ref,axis=0)
        n=0
        for row in lines[:max(1,int(len(lines)*.25))]:
            good=(row[:,3]<=5) if transparent else (np.max(np.abs(row-color),axis=1)<=12)
            if float(good.mean())<.99:
                break
            n+=1
        # Require a visible transition; never trim a wholly uniform image.
        if n<2 or n>=int(len(lines)*.25):
            return 0
        after=lines[n:min(n+3,len(lines))]
        if transparent:
            return n if np.mean(after[:,:,3]>15)>.05 else 0
        return n if np.mean(np.max(np.abs(after-color),axis=2)>20)>.05 else 0
    top,bottom=run(a),run(a[::-1])
    vertical=a.transpose(1,0,2)
    left,right=run(vertical),run(vertical[::-1])
    if not any((top,bottom,left,right)):
        return None
    # Round inward conservatively: leave a pixel of the detected margin.
    box=[max(0,int(left*w/sw)-1),max(0,int(top*h/sh)-1),min(w,w-int(right*w/sw)+1),min(h,h-int(bottom*h/sh)+1)]
    return list(geometry(box,w,h))
