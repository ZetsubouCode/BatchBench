"""Conservative image-review hints, never selection decisions."""
import warnings

import numpy as np
from PIL import Image, ImageOps
from services import dataset_inspection as fs

VERSION = 1

def inspect(path, assisted=False):
    info, flags = {}, []
    with fs.DECODE_LOCK, warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(path) as im:
                w,h=im.size
                if im.getexif().get(274,1) in (5,6,7,8):
                    w,h=h,w
                frames=getattr(im,"n_frames",1)
                info.update(width=w,height=h,format=im.format,frames=frames)
                if min(w,h)<512:
                    flags.append("low_resolution")
                if max(w,h)>3*min(w,h):
                    flags.append("extreme_aspect")
                if w*h>fs.MAX_PIXELS:
                    flags.append("decode_skipped")
                    return dict(info=info,flags=flags)
                if frames>1:
                    flags.append("animated")
                if not assisted:
                    return dict(info=info,flags=flags)
                if frames>1:
                    flags.append("decode_skipped")
                    return dict(info=info,flags=flags)
                im.thumbnail((512,512),Image.Resampling.LANCZOS)
                with ImageOps.exif_transpose(im) as oriented, oriented.convert("RGBA") as rgba:
                    if rgba.getchannel("A").getextrema()[1]==0:
                        flags.append("transparent")
                    with Image.new("RGBA",rgba.size,"white") as bg:
                        bg.alpha_composite(rgba)
                        with bg.convert("L") as gray:
                            a=np.asarray(gray,dtype=np.float32)
                    if float(a.std())<2:
                        flags.append("nearly_blank")
                    if float((a<25).mean())>.9:
                        flags.append("very_dark")
                    if float((a>230).mean())>.9:
                        flags.append("very_bright")
                    if min(a.shape)>8:
                        lap=4*a[1:-1,1:-1]-a[:-2,1:-1]-a[2:,1:-1]-a[1:-1,:-2]-a[1:-1,2:]
                        if float(lap.var())<18:
                            flags.append("possible_blur")
                        # Require a broad, nearly uniform edge and contrasting interior.
                        for axis in (a,a.T):
                            n=max(2,int(axis.shape[0]*.08))
                            center=axis[n:-n]
                            if center.size and any(float(edge.std())<3 and abs(float(edge.mean())-float(center.mean()))>18 for edge in (axis[:n],axis[-n:])):
                                flags.append("solid_border")
                                break
        except (OSError,ValueError,SyntaxError,EOFError,Image.DecompressionBombWarning,Image.DecompressionBombError,MemoryError) as exc:
            flags.append("decode_skipped" if isinstance(exc,(Image.DecompressionBombWarning,Image.DecompressionBombError,MemoryError)) else "unreadable")
            info["error"]=str(exc)
    return dict(info=info,flags=flags)
