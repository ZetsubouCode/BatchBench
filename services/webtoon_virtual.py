"""Bounded virtual vertical chapter, preserving legacy RGB alignment geometry."""
from contextlib import contextmanager
from pathlib import Path
from io import BytesIO
import warnings
from PIL import Image
from services import dataset_inspection as fs
from utils.merge_groups_core import plan_geometry

MAX_ROWS=2_000_000
MAX_PAGES=10000

class Chapter:
    def __init__(self,paths,resize,allowed=lambda p:True):
        self.pages=[]
        sizes=[]
        if not paths or len(paths)>MAX_PAGES:
            raise ValueError("Invalid chapter page count")
        for path in paths:
            path=Path(path)
            if not allowed(path) or fs.is_link(path) or path.resolve()!=path.absolute():
                raise ValueError("Unsafe source page")
            with warnings.catch_warnings():
                warnings.simplefilter("error",Image.DecompressionBombWarning)
                with Image.open(path) as im:
                    if im.width*im.height>fs.MAX_PIXELS or getattr(im,"n_frames",1)!=1:
                        raise ValueError("Oversized or animated source: "+path.name)
                    sizes.append(im.size)
        planned,self.width,self.height=plan_geometry(sizes,"v",0,resize)
        if self.height>MAX_ROWS:
            raise ValueError("Chapter exceeds coordinate safety limit")
        y=0
        for path,(w,h) in zip(paths,planned):
            if w*h>fs.MAX_PIXELS or self.width*h>fs.MAX_PIXELS:
                raise ValueError("Aligned page exceeds pixel budget: "+path.name)
            self.pages.append(dict(path=str(path),name=Path(path).name,x=(self.width-w)//2,y=y,width=w,height=h,stamp=fs.file_stamp(Path(path))))
            y+=h

    def __enter__(self): return self
    def __exit__(self,*args): return False

    def check(self,p):
        path=Path(p["path"])
        if fs.is_link(path) or path.resolve()!=path.absolute() or fs.file_stamp(path)!=p["stamp"]:
            raise ValueError("Source page changed: "+p["name"])
        return path

    @contextmanager
    def page(self,p):
        path=self.check(p)
        with fs.DECODE_LOCK,warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(path) as src:
                if src.width*src.height>fs.MAX_PIXELS or getattr(src,"n_frames",1)!=1:
                    raise ValueError("Unsafe source decode")
                with src.convert("RGB") as rgb:
                    im=rgb if rgb.size==(p["width"],p["height"]) else rgb.resize((p["width"],p["height"]),Image.Resampling.LANCZOS)
                    try:
                        if im.width==self.width:
                            yield im
                        else:
                            with Image.new("RGB",(self.width,im.height),"white") as padded:
                                padded.paste(im,(p["x"],0))
                                yield padded
                    finally:
                        if im is not rgb: im.close()
        self.check(p)

    def crop(self,box):
        x,y,X,Y=box
        if not (0<=x<X<=self.width and 0<=y<Y<=self.height):
            raise ValueError("Invalid panel bounds")
        if (X-x)*(Y-y)>fs.MAX_PIXELS:
            raise ValueError("Output exceeds 16 MP; split or trim the panel")
        result=Image.new("RGB",(X-x,Y-y),"white")
        try:
            for p in self.pages:
                a=max(y,p["y"]); b=min(Y,p["y"]+p["height"])
                if a>=b: continue
                with self.page(p) as im, im.crop((x,a-p["y"],X,b-p["y"])) as piece:
                    result.paste(piece,(0,a-y))
            return result
        except Exception:
            result.close()
            raise

    def thumbnail(self):
        scale=min(1,480/self.width,12000/self.height)
        w=max(1,round(self.width*scale)); h=max(1,round(self.height*scale))
        with Image.new("RGB",(w,h),"white") as result:
            for p in self.pages:
                a=round(p["y"]*scale); b=round((p["y"]+p["height"])*scale)
                if b<=a: continue
                with self.page(p) as im, im.resize((w,b-a),Image.Resampling.LANCZOS) as thumb:
                    result.paste(thumb,(0,a))
            import base64
            with BytesIO() as buffer:
                result.save(buffer,format="JPEG",quality=82)
                return base64.b64encode(buffer.getvalue()).decode("ascii")

    def preview(self,box,limit):
        # Bounded output preview even for very tall regions.
        x,y,X,Y=box
        if not (0<=x<X<=self.width and 0<=y<Y<=self.height):
            raise ValueError("Invalid preview bounds")
        scale=min(1,limit/max(X-x,Y-y))
        w=max(1,round((X-x)*scale)); h=max(1,round((Y-y)*scale))
        with Image.new("RGB",(w,h),"white") as result:
            for p in self.pages:
                a=max(y,p["y"]); b=min(Y,p["y"]+p["height"])
                if a>=b: continue
                top=round((a-y)*scale); bottom=round((b-y)*scale)
                if bottom<=top: continue
                with self.page(p) as im,im.crop((x,a-p["y"],X,b-p["y"])) as part,part.resize((w,bottom-top),Image.Resampling.LANCZOS) as thumb:
                    result.paste(thumb,(0,top))
            with BytesIO() as buffer:
                result.save(buffer,format="PNG")
                return buffer.getvalue()
