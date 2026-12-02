"""Inspect and stitch top-level numbered image fragments."""
from pathlib import Path
from io import BytesIO
import base64
import os
import tempfile
from PIL import Image, ImageColor
from services import assembly_common as common
from utils.parse import parse_bool, parse_exts, parse_int
from utils.tool_result import build_tool_result
from utils.merge_groups_core import group_by_prefix, merge_many, plan_geometry, source_sizes


def _plan(form,allowed=lambda p:True):
    src,out=common.folders(form,"merge_folder","merge_out_dir","combined",allowed)
    pattern=str(form.get("merge_glob") or "*_*.*").strip() or "*_*.*"
    if "/" in pattern or "\\" in pattern or "**" in pattern:
        raise ValueError("Filename pattern must match top-level files only.")
    exts=set(parse_exts(form.get("merge_exts"),default=[".png"]))
    if ".txt" in exts:
        raise ValueError("Image extensions must not include .txt.")
    orientation=form.get("merge_orientation","v")
    resize=form.get("merge_resize","auto")
    align=form.get("merge_align","center")
    gap=parse_int(form.get("merge_gap"),0)
    bg=str(form.get("merge_bg") or "#FFFFFF").strip()
    if orientation not in ("v","h") or resize not in ("auto","none","match-width","match-height") or align not in ("center","top","bottom","left","right"):
        raise ValueError("Invalid stitching layout.")
    if not 0<=gap<=100000:
        raise ValueError("Gap must be between 0 and 100000 pixels.")
    ImageColor.getcolor(bg,"RGB")
    skip,reverse,overwrite=[parse_bool(form.get("merge_"+k),default=False) for k in ("skip_single","reverse","overwrite")]
    files=sorted((p for p in src.glob(pattern) if p.is_file() and not p.is_symlink() and p.suffix.lower() in exts and allowed(p.resolve())),key=lambda p:(p.name.casefold(),p.name))
    groups=group_by_prefix(files)
    rows,issues=[],[]
    singles=existing=blocked=0
    occupied={p.name.casefold():p for p in out.iterdir()} if out.is_dir() else {}
    reserved=set()
    for prefix,pairs in sorted(groups.items(),key=lambda kv:(kv[0].casefold(),kv[0])):
        parts=[p for _,p in pairs]
        if reverse:
            parts.reverse()
        dest=out/(prefix+".png")
        if len(parts)==1 and skip:
            singles+=1
            continue
        key=dest.name.casefold()
        previous=occupied.get(key)
        if len({order for order,_ in pairs})!=len(pairs) or key in reserved or (previous and (previous.is_symlink() or not previous.is_file() or previous.name!=dest.name)):
            issues.append(f"{prefix}: ambiguous part numbering or unsafe output.")
            blocked+=1
            continue
        reserved.add(key)
        if previous and not overwrite:
            existing+=1
            continue
        try:
            sizes,w,h=plan_geometry(source_sizes(parts),orientation,gap,resize)
            if w*h>150_000_000:
                raise ValueError("Output exceeds 150 megapixels.")
        except (OSError,ValueError,Image.DecompressionBombError) as exc:
            issues.append(f"{prefix}: {exc}")
            blocked+=1
            continue
        state=previous.stat() if previous else None
        rows.append(dict(prefix=prefix,parts=parts,dest=dest,sizes=sizes,width=w,height=h,replace=bool(previous),
                         previous_state=(state.st_dev,state.st_ino,state.st_size,state.st_mtime_ns) if state else None))
    settings=[str(src),str(out),pattern,sorted(exts),orientation,resize,align,gap,bg,skip,reverse,overwrite,
              [(r["prefix"],[str(p) for p in r["parts"]],r["replace"],r["width"],r["height"]) for r in rows],issues,singles,existing]
    parts=sum(len(p) for p in groups.values())
    return dict(source=src,output=out,rows=rows,token=common.fingerprint(settings,files,out),orientation=orientation,
                resize=resize,align=align,gap=gap,bg=bg,issues=issues,singles=singles,existing=existing,
                blocked=blocked,unmatched=len(files)-parts,detected=len(groups),parts=parts)


def _thumbnail(row,p):
    w,h=row["width"],row["height"]
    scale=min(1,650/max(w,h))
    with Image.new("RGB",(max(1,round(w*scale)),max(1,round(h*scale))),p["bg"]) as canvas:
        offset=0
        for path,(tw,th) in zip(row["parts"],row["sizes"]):
            if p["orientation"]=="h":
                x,y=offset,0 if p["align"]=="top" else h-th if p["align"]=="bottom" else (h-th)//2
                offset+=tw+p["gap"]
            else:
                x,y=0 if p["align"]=="left" else w-tw if p["align"]=="right" else (w-tw)//2,offset
                offset+=th+p["gap"]
            size=(max(1,round(tw*scale)),max(1,round(th*scale)))
            with Image.open(path) as src:
                src.thumbnail(size)
                with src.convert("RGB") as rgb:
                    with rgb.resize(size,Image.Resampling.LANCZOS) as tile:
                        canvas.paste(tile,(round(x*scale),round(y*scale)))
        buffer=BytesIO()
        canvas.save(buffer,format="PNG")
        return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode("ascii")


def preview(form,allowed=lambda p:True):
    p=_plan(form,allowed)
    rows=[dict(source=r["prefix"],output=r["dest"].name,parts=len(r["parts"]),width=r["width"],height=r["height"],replace=r["replace"]) for r in p["rows"]]
    page=common.page_items(form,rows)
    selected=next((r for r in p["rows"] if r["prefix"]==form.get("assembly_group")),None)
    if selected is None and page["rows"]:
        selected=p["rows"][page["page"]*40]
    image=None
    thumbnail_error=""
    if selected:
        try:
            image=_thumbnail(selected,p)
        except (OSError,ValueError,Image.DecompressionBombError) as exc:
            thumbnail_error=str(exc)
    return dict(ok=True,token=p["token"],output_path=str(p["output"]),count=len(rows),parts=p["parts"],
                detected=p["detected"],existing=p["existing"],blocked=p["blocked"],singles=p["singles"],
                unmatched=p["unmatched"],issues=p["issues"][:30],conflicts=sum(r["replace"] for r in p["rows"]),
                selected=selected["prefix"] if selected else "",image=image,thumbnail_error=thumbnail_error,
                dimensions=f"{selected['width']} × {selected['height']} px" if selected else "",**page)


def _save(row,p):
    dest=row["dest"]
    fd,name=tempfile.mkstemp(prefix=".bb-stitch-",suffix=".png",dir=dest.parent)
    os.close(fd)
    tmp=Path(name)
    try:
        if any(part.is_symlink() for part in row["parts"]):
            raise ValueError("Source changed to a symbolic link.")
        with merge_many(row["parts"],p["orientation"],p["align"],p["gap"],p["bg"],p["resize"]) as image:
            image.save(tmp,format="PNG")
        with Image.open(tmp) as check:
            check.verify()
        if row["replace"]:
            if dest.is_symlink() or not dest.is_file():
                raise ValueError("Destination changed after planning.")
            state=dest.stat()
            if (state.st_dev,state.st_ino,state.st_size,state.st_mtime_ns)!=row["previous_state"]:
                raise ValueError("Destination changed during rendering; existing file preserved.")
            os.replace(tmp,dest)
        else:
            common.copy_exclusive(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)


def handle(form,ctx):
    with common.LOCK:
        try:
            p=_plan(form,ctx.get("assembly_allowed_path",lambda path:True))
            rows=p["rows"]
            lines=[f"Source: {p['source']}",f"Groups found: {p['detected']}",f"Groups to merge: {len(rows)} (writing to {p['output']})"]
            lines.extend(f"  {r['prefix']} -> {r['dest'].name} [{len(r['parts'])} parts]" for r in rows[:40])
            lines.extend(p["issues"])
            if parse_bool(form.get("merge_dry_run"),default=False):
                return build_tool_result("merge",lines+["Dry run: no files written."],ok=True,state="preview")
            common.require_review(form,p["token"])
            if not rows:
                raise ValueError("No eligible groups to stitch. Review the preview.")
            p["output"].mkdir(parents=True,exist_ok=True)
        except (OSError,ValueError,RuntimeError) as exc:
            return build_tool_result("merge",[str(exc)],ok=False,error=str(exc),scope="Image Stitcher")
        made=0
        errors=[]
        for row in rows:
            try:
                _save(row,p)
                made+=1
            except Exception as exc:
                errors.append(f"{row['prefix']}: {exc}")
        lines.extend(errors)
        lines.append(f"Done. Wrote {made} file(s) to: {p['output']}. Errors: {len(errors)}.")
        return build_tool_result("merge",lines,ok=not errors,error="Some groups failed." if errors else "",
            state="partial" if errors and made else "failed" if errors else "completed",scope="Image Stitcher",
            scanned=p["parts"],created=made,skipped=p["singles"]+p["existing"]+p["blocked"],
            conflicts=sum(r["replace"] for r in rows),warnings=p["blocked"]+p["unmatched"],errors=len(errors),
            output_path=str(p["output"]),issues=p["issues"]+errors,next_action="Inspect output and skipped groups.")
