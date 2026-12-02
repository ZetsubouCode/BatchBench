# services/group_renamer.py
from typing import List, Iterable
from pathlib import Path
import re

from utils.io import readable_path
from utils.parse import parse_bool, parse_exts, parse_int
from utils.tool_result import build_tool_result


def _natural_key(s: str):
    parts = []
    for token in re.findall(r"\d+|\D+", s):
        if token.isdigit():
            parts.append((0, int(token)))
        else:
            parts.append((1, token.lower()))
    return parts


def _list_images(folder: Path, exts: set) -> List[Path]:
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]


def _order(items: Iterable[Path], how: str) -> List[Path]:
    how = (how or "name").lower()
    if how == "mtime":
        return sorted(items, key=lambda p: (p.stat().st_mtime, p.name.lower()))
    if how == "ctime":
        return sorted(items, key=lambda p: (p.stat().st_ctime, p.name.lower()))
    return sorted(items, key=lambda p: (_natural_key(p.name),p.name.casefold(),p.name))


from collections import Counter
from services import assembly_common as common


def _plan(form, allowed=lambda p: True):
    root,out=common.folders(form,"rn_root","rn_out","_renamed",allowed)
    exts=set(parse_exts(form.get("rn_exts"),default=[".png",".jpg",".jpeg",".webp"]))
    if ".txt" in exts:
        raise ValueError("Image extensions must not include .txt.")
    include=parse_bool(form.get("rn_include_txt"),default=False)
    move=parse_bool(form.get("rn_move_instead"),default=False)
    pad=max(1,parse_int(form.get("rn_pad"),3))
    part_pad=max(0,parse_int(form.get("rn_suffix_pad"),0))
    start=max(1,parse_int(form.get("rn_start"),1))
    sep=str(form.get("rn_sep") or "_")
    if pad>20 or part_pad>20 or start>10**15:
        raise ValueError("Numbering is too large.")
    if len(sep)>3 or any(c in '/\\<>:"|?*' or ord(c)<32 for c in sep):
        raise ValueError("Invalid filename separator.")
    orders=[form.get(k,"name") for k in ("rn_top_order","rn_folder_order","rn_inside_order")]
    def images(folder,order):
        return _order([p for p in _list_images(folder,exts) if not p.is_symlink() and allowed(p.resolve())],order)
    dirs=_order([p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and p.resolve()!=out
                 and p.name.casefold()!="_renamed" and allowed(p.resolve())],orders[1])
    if any(d.resolve() in out.parents for d in dirs):
        raise ValueError("Output must not be inside a scanned subfolder.")
    occupied={p.stem.casefold() for p in out.iterdir()} if out.is_dir() else set()
    rows,paths=[],[]
    missing=ambiguous=conflicts=groups=0
    seq=start
    def add(folder,imgs,grouped):
        nonlocal seq,missing,ambiguous,conflicts,groups
        if not imgs:
            return
        groups+=int(grouped)
        captions={}
        for p in folder.iterdir():
            if p.is_file() and not p.is_symlink() and p.suffix.lower()==".txt" and allowed(p.resolve()):
                captions.setdefault(p.stem.casefold(),[]).append(p)
        counts=Counter(p.stem.casefold() for p in imgs)
        for i,img in enumerate(imgs,1):
            stem=f"{seq:0{pad}d}"
            if grouped:
                stem+=sep+(f"{i:0{part_pad}d}" if part_pad else str(i))
            else:
                seq+=1
            matches=captions.get(img.stem.casefold(),[])
            txt=None
            if include:
                if len(matches)>1 or (matches and counts[img.stem.casefold()]>1):
                    ambiguous+=1
                    continue
                if matches:
                    txt=matches[0]
                else:
                    missing+=1
            bump=0
            while True:
                candidate=stem if not bump else f"{stem}-{bump}"
                if candidate.casefold() not in occupied:
                    occupied.add(candidate.casefold())
                    break
                bump+=1
            conflicts+=bool(bump)
            dst=out/(candidate+img.suffix.lower())
            dest=out/(candidate+".txt") if txt else None
            rows.append((img,dst,txt,dest,grouped and sep=="_" and not bump))
            paths.append(img)
            if txt:
                paths.append(txt)
        if grouped:
            seq+=1
    add(root,images(root,orders[0]),False)
    for folder in dirs:
        add(folder,images(folder,orders[2]),True)
    settings=[str(root),str(out),sorted(exts),include,move,pad,part_pad,start,sep,orders,
              [(str(a),str(b),str(c),str(d)) for a,b,c,d,_ in rows],missing,ambiguous]
    return dict(root=root,out=out,rows=rows,token=common.fingerprint(settings,paths,out),
                groups=groups,missing=missing,ambiguous=ambiguous,conflicts=conflicts,
                move=move,include=include,pad=pad,part_pad=part_pad,start=start,sep=sep,scanned=len(rows)+ambiguous)


def preview(form,allowed=lambda p:True):
    p=_plan(form,allowed)
    rows=[dict(source=str(a.relative_to(p["root"])),output=b.name,caption=bool(c)) for a,b,c,_,_ in p["rows"]]
    return dict(ok=True,token=p["token"],output_path=str(p["out"]),count=len(rows),scanned=p["scanned"],
                groups=p["groups"],captions=sum(r["caption"] for r in rows),missing=p["missing"],
                ambiguous=p["ambiguous"],conflicts=p["conflicts"],**common.page_items(form,rows))


def handle(form,ctx):
    with common.LOCK:
        try:
            p=_plan(form,ctx.get("assembly_allowed_path",lambda path:True))
            rows=p["rows"]
            lines=[f"Output: {p['out']}",
                   f"Numbering: pad={p['pad']}, suffix_pad={p['part_pad']}, start={p['start']}, sep={p['sep']!r}",
                   f"Planned renames: {len(rows)}",f"Mode: {'MOVE' if p['move'] else 'COPY'} | Include .txt: {p['include']}"]
            lines.extend(f"  {a.name} -> {b.name}"+(" (+txt)" if c else "") for a,b,c,_,_ in rows[:20])
            if parse_bool(form.get("rn_dry_run"),default=False):
                return build_tool_result("rename",lines+["Dry run: no files written."],ok=True,state="preview")
            common.require_review(form,p["token"])
            if not rows:
                raise ValueError("No eligible images to rename.")
            had_outputs=p["out"].is_dir() and any(p["out"].iterdir())
            p["out"].mkdir(parents=True,exist_ok=True)
        except (ValueError,OSError,RuntimeError) as exc:
            return build_tool_result("rename",[str(exc)],ok=False,error=str(exc),scope="Flatten & Renumber")
        done,issues,compatible=0,[],[]
        for a,b,c,d,grouped in rows:
            ok,error=common.transfer_pair(a,b,c,d,p["move"])
            if ok:
                done+=1
                if grouped:
                    compatible.append(b.stem.rsplit("_",1)[0])
            else:
                issues.append(f"{a}: {error}")
        lines.extend([f"Missing captions: {p['missing']}; ambiguous pairs skipped: {p['ambiguous']}."]+issues)
        lines.append(f"Done. {done} image(s) processed into: {p['out']}. Errors: {len(issues)}.")
        handoff=not had_outputs and not issues and not p["conflicts"] and not p["ambiguous"] and any(n>1 for n in Counter(compatible).values())
        return build_tool_result("rename",lines,ok=not issues,error="Some files failed." if issues else "",
            state="partial" if issues and done else "failed" if issues else "completed",
            scope="Flatten & Renumber",scanned=p["scanned"],changed=done,skipped=p["ambiguous"],
            conflicts=p["conflicts"],warnings=p["missing"]+p["ambiguous"],errors=len(issues),
            output_path=str(p["out"]),issues=issues,artifacts={"stitch_compatible":handoff},
            next_action="Review output and any skipped files.")
