"""Sequential crop sessions. Drafts never modify image or caption files."""
from collections import Counter, OrderedDict
from pathlib import Path
from io import BytesIO
from uuid import uuid4
import hashlib
import json
import shutil
import os
import threading

from PIL import Image
from services import dataset_inspection as fs, image_culling as ic, duplicate_finder as df, dataset_health as health
from services import crop_geometry as geo, crop_recovery as recovery, quarantine as q
from services.image_fingerprints import sha256_file
from services.paths import user_path

LOCK=threading.RLock()
JOB=None
PREVIEWS=OrderedDict()
MAX_SESSION=32*1024*1024
MAX_REGIONS=12
DONE={"cropped","unchanged"}


def output_path(root,raw):
    p=Path(raw).expanduser()
    if not p.is_absolute():
        raise ValueError("Use an absolute destination folder")
    # Validate even if the destination does not yet exist.
    for ancestor in (p,*p.parents):
        if ancestor.exists() or ancestor.is_symlink():
            if fs.is_link(ancestor):
                raise ValueError("Output links and junctions are excluded")
    p=p.resolve()
    if p==root or root in p.parents or p in root.parents:
        raise ValueError("Output must be outside and not overlap the source")
    if any(x.casefold() in {"database","_temp","_quarantine","_recovery"} or x.casefold().endswith(("_quarantine","_recovery")) for x in p.parts):
        raise ValueError("Output cannot enter a protected folder")
    if p.exists() and not p.is_dir():
        raise ValueError("Output is not a folder")
    return p


def config(root,raw):
    if not isinstance(raw,dict):
        raise ValueError("Invalid crop options")
    mode=raw.get("mode","separate")
    scope=raw.get("scope","all")
    fmt=raw.get("format","same")
    recursive=raw.get("recursive",True)
    if mode not in {"separate","replace"} or scope not in {"all","marked"} or fmt not in {"same","png"} or type(recursive)!=bool:
        raise ValueError("Invalid crop options")
    if mode=="replace" and fmt!="same":
        raise ValueError("Replacement must preserve file format and extension")
    out=root if mode=="replace" else output_path(root,raw.get("output") or str(root.parent/(root.name+"_cropped")))
    rec=recovery.recovery_base(root).resolve()
    if out!=root and (out==rec or out in rec.parents or rec in out.parents):
        raise ValueError("Output overlaps recovery")
    return dict(mode=mode,scope=scope,format=fmt,recursive=recursive,output=str(out))


def session_path(root):
    p=user_path("data","sessions","crop_workspace",hashlib.sha256(str(root).encode()).hexdigest()+".json")
    if p.resolve()==root or root in p.resolve().parents:
        raise ValueError("Session storage must be outside dataset")
    return p


def read_session(root):
    p=session_path(root)
    if not p.exists():
        return None
    if p.stat().st_size>MAX_SESSION:
        raise ValueError("Saved session exceeds safety limit")
    d=q.read_json(p)
    if not isinstance(d,dict) or d.get("version")!=1 or d.get("root")!=str(root) or not isinstance(d.get("records"),dict):
        raise ValueError("Saved crop session is invalid")
    return d


def persist(job):
    raw=json.dumps(job,ensure_ascii=False,separators=(",",":")).encode()
    if len(raw)>MAX_SESSION:
        raise ValueError("Crop session exceeds safety limit")
    fs.atomic_bytes(session_path(Path(job["root"])),raw)


def summary(job):
    c=Counter(r["state"] for r in job["records"].values())
    return dict(ok=True,id=job["id"],root=job["root"],options=job["options"],cursor=job["cursor"],counts=dict(c),total=len(job["records"]),completed=sum(c[s] for s in DONE),warnings=job.get("warnings",[]))


def result(job):
    return {**summary(job),"records":list(job["records"].values())}


def get(job_id=None):
    if not JOB or job_id and JOB["id"]!=job_id:
        raise ValueError("Crop session expired; resume workspace")
    return JOB


def saved(root):
    root=df.root_path(root)
    try:
        d=read_session(root)
        if d:
            return dict(ok=True,exists=True,**{k:v for k,v in summary(d).items() if k!="ok"})
    except (OSError,ValueError,TypeError,KeyError) as exc:
        return dict(ok=True,exists=True,error=str(exc))
    return dict(ok=True,exists=False)


def candidates(root):
    return ic.crop_candidates(df.root_path(root))


def start(root,opt,reset=False):
    global JOB
    root=df.root_path(root)
    if any(p.casefold()=="_recovery" or p.casefold().endswith("_recovery") for p in root.parts):
        raise ValueError("Recovery folder cannot be edited")
    opt=config(root,opt)
    with LOCK:
        old=None
        p=session_path(root)
        if not reset:
            old=read_session(root)
        if not old and opt["mode"]=="separate":
            output=Path(opt["output"])
            if output.exists() and any(output.iterdir()):
                raise ValueError("New sessions require an empty output folder; choose another destination or resume the saved session")
        if old and old["options"]!=opt:
            raise ValueError("Saved session has different options; resume or explicitly start a new session")
        all_records,problems=ic.inventory(root,opt["recursive"])
        eligible=set(all_records) if opt["scope"]=="all" else set(candidates(root))
        previous=old["records"] if old else {}
        # Completed replacement candidates remain in the session after their marker clears.
        eligible.update(previous)
        records={}
        notes=[f"{path}: {reason}" for _,path,reason in problems][:50]
        journals={x["id"]:x for x in recovery.history(root)} if old else {}
        for path,r in all_records.items():
            if path not in eligible:
                continue
            row=dict(path=path,stamp=r["stamp"],caption=r["caption"],caption_stamp=r["caption_stamp"],caption_state=r["caption_state"],state="pending",draft=None,outputs=[],caption_review=[],operation=None,error="")
            prior=previous.get(path)
            if prior:
                journal=journals.get(prior.get("operation"))
                if prior.get("state")=="saving":
                    # A crash may have published files. Never retry blindly.
                    row.update(prior)
                    row.update(state="failed",error="Interrupted save; inspect Recovery before retrying")
                    if journal and journal.get("state")=="complete" and all(Path(x["path"]).is_file() and sha256_file(Path(x["path"]))==x["sha"] for x in journal["files"]):
                        row.update(state="unchanged" if journal["action"]=="keep" else "cropped",stamp=r["stamp"],outputs=[x["path"] for x in journal["files"] if Path(x["path"]).suffix.lower() in fs.IMAGE_EXTS],caption_review=journal.get("caption_review",[]),error="")
                elif prior.get("stamp")==r["stamp"]:
                    row.update(prior)
                    row.update(caption=r["caption"],caption_stamp=r["caption_stamp"],caption_state=r["caption_state"])
                    if row["state"] in DONE and any(not Path(x).is_file() for x in row["outputs"]):
                        row.update(state="changed",error="Previously saved output is missing")
                else:
                    row.update(state="changed",error="Source changed; previous draft invalidated")
            records[path]=row
        if set(previous)-set(records):
            notes.append(f"{len(set(previous)-set(records))} previous images no longer in inventory")
        cursor=old.get("cursor") if old else None
        if cursor not in records:
            cursor=next((p for p,r in records.items() if r["state"] not in DONE),next(iter(records),None))
        job=dict(version=1,id=uuid4().hex,root=str(root),options=opt,cursor=cursor,records=records,warnings=notes)
        if reset and p.exists():
            p.rename(p.with_name(p.stem+"-archived-"+uuid4().hex+".json"))
        persist(job)
        JOB=job
        return result(job)


def current():
    with LOCK:
        return result(JOB) if JOB else dict(ok=True,empty=True)


def valid(job,path):
    if not isinstance(path,str) or path not in job["records"]:
        raise ValueError("Image not in crop queue")
    r=job["records"][path]
    src=fs.safe_path(Path(job["root"]),path)
    if not src.is_file() or fs.file_stamp(src)!=r["stamp"]:
        raise ValueError("Source changed. Refresh session before editing")
    return r,src


def meta(job_id,path):
    with LOCK:
        job=get(job_id)
        r,src=valid(job,path)
        try:
            w,h,fmt=geo.header(src)
            return dict(ok=True,width=w,height=h,format=fmt,caption_state=r["caption_state"],editable=True)
        except (OSError,ValueError,MemoryError,Image.DecompressionBombWarning,Image.DecompressionBombError) as exc:
            return dict(ok=True,editable=False,error=str(exc),caption_state=r["caption_state"])


def preview(job_id,path,size):
    if size not in {"main","large","thumb"}:
        raise ValueError("Invalid preview size")
    with LOCK:
        job=get(job_id)
        _,src=valid(job,path)
        key=(str(src),tuple(fs.file_stamp(src)),size)
        if key in PREVIEWS:
            PREVIEWS.move_to_end(key)
            return BytesIO(PREVIEWS[key])
        with geo.opened(src) as (im,_):
            im.thumbnail(({"main":1024,"large":1536,"thumb":160}[size],)*2,Image.Resampling.LANCZOS)
            with im.convert("RGBA") as rgba:
                buf=BytesIO()
                rgba.save(buf,"PNG")
                data=buf.getvalue()
        PREVIEWS[key]=data
        while len(PREVIEWS)>32 or sum(map(len,PREVIEWS.values()))>16*1024*1024:
            PREVIEWS.popitem(last=False)
        return BytesIO(data)


def validate_draft(d,width,height,mode,final=True):
    if not isinstance(d,dict) or not isinstance(d.get("regions"),list) or not 1<=len(d["regions"])<=MAX_REGIONS:
        raise ValueError("Invalid crop regions")
    rotation=d.get("rotation",0)
    w,h=geo.dimensions(width,height,rotation)
    if mode=="replace" and len(d["regions"])!=1:
        raise ValueError("Multiple regions require Separate Output")
    policy=d.get("caption_policy","copy")
    if policy not in ({"copy","empty","none"} if final else {"copy","empty","none",""}):
        raise ValueError("Invalid caption policy")
    if final and len(d["regions"])>1 and ("caption_policy" not in d or not policy):
        raise ValueError("Choose a multiple-crop caption policy explicitly")
    return dict(rotation=rotation,regions=[list(geo.geometry(b,w,h)) for b in d["regions"]],caption_policy=policy)


def draft(job_id,path,d):
    with LOCK:
        job=get(job_id)
        r,src=valid(job,path)
        if r["state"] in DONE or r.get("operation"):
            raise ValueError("Saved or interrupted image is locked")
        # Validate against dimensions, never trust preview coordinates.
        w,h,_=geo.header(src)
        value=validate_draft(d,w,h,job["options"]["mode"],final=False)
        before=r.copy()
        cursor=job["cursor"]
        r.update(draft=value,state="draft",error="")
        job["cursor"]=path
        try:
            persist(job)
        except Exception:
            r.update(before)
            job["cursor"]=cursor
            raise
        return dict(ok=True,state="draft")


def navigate(job_id,path):
    with LOCK:
        job=get(job_id)
        if path not in job["records"]:
            raise ValueError("Unknown queue image")
        job["cursor"]=path
        persist(job)
        return dict(ok=True)


def suggest(job_id,path,rotation):
    with LOCK:
        _,src=valid(get(job_id),path)
        with geo.opened(src) as (im,_),geo.rotate(im,rotation) as rotated:
            return dict(ok=True,box=geo.border_suggestion(rotated))


def caption_source(root,r):
    members=q.pair_members(root,r["path"])
    captions=[p for p in members if p.suffix.lower()==".txt"]
    if r["caption_state"]=="ambiguous" or len(captions)>1:
        raise ValueError("Resolve ambiguous image/caption pair in Dataset Health")
    caption=captions[0] if captions else None
    if (caption.relative_to(root).as_posix() if caption else None)!=r["caption"] or (fs.file_stamp(caption) if caption else None)!=r["caption_stamp"]:
        raise ValueError("Caption changed; refresh session")
    return caption


def mark_culling(root,path,old_stamp,new_stamp,clear=True):
    """Preserve a valid prior Keep decision, never transfer a stale decision."""
    data=ic.load_session(root)
    if not data:
        return
    old=data["decisions"].get(path)
    if not isinstance(old,dict) or old.get("stamp")!=old_stamp or old.get("state")!="keep":
        return
    old.update(stamp=new_stamp,crop=not clear)
    data["undo"]=[]
    q.write_json(ic.session_path(root),data)
    if ic.JOB and ic.JOB["root"]==root:
        ic.JOB["cancel"].set()
        ic.JOB=None


def action(job_id,path,action,d=None):
    if action not in {"save","keep","defer"}:
        raise ValueError("Invalid crop action")
    with df.LOCK,health.LOCK,ic.LOCK,LOCK:
        job=get(job_id)
        if ic.other_busy():
            raise ValueError("Finish Dataset Health or Duplicate Finder first")
        r,src=valid(job,path)
        if r["state"] in DONE or r.get("operation"):
            raise ValueError("Image already saved or has an interrupted operation")
        root=Path(job["root"])
        opt=job["options"]
        output=Path(opt["output"])
        if action=="defer":
            r["state"]="deferred"
            persist(job)
            return {**summary(job),"record":r}
        caption=caption_source(root,r)
        source_hash=sha256_file(src)
        caption_hash=sha256_file(caption) if caption else None
        old_stamp=r["stamp"][:]
        def guard():
            valid(job,path)
            if sha256_file(src)!=source_hash or caption_source(root,r)!=caption or (caption and sha256_file(caption)!=caption_hash):
                raise ValueError("Source or caption changed during save")
        staged=[]
        folder=None
        journal=None
        outputs=[]
        review=[]
        try:
            if action=="save":
                with geo.opened(src) as (im,fmt):
                    d=validate_draft(d,im.width,im.height,opt["mode"])
                    if d["rotation"]==0 and d["regions"]==[[0,0,im.width,im.height]]:
                        action="keep"
                    else:
                        r["draft"]=d
                        with geo.rotate(im,d["rotation"]) as rotated:
                            for i,box in enumerate(d["regions"]):
                                rel=Path(path)
                                if len(d["regions"])>1:
                                    rel=rel.with_name(rel.stem+f"_crop{i+1:02d}"+rel.suffix)
                                target_fmt=fmt if opt["format"]=="same" else "PNG"
                                if opt["format"]=="png":
                                    rel=rel.with_suffix(".png")
                                dest=fs.safe_path(output,rel.as_posix())
                                if opt["mode"]=="separate":
                                    recovery.collision(dest)
                                tmp=recovery.stage(dest)
                                try:
                                    with rotated.crop(tuple(box)) as crop:
                                        geo.encode(crop,tmp,target_fmt)
                                    geo.verify(tmp,(box[2]-box[0],box[3]-box[1]),target_fmt)
                                    staged.append((tmp,dest,sha256_file(tmp)))
                                except Exception:
                                    tmp.unlink(missing_ok=True)
                                    raise
                                outputs.append(str(dest))
                                review.append(str(dest))
            if action=="keep" and opt["mode"]=="separate":
                dest=fs.safe_path(output,path)
                recovery.collision(dest)
                tmp=recovery.stage(dest)
                staged.append((tmp,dest,source_hash))
                shutil.copyfile(src,tmp)
                if sha256_file(tmp)!=source_hash:
                    raise ValueError("Original copy failed verification")
                outputs=[str(dest)]
            if opt["mode"]=="separate":
                policy=d["caption_policy"] if action=="save" and len(d["regions"])>1 else "copy"
                for deststr in outputs:
                    if policy=="none" or policy=="copy" and caption is None:
                        continue
                    dest=Path(deststr).with_suffix(caption.suffix if caption and policy=="copy" else ".txt")
                    recovery.collision(dest)
                    tmp=recovery.stage(dest)
                    staged.append((tmp,dest,caption_hash if policy=="copy" else hashlib.sha256(b"").hexdigest()))
                    if policy=="copy":
                        shutil.copyfile(caption,tmp)
                    if sha256_file(tmp)!=staged[-1][2]:
                        raise ValueError("Caption staging verification failed")
            if staged:
                folder,journal=recovery.create(root,path,output,opt["mode"],action)
                journal["caption_review"]=review
                recovery.write(folder,journal)
                r.update(operation=journal["id"],state="saving")
                persist(job)
                recovery.publish(folder,journal,staged,guard)
            else:
                guard()
                outputs=[str(src)]
            r.update(state="cropped" if action=="save" else "unchanged",outputs=outputs,caption_review=review,stamp=fs.file_stamp(src),error="")
        except Exception as exc:
            r.update(state="failed",error=str(exc))
            if journal and journal.get("state")=="failed" and not journal.get("files"):
                r["operation"]=None
            elif journal is None:
                r["operation"]=None
            persist(job)
            raise
        finally:
            for tmp,_,_ in staged:
                tmp.unlink(missing_ok=True)
        try:
            if opt["mode"]=="replace":
                ic.invalidate_related(root)
                mark_culling(root,path,old_stamp,r["stamp"])
            else:
                ic.invalidate_related(output)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            job["warnings"].append("Output saved; related session update failed: "+str(exc))
        persist(job)
        return {**summary(job),"record":r}


def include_remaining(job_id):
    with LOCK:
        job=get(job_id)
        if job["options"]["mode"]!="separate":
            raise ValueError("Include remaining is for separate output")
        root=Path(job["root"])
        job["options"]["scope"]="all"
        persist(job)
        return start(root,job["options"])


def history(root):
    with LOCK:
        return dict(ok=True,operations=recovery.history(df.root_path(root)))


def restore(root,op):
    with df.LOCK,health.LOCK,ic.LOCK,LOCK:
        root=df.root_path(root)
        if ic.other_busy():
            raise ValueError("Finish inspection first")
        d=recovery.restore(root,op)
        src=fs.safe_path(root,d["source"])
        ic.invalidate_related(root)
        if d["mode"]=="separate":
            ic.invalidate_related(Path(d["output"]))
        if JOB and JOB["root"]==str(root) and d["source"] in JOB["records"]:
            r=JOB["records"][d["source"]]
            try:
                if d["mode"]=="replace":
                    mark_culling(root,d["source"],r["stamp"],fs.file_stamp(src),False)
            except (OSError,ValueError):
                pass
            r.update(stamp=fs.file_stamp(src),state="pending",draft=None,outputs=[],caption_review=[],operation=None,error="")
            persist(JOB)
        return dict(ok=True,operation=d,session=result(JOB) if JOB and JOB["root"]==str(root) else None)


def report(job_id,fmt):
    with LOCK:
        job=get(job_id)
        if fmt=="json":
            return json.dumps(result(job),ensure_ascii=False,indent=2)
        lines=["BATCHBENCH CROP WORKSPACE",job["root"],str(job["options"]),str(summary(job)["counts"]),""]
        for r in job["records"].values():
            lines.append(r["state"].upper()+" | "+r["path"]+" | "+", ".join(r["outputs"])+( " | Caption review" if r["caption_review"] else "")+(" | "+r["error"] if r["error"] else ""))
        return "\n".join(lines+["","WARNINGS",*job["warnings"]])+"\n"
