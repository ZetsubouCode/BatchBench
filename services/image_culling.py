"""Keyboard-first local image review, with explicit guarded quarantine."""
from collections import OrderedDict, Counter, defaultdict
from pathlib import Path
from uuid import uuid4
from io import BytesIO
import hashlib
import json
import re
import threading
import time
import warnings

from PIL import Image, ImageOps
from services import dataset_inspection as fs, duplicate_finder as df, dataset_health as health, quarantine as q, culling_quality
from services.image_fingerprints import sha256_file
from services.paths import user_path

LOCK = threading.RLock()
PREVIEW_LOCK = threading.Lock()
FOREGROUND = threading.Event()
JOB = None
PLAN = None
PREVIEWS = OrderedDict()
MAX_IMAGES = 20000
MAX_SESSION = 32*1024*1024
PREVIEW_BYTES = 16*1024*1024
REASONS = {"wrong_character","poor_quality","obstructed","unwanted_outfit","composition","redundant","other"}
STATES = {"keep","maybe","reject","unreviewed"}


def config(raw):
    if not isinstance(raw,dict):
        raise ValueError("Invalid review options")
    mode=raw.get("mode","quick")
    if mode not in {"quick","assisted"}:
        raise ValueError("Invalid review mode")
    recursive=raw.get("recursive",True)
    if not isinstance(recursive,bool):
        raise ValueError("Invalid recursion setting")
    target=raw.get("target")
    if target is not None and (type(target)!=int or not 1<=target<=MAX_IMAGES):
        raise ValueError("Target must be between 1 and 20,000")
    return dict(mode=mode,recursive=recursive,target=target)


def session_path(root):
    key=hashlib.sha256(str(root).encode()).hexdigest()
    p=user_path("data","sessions","image_culling",key+".json")
    if root==p.resolve() or root in p.resolve().parents:
        raise ValueError("Review storage must be outside the dataset")
    return p


def load_session(root):
    p=session_path(root)
    if not p.exists():
        return {}
    if p.stat().st_size>MAX_SESSION:
        raise ValueError("Saved review is too large; retain it and start a new session explicitly")
    try:
        data=q.read_json(p)
        if not isinstance(data,dict) or data.get("version")!=1 or data.get("root")!=str(root) or not isinstance(data.get("decisions"),dict):
            raise ValueError("Unexpected saved review format")
        return data
    except (OSError,ValueError,TypeError) as exc:
        raise ValueError("Saved review could not be read. Start a new review explicitly to archive it: "+str(exc)) from exc


def natural(path):
    return tuple((0,int(p)) if p.isdigit() else (1,p.casefold()) for p in re.split(r"(\d+)",path))


def inventory(root,recursive):
    rows,problems=df.inventory(root,recursive)
    buckets=defaultdict(list)
    for r in rows:
        buckets[df.pairing_key(r["path"])].append(r)
    records={}
    for r in rows:
        if r["kind"]!="image":
            continue
        bucket=buckets[df.pairing_key(r["path"])]
        captions=[x for x in bucket if x["kind"]=="caption"]
        ambiguous=len(captions)>1 or sum(x["kind"]=="image" for x in bucket)!=1
        records[r["path"]]=dict(path=r["path"],stamp=r["stamp"],caption=captions[0]["path"] if len(captions)==1 and not ambiguous else None,
                                caption_stamp=captions[0]["stamp"] if len(captions)==1 and not ambiguous else None,
                                caption_state="ambiguous" if ambiguous else "present" if captions else "missing",
                                state="unreviewed",crop=False,reason="",info={},flags=[],analyzed=False)
    if len(records)>MAX_IMAGES:
        raise ValueError("Review limit is 20,000 images; choose a smaller folder")
    return dict(sorted(records.items(),key=lambda x:natural(x[0]))),problems


def persist(job):
    records=job["records"]
    data=dict(version=1,root=str(job["root"]),options=job["opt"],cursor=job["cursor"],
              decisions={p:dict(stamp=r["stamp"],state=r["state"],crop=r["crop"],reason=r["reason"]) for p,r in records.items()},
              undo=job["undo"][-40:])
    raw=json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()
    while len(raw)>MAX_SESSION and len(data["undo"])>1:
        data["undo"].pop(0)
        raw=json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()
    if len(raw)>MAX_SESSION:
        raise ValueError("Review exceeds safe session size")
    job["undo"]=data["undo"]
    fs.atomic_bytes(session_path(job["root"]),raw)


def saved(root):
    root=df.root_path(root)
    try:
        data=load_session(root)
    except ValueError as exc:
        return dict(ok=True,exists=True,error=str(exc))
    if not data:
        return dict(ok=True,exists=False)
    counts=Counter(d.get("state") for d in data["decisions"].values() if isinstance(d,dict))
    return dict(ok=True,exists=True,counts=dict(counts),total=len(data["decisions"]),options=data.get("options"),cursor=data.get("cursor"))


def other_busy():
    return bool((df.JOB and df.JOB["state"] in {"running","applying"}) or (health.JOB and health.JOB["state"]=="running"))


def public(r):
    return {k:v for k,v in r.items() if k not in {"caption_stamp"}}


def get(job_id=None):
    if not JOB or (job_id and JOB["id"]!=job_id):
        raise ValueError("Review expired. Resume from the dataset folder.")
    return JOB


def summary(job):
    counts=Counter(r["state"] for r in job["records"].values())
    return dict(ok=True,id=job["id"],root=str(job["root"]),options=job["opt"],cursor=job["cursor"],
                total=len(job["records"]),counts={k:counts[k] for k in sorted(STATES)},
                crop=sum(r["crop"] for r in job["records"].values()),analysis=job["analysis"],
                analyzed=job["analyzed"],revision=job["revision"],warnings=job["warnings"],can_undo=bool(job["undo"]))


def result(job):
    return {**summary(job),"records":[public(r) for r in job["records"].values()]}


def invalidate_plan():
    global PLAN
    PLAN=None


def start(root,opt,reset=False):
    global JOB
    root=df.root_path(root)
    with LOCK:
        if JOB and JOB.get("mutating"):
            raise ValueError("Finish the current file operation")
        records,problems=inventory(root,opt["recursive"])
        notes=[f"{p}: {d}" for _,p,d in problems]
        p=session_path(root)
        if reset and p.exists():
            # Archive previous review rather than silently discarding it.
            p.rename(p.with_name(p.stem+"-archived-"+uuid4().hex+".json"))
        data={} if reset else load_session(root)
        previous=data.get("decisions",{})
        changed=0
        for path,r in records.items():
            old=previous.get(path)
            if isinstance(old,dict):
                if old.get("stamp")!=r["stamp"]:
                    changed+=1
                    continue
                if old.get("state") in STATES:
                    r.update(state=old["state"],crop=old.get("crop") is True,reason=old.get("reason") if old.get("reason") in REASONS and old["state"]=="reject" else "")
        missing=len(set(previous)-set(records))
        added=len(set(records)-set(previous)) if data else 0
        if changed or missing or added:
            notes.append(f"Inventory updated: {added} added, {changed} changed (review reset), {missing} removed from scope")
        cursor=data.get("cursor")
        if cursor not in records:
            cursor=next((p for p,r in records.items() if r["state"]=="unreviewed"),next(iter(records),None))
        undo=[]
        # Undo entries are meaningful only when the inventory is unchanged.
        if not changed and not missing and not added and isinstance(data.get("undo"),list):
            for entry in data["undo"][-40:]:
                if isinstance(entry,dict) and isinstance(entry.get("cursor"),str) and isinstance(entry.get("changes"),dict) and all(k in records and isinstance(v,dict) and v.get("state") in STATES and type(v.get("crop"))==bool and v.get("reason","") in REASONS|{""} for k,v in entry["changes"].items()):
                    undo.append(entry)
        if JOB and JOB["root"]==root and JOB["opt"]["mode"]==opt["mode"] and not reset:
            for path,r in records.items():
                old=JOB["records"].get(path)
                if old and old["stamp"]==r["stamp"] and "changed" not in old["flags"]:
                    r.update(info=old["info"],flags=old["flags"],analyzed=old["analyzed"])
        analyzed=sum(r["analyzed"] for r in records.values())
        job=dict(id=uuid4().hex,root=root,opt=opt,records=records,cursor=cursor,undo=undo,
                 analysis="pending" if opt["mode"]=="assisted" else "off",analyzed=analyzed,revision=0,updates=[],warnings=notes[:100],cancel=threading.Event(),mutating=False)
        persist(job)
        if JOB:
            JOB["cancel"].set()
        JOB=job
        invalidate_plan()
        if opt["mode"]=="assisted":
            launch_analysis(job)
        return result(job)


def current(job_id=None,since=None):
    with LOCK:
        if not JOB and job_id is None:
            return dict(ok=True,empty=True)
        job=get(job_id)
        if since is None:
            return result(job)
        # Poll compact incremental quality results only.
        entries=job["updates"][max(0,since):max(0,since)+200]
        return {**summary(job),"updates":entries,"next_revision":max(0,since)+len(entries)}


def valid_record(job,path):
    if path not in job["records"]:
        raise ValueError("Image is outside this review")
    r=job["records"][path]
    target=fs.safe_path(job["root"],path)
    if not target.is_file() or fs.file_stamp(target)!=r["stamp"]:
        raise ValueError("Image changed or was removed. Refresh the inventory.")
    return r,target


def launch_analysis(job):
    def worker():
        with LOCK:
            job["analysis"]="running"
        for path in list(job["records"]):
            if job["records"][path]["analyzed"]:
                continue
            while not job["cancel"].is_set() and (FOREGROUND.is_set() or other_busy() or job["mutating"]):
                time.sleep(.08)
            if job["cancel"].is_set():
                break
            try:
                with LOCK:
                    if JOB is not job:
                        break
                    r,target=valid_record(job,path)
                found=culling_quality.inspect(target,True)
                if fs.file_stamp(target)!=r["stamp"]:
                    found=dict(info={},flags=["changed"])
            except (OSError,ValueError):
                found=dict(info={},flags=["changed"])
            with LOCK:
                if JOB is not job or job["cancel"].is_set():
                    break
                r.update(**found,analyzed=True)
                job["analyzed"]+=1
                job["updates"].append(dict(path=path,**found,analyzed=True))
                job["revision"]+=1
            # Give queued foreground preview requests an opportunity to acquire decode lock.
            time.sleep(.015)
        with LOCK:
            job["analysis"]="cancelled" if job["cancel"].is_set() else "complete"
    threading.Thread(target=worker,daemon=True,name="bb-culling-analysis").start()


def cancel_analysis(job_id):
    with LOCK:
        job=get(job_id)
        job["cancel"].set()
        return summary(job)


def details(job_id,path):
    with LOCK:
        job=get(job_id)
        r,target=valid_record(job,path)
        info=dict(r["info"])
        flags=list(r["flags"])
        analyzed=r["analyzed"]
        root=job["root"]
    if not info and not analyzed:
        FOREGROUND.set()
        try:
            found=culling_quality.inspect(target,False)
            info,flags=found["info"],found["flags"]
        finally:
            FOREGROUND.clear()
    with LOCK:
        if JOB is job and not r["analyzed"]:
            r.update(info=info,flags=flags)
    caption=""
    state=r["caption_state"]
    if r["caption"]:
        try:
            p=fs.safe_path(root,r["caption"])
            if p.stat().st_size>fs.MAX_CAPTION:
                raise ValueError("Caption exceeds read limit")
            caption=p.read_bytes().decode("utf-8-sig")
            state="present" if caption.strip() else "empty"
        except (OSError,ValueError,UnicodeError):
            state="unreadable"
    _,main=fs.caption_parts(caption)
    lines=caption.splitlines(keepends=True)
    return dict(ok=True,path=path,info=info,flags=flags,caption=caption,caption_state=state,
                caption_tags=sum(bool(t.strip()) for t in lines[main[0]].split(",")) if main else 0)


def preview(job_id,path,size):
    if size not in {"main","film","grid","original"}:
        raise ValueError("Invalid preview size")
    with LOCK:
        job=get(job_id)
        _,target=valid_record(job,path)
    limit={"main":1024,"film":160,"grid":256,"original":None}[size]
    FOREGROUND.set()
    try:
        with PREVIEW_LOCK, fs.DECODE_LOCK, warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            key=(str(target),tuple(fs.file_stamp(target)),size)
            if key in PREVIEWS:
                PREVIEWS.move_to_end(key)
                return BytesIO(PREVIEWS[key]),"image/png"
            with Image.open(target) as im:
                if im.width*im.height>fs.MAX_PIXELS:
                    raise ValueError("Preview exceeds pixel budget. Open original on disk.")
                if limit is None:
                    # Serve the original without re-encoding only for supported images.
                    if im.format not in {"PNG","JPEG","WEBP","BMP","GIF"}:
                        raise ValueError("Unsupported original format")
                    return target,Image.MIME.get(im.format,"application/octet-stream")
                im.thumbnail((limit,limit),Image.Resampling.LANCZOS)
                with ImageOps.exif_transpose(im) as oriented, oriented.convert("RGBA") as rgba:
                    buf=BytesIO()
                    rgba.save(buf,"PNG")
                    raw=buf.getvalue()
            PREVIEWS[key]=raw
            while len(PREVIEWS)>48 or sum(map(len,PREVIEWS.values()))>PREVIEW_BYTES:
                PREVIEWS.popitem(last=False)
            return BytesIO(raw),"image/png"
    finally:
        FOREGROUND.clear()


def decision_values(r):
    return {k:r[k] for k in ("state","crop","reason")}


def decide(job_id,paths,changes,cursor=None):
    if not isinstance(paths,list) or not paths or len(paths)>MAX_IMAGES or not all(isinstance(p,str) for p in paths) or len(set(paths))!=len(paths):
        raise ValueError("Invalid selection")
    if not isinstance(changes,dict) or not changes or set(changes)-{"state","crop","reason"}:
        raise ValueError("Invalid review changes")
    if "state" in changes and changes["state"] not in STATES or "crop" in changes and type(changes["crop"])!=bool or "reason" in changes and changes["reason"] not in REASONS|{""}:
        raise ValueError("Invalid review value")
    with LOCK:
        job=get(job_id)
        if job["mutating"]:
            raise ValueError("File operation in progress")
        if cursor is not None and cursor not in job["records"]:
            raise ValueError("Invalid review cursor")
        originals={}
        for p in paths:
            r,_=valid_record(job,p)
            originals[p]=decision_values(r)
        old_cursor=job["cursor"]
        old_undo=job["undo"][:]
        try:
            for p in paths:
                r=job["records"][p]
                r.update(changes)
                if r["state"]!="reject":
                    r["reason"]=""
            job["cursor"]=cursor if cursor is not None else paths[-1]
            job["undo"]=(old_undo+[dict(cursor=paths[0] if len(paths)==1 else old_cursor or paths[0],changes=originals)])[-40:]
            persist(job)
        except Exception:
            for p,v in originals.items():
                job["records"][p].update(v)
            job.update(cursor=old_cursor,undo=old_undo)
            raise
        invalidate_plan()
        return {**summary(job),"changed":[public(job["records"][p]) for p in paths]}


def cursor(job_id,path):
    with LOCK:
        job=get(job_id)
        if job["mutating"] or path not in job["records"]:
            raise ValueError("Invalid review cursor")
        old=job["cursor"]
        job["cursor"]=path
        try:
            persist(job)
        except Exception:
            job["cursor"]=old
            raise
        return dict(ok=True,cursor=path)


def undo(job_id):
    with LOCK:
        job=get(job_id)
        if job["mutating"] or not job["undo"]:
            raise ValueError("No review decision to undo")
        entry=job["undo"][-1]
        originals={}
        for p in entry["changes"]:
            r,_=valid_record(job,p)
            originals[p]=decision_values(r)
        old_cursor=job["cursor"]
        try:
            for p,v in entry["changes"].items():
                job["records"][p].update(v)
            job["cursor"]=entry["cursor"] if entry["cursor"] in job["records"] else next(iter(originals))
            job["undo"].pop()
            persist(job)
        except Exception:
            for p,v in originals.items():
                job["records"][p].update(v)
            job["cursor"]=old_cursor
            if not job["undo"] or job["undo"][-1] is not entry:
                job["undo"].append(entry)
            raise
        invalidate_plan()
        return {**summary(job),"changed":[public(job["records"][p]) for p in originals]}


def build_plan(job,paths):
    if not paths or not isinstance(paths,list) or not all(isinstance(p,str) for p in paths) or len(set(paths))!=len(paths):
        raise ValueError("Select rejected images")
    # Scope is re-enumerated to detect removed/added images or new sidecars.
    latest,problems=inventory(job["root"],job["opt"]["recursive"])
    if problems:
        raise ValueError("Inventory has unreadable or excluded paths; resolve before moving files")
    if set(latest)!=set(job["records"]):
        raise ValueError("Dataset inventory changed. Refresh review before moving files.")
    if len(paths)>=len(latest):
        raise ValueError("Keep at least one image in the working dataset")
    plan=[]
    for p in sorted(paths):
        r,target=valid_record(job,p)
        if r["state"]!="reject":
            raise ValueError("Only explicitly rejected images can be quarantined")
        now=latest[p]
        if r["caption_state"]=="ambiguous" or now["caption_state"]=="ambiguous":
            raise ValueError("Resolve ambiguous pair: "+p)
        if r["caption_stamp"]!=now["caption_stamp"] or r["caption"]!=now["caption"]:
            raise ValueError("Caption changed; refresh review: "+p)
        members=q.pair_members(job["root"],p)
        files=[]
        for member in members:
            stamp=fs.file_stamp(member)
            digest=sha256_file(member)
            if fs.file_stamp(member)!=stamp:
                raise ValueError("File changed during preview")
            files.append(dict(path=member.relative_to(job["root"]).as_posix(),sha=digest,size=stamp[0],state="pending"))
        plan.append(dict(image=p,state="pending",reason=r["reason"],files=files))
    return plan


def plan(job_id,paths=None):
    global PLAN
    with LOCK:
        job=get(job_id)
        if job["mutating"]:
            raise ValueError("File operation in progress")
        paths=[p for p,r in job["records"].items() if r["state"]=="reject"] if paths is None else paths
        changes=build_plan(job,paths)
        operation=uuid4().hex
        destination=q._operation_root(job["root"],operation,"culling")
        PLAN=dict(id=uuid4().hex,job=job_id,paths=paths,changes=changes,operation=operation)
        captions=sum(x["path"].lower().endswith(".txt") for c in changes for x in c["files"])
        return dict(ok=True,token=PLAN["id"],destination=str(destination),images=len(changes),captions=captions,missing=len(changes)-captions,
                    remaining=len(job["records"])-len(changes),bytes=sum(x["size"] for c in changes for x in c["files"]),paths=paths)


def invalidate_related(root):
    health_job=health.JOB
    if health_job and health_job.get("report") and (health_job["root"]==root or root in health_job["root"].parents or health_job["root"] in root.parents):
        health_job["report"].update(stale=True,complete=False,ok=False)
    active=df.JOB
    if active and active["state"] not in {"running","applying"}:
        if any(p and (p==root or p in root.parents or root in p.parents) for p in (active["root"],active["reference"])):
            active["state"]="stale"
            df.PLAN=df.COPY=None


def apply(job_id,token):
    global PLAN
    with df.LOCK, health.LOCK, LOCK:
        job=get(job_id)
        if other_busy() or job["mutating"]:
            raise ValueError("Finish Dataset Health or Duplicate Finder before moving files")
        if not PLAN or PLAN["job"]!=job_id or PLAN["id"]!=token:
            raise ValueError("Preview expired")
        expected=PLAN
        PLAN=None
        if build_plan(job,expected["paths"])!=expected["changes"]:
            raise ValueError("Files changed after preview")
        job["mutating"]=True
        job["cancel"].set()
        try:
            removing=set(expected["paths"])
            retained=[p for p in job["records"] if p not in removing]
            def guard(pair):
                # Check that at least one originally retained image still exists.
                if not any(fs.safe_path(job["root"],p).is_file() for p in retained):
                    raise ValueError("No retained image remains")
            outcome=q.execute(job["root"],expected["changes"],expected["operation"],guard,category="culling")
        finally:
            invalidate_related(job["root"])
            job["mutating"]=False
        try:
            refreshed=start(job["root"],job["opt"])
            return dict(ok=True,**outcome,review=refreshed)
        except (OSError,ValueError) as exc:
            return dict(ok=True,**outcome,refresh_error=str(exc))


def history(root):
    with LOCK:
        return dict(ok=True,operations=q.operations(df.root_path(root),"culling"))


def restore(root,operation,paths=None):
    root=df.root_path(root)
    with df.LOCK,health.LOCK,LOCK:
        if other_busy() or (JOB and JOB["mutating"]):
            raise ValueError("Finish current operation before restoring")
        outcome=q.restore(root,operation,paths,category="culling")
        invalidate_related(root)
        response=dict(ok=True,results=outcome)
        if JOB and JOB["root"]==root:
            try:
                response["review"]=start(root,JOB["opt"])
            except (OSError,ValueError) as exc:
                response["refresh_error"]=str(exc)
        return response


def report(job_id,fmt):
    with LOCK:
        job=get(job_id)
        data=result(job)
        if fmt=="json":
            return json.dumps(data,ensure_ascii=False,indent=2)
        lines=["BATCHBENCH IMAGE CULLING",f"Dataset: {data['root']}",f"Total: {data['total']}",f"Target: {job['opt']['target']}",f"Analysis: {data['analysis']}",str(data["counts"]),""]
        for r in data["records"]:
            lines.append(f"{r['state'].upper()} | {r['path']}"+(" | Needs crop" if r["crop"] else "")+(" | "+r["reason"] if r["reason"] else "")+(" | "+", ".join(r["flags"]) if r["flags"] else ""))
        lines.extend(["","WARNINGS",*data["warnings"]])
        return "\n".join(lines)+"\n"


def crop_candidates(root):
    """Stable future BB-04 read-only contract: kept, unchanged marked images."""
    root=df.root_path(root)
    data=load_session(root)
    result=[]
    for path,d in data.get("decisions",{}).items():
        if not isinstance(d,dict) or d.get("state")!="keep" or d.get("crop") is not True:
            continue
        try:
            p=fs.safe_path(root,path)
            if p.suffix.lower() in fs.IMAGE_EXTS and p.is_file() and fs.file_stamp(p)==d.get("stamp"):
                result.append(path)
        except (OSError,ValueError):
            continue
    return sorted(result,key=natural)
