"""Persistent manual panel plans; asynchronous analysis/export, no source writes."""
from pathlib import Path
from uuid import uuid4
from collections import OrderedDict
from io import BytesIO
import hashlib
import json
import threading
import os

from services import webtoon_splitter as wt, dataset_inspection as fs, quarantine as q
from services.webtoon_virtual import Chapter
from services.image_fingerprints import sha256_file
from services.paths import user_path
from services.crop_geometry import border_suggestion

LOCK=threading.RLock()
SESSION=None
TASK=None
CANCEL=threading.Event()
PREVIEWS=OrderedDict()
MAX_PANELS=20000

def store_path(root):
    p=user_path("data","sessions","webtoon_refinement",hashlib.sha256(str(root).encode()).hexdigest()+".json")
    if p.resolve()==root or root in p.resolve().parents:
        raise ValueError("Session storage must be outside source")
    return p

def persist():
    raw=json.dumps(SESSION,ensure_ascii=False,separators=(",",":")).encode()
    if len(raw)>32*1024*1024: raise ValueError("Refinement session exceeds storage budget")
    fs.atomic_bytes(store_path(Path(SESSION["root"])),raw)

def idle():
    if TASK and TASK["state"]=="running": raise ValueError("Finish or cancel the active operation")

def session(id):
    if not SESSION or SESSION["id"]!=id: raise ValueError("Session expired; reopen refinement")
    return SESSION

def chapter(id,cid):
    s=session(id)
    if cid not in s["chapters"]: raise ValueError("Unknown chapter")
    return s["chapters"][cid]

def snapshot():
    return json.loads(json.dumps(SESSION))

def open_session(form,allowed,reset=False):
    global SESSION,TASK
    with LOCK:
        idle()
        TASK=None
        opts=wt._options(form)
        targets=wt._discover(opts,allowed)
        root=opts.folder
        path=store_path(root)
        old=None
        if path.exists() and not reset:
            if path.stat().st_size>32*1024*1024: raise ValueError("Saved session too large")
            old=q.read_json(path)
            if old.get("root")!=str(root) or old.get("version")!=1: raise ValueError("Invalid saved refinement")
        # Output and source configuration are frozen per session. Changes require explicit reset.
        clean={k:v for k,v in form.items() if k.startswith("wt_") and k not in {"wt_chapter","wt_dry_run","wt_overwrite"}}
        if old and old["form"]!=clean:
            raise ValueError("Saved settings differ. Restore saved settings or explicitly start a new refinement.")
        chapters={}
        for folder,pages in targets:
            info=wt._chapter_info(opts,folder,pages)
            cid=info["id"]
            files=[dict(path=str(p),stamp=fs.file_stamp(p)) for p in pages]
            c=dict(**info,files=files,state="pending",panels=[],stripes=[],map=[],width=0,height=0,selected=None,exports=[],error="",settings=clean)
            prior=old["chapters"].get(cid) if old else None
            if prior:
                c.update(prior)
                if prior["files"]!=files: c.update(state="stale",error="Page order or source files changed",files=files)
            chapters[cid]=c
        cursor=(old or {}).get("cursor") or form.get("wt_chapter")
        if cursor not in chapters: cursor=next(iter(chapters))
        value=dict(version=1,id=uuid4().hex,root=str(root),form=clean,chapters=chapters,cursor=cursor)
        if reset and path.exists(): path.rename(path.with_name(path.stem+"-archived-"+uuid4().hex+".json"))
        SESSION=value
        persist()
        return snapshot()

def saved(form,allowed):
    opts=wt._options(form)
    if not allowed(opts.folder): raise ValueError("Source outside allowed roots")
    p=store_path(opts.folder)
    if not p.exists(): return dict(exists=False)
    if p.stat().st_size>32*1024*1024: raise ValueError("Saved session too large")
    d=q.read_json(p)
    return dict(exists=True,form=d["form"],cursor=d["cursor"])

def virtual(c,allowed,verify_hash=False):
    if not c["map"]: raise ValueError("Analyze chapter first")
    obj=Chapter.__new__(Chapter)
    obj.pages=c["map"];obj.width=c["width"];obj.height=c["height"]
    for p in obj.pages:
        path=obj.check(p)
        if not allowed(path): raise ValueError("Source outside allowed roots")
        if verify_hash and sha256_file(path)!=p["sha"]: raise ValueError("Source bytes changed: "+p["name"])
    return obj

def validate_panels(c,panels):
    if not isinstance(panels,list) or len(panels)>MAX_PANELS: raise ValueError("Invalid panel list")
    result=[];last=0;ids=set()
    for p in panels:
        if not isinstance(p,dict): raise ValueError("Invalid panel")
        id=p.get("id");box=p.get("box")
        if not isinstance(id,str) or not id or len(id)>64 or id in ids: raise ValueError("Invalid panel ID")
        if not isinstance(box,list) or len(box)!=4 or any(type(v)!=int for v in box): raise ValueError("Use integer boundaries")
        x,y,X,Y=box
        if not (0<=x<X<=c["width"] and last<=y<Y<=c["height"]): raise ValueError("Panels must be ordered, non-overlapping, and inside chapter")
        if type(p.get("include"))!=bool or type(p.get("reviewed"))!=bool: raise ValueError("Invalid review state")
        result.append(dict(id=id,box=box,include=p["include"],reviewed=p["reviewed"],short=p.get("short") is True))
        ids.add(id);last=Y
    return result

def save(id,cid,panels,selected,approve=False):
    with LOCK:
        idle(); c=chapter(id,cid)
        if c["state"] in {"pending","stale","failed"}: raise ValueError("Analyze current sources first")
        value=validate_panels(c,panels)
        if approve and not any(p["include"] for p in value): raise ValueError("Include at least one panel before approval")
        before=c.copy(); cursor=SESSION["cursor"]
        c.update(panels=value,selected=selected if any(p["id"]==selected for p in value) else None,state="approved" if approve else "draft")
        SESSION["cursor"]=cid
        try: persist()
        except Exception:
            c.update(before); SESSION["cursor"]=cursor
            raise
        return snapshot()

def select_panel(id,cid,selected):
    with LOCK:
        idle(); c=chapter(id,cid)
        if selected is not None and not any(p["id"]==selected for p in c["panels"]):
            raise ValueError("Unknown panel")
        c["selected"]=selected
        SESSION["cursor"]=cid
        persist()
        return True


def navigate(id,cid):
    with LOCK:
        idle();chapter(id,cid);SESSION["cursor"]=cid;persist();return snapshot()

def status(id):
    with LOCK:
        session(id)
        return dict(task=dict(TASK) if TASK else None,session=snapshot() if not TASK or TASK["state"]!="running" else None)

def progress(done,total,message):
    with LOCK:
        TASK.update(done=done,total=total,message=message)
    if CANCEL.is_set(): raise InterruptedError("Cancelled")

def launch(id,kind,worker):
    global TASK
    with LOCK:
        idle();session(id)
        if not wt._SPLIT_LOCK.acquire(blocking=False): raise ValueError("Another splitter operation is running")
        CANCEL.clear();TASK=dict(id=uuid4().hex,kind=kind,state="running",done=0,total=0,message="Preparing",error="")
        def run():
            state="complete";error=""
            try:
                worker()
            except Exception as exc:
                state="cancelled" if isinstance(exc,InterruptedError) else "failed"
                error=str(exc)
            finally:
                with LOCK:
                    wt._SPLIT_LOCK.release()
                    TASK.update(state=state,error=error)
        threading.Thread(target=run,daemon=True,name="bb-webtoon-"+kind).start()
        return dict(TASK)

def cancel(id):
    with LOCK:
        session(id);CANCEL.set();return dict(TASK) if TASK else None

def analyze(id,cid,allowed,replace=False,overrides=None):
    with LOCK:
        idle();c=chapter(id,cid)
        if c["panels"] and not replace: raise ValueError("Confirm replacement of existing panel draft")
        form=dict(c["settings"])
        if overrides:
            keys={"wt_stripe_colors","wt_white_threshold","wt_row_ratio","wt_min_stripe","wt_max_gap","wt_min_panel"}
            form.update({k:v for k,v in overrides.items() if k in keys})
        opts=wt._options(form)
    def worker():
        try:
            targets=wt._discover(opts,allowed)
            paths=next((p for folder,p in targets if folder.relative_to(opts.folder).as_posix()==cid),None)
            if not paths: raise ValueError("Chapter no longer available")
            obj=Chapter(paths,opts.resize,allowed)
            for i,p in enumerate(obj.pages):
                progress(i,len(obj.pages),"Fingerprinting "+p["name"])
                p["sha"]=sha256_file(obj.check(p))
                obj.check(p)
            stripes,segments,short=wt._analyze(obj,opts,lambda n,total:progress(n,total,"Detecting separators"))
            panels=[dict(id=uuid4().hex,box=[0,a,obj.width,b],include=on,reviewed=False,short=not on) for (a,b),on in sorted([(s,True) for s in segments]+[(s,False) for s in short])]
            if len(panels)>MAX_PANELS: raise ValueError("Too many detected panels")
            with LOCK:
                c.update(width=obj.width,height=obj.height,map=obj.pages,stripes=stripes,panels=panels,state="analyzed",selected=panels[0]["id"] if panels else None,files=[dict(path=p["path"],stamp=p["stamp"]) for p in obj.pages],settings=form,error="")
                SESSION["cursor"]=cid;persist()
        except Exception as exc:
            with LOCK:
                c["error"]=str(exc)
                if not c["panels"]: c["state"]="failed"
                persist()
            raise
    return launch(id,"analysis",worker)

def image(id,cid,box,limit,allowed):
    with LOCK:
        idle();c=chapter(id,cid)
        if c["state"]=="stale": raise ValueError("Source changed")
        obj=virtual(c,allowed)
        if limit not in {160,768,1024}: raise ValueError("Invalid preview limit")
        if not isinstance(box,list) or len(box)!=4 or any(type(n)!=int for n in box): raise ValueError("Invalid preview geometry")
        key=(id,cid,tuple(box),limit,tuple(tuple(p["stamp"]) for p in obj.pages))
        if key not in PREVIEWS:
            raw=obj.preview(box,limit)
            if len(raw)>16*1024*1024: return BytesIO(raw)
            PREVIEWS[key]=raw
            while len(PREVIEWS)>48 or sum(map(len,PREVIEWS.values()))>16*1024*1024: PREVIEWS.popitem(last=False)
        else: PREVIEWS.move_to_end(key)
        return BytesIO(PREVIEWS[key])

def suggest(id,cid,box,allowed):
    with LOCK:
        idle();obj=virtual(chapter(id,cid),allowed)
        with obj.crop(box) as im:
            b=border_suggestion(im)
        return [box[0]+b[0],box[1],box[0]+b[2],box[3]] if b else None

def current_inventory(c,allowed):
    opts=wt._options(c["settings"])
    paths=next((pages for folder,pages in wt._discover(opts,allowed) if folder.relative_to(opts.folder).as_posix()==c["id"]),None)
    if paths is None or [str(p) for p in paths]!=[p["path"] for p in c["files"]]:
        raise ValueError("Source page order or inventory changed; reanalyze chapter")


def plan(id,ids,allowed):
    with LOCK:
        idle();s=session(id)
        if not isinstance(ids,list) or not ids or len(set(ids))!=len(ids): raise ValueError("Select approved chapters")
        rows=[]
        for cid in ids:
            c=chapter(id,cid)
            if any(part.casefold() in {"database","_temp","_quarantine","_recovery"} for part in Path(c["output"]).parts):
                raise ValueError("Choose an output outside protected reference or recovery folders")
            if c["state"] not in {"approved","exported"}: raise ValueError("Only approved chapters can export")
            current_inventory(c,allowed)
            obj=virtual(c,allowed)
            included=[p for p in c["panels"] if p["include"]]
            if not included: raise ValueError("No included panels")
            if any((p["box"][2]-p["box"][0])*(p["box"][3]-p["box"][1])>fs.MAX_PIXELS for p in included): raise ValueError("Split oversized panel before export")
            if wt._options(c["settings"]).save_strip and obj.width*obj.height>fs.MAX_PIXELS: raise ValueError("Merged strip exceeds 16 MP; disable strip output")
            rows.append(dict(id=cid,name=c["name"],included=len(included),excluded=len(c["panels"])-len(included),output=c["output"],strip=wt._options(c["settings"]).save_strip))
        digest=hashlib.sha256(json.dumps([(cid,s["chapters"][cid]["panels"],s["chapters"][cid]["files"],s["chapters"][cid]["settings"]) for cid in ids],sort_keys=True).encode()).hexdigest()
        return dict(chapters=rows,token=digest)

def fresh_destination(c,allowed):
    base=Path(c["output"])
    for i in range(1,10000):
        dest=base if i==1 else base.with_name(base.name+f"_v{i:03d}")
        if not allowed(dest) or dest.resolve()!=dest.absolute(): raise ValueError("Unsafe output path")
        if dest.exists() or dest.is_symlink(): continue
        try:
            dest.mkdir(parents=True,exist_ok=False)
            return dest
        except FileExistsError: continue
    raise ValueError("No free output revision")

def export(id,ids,token,allowed):
    with LOCK:
        preview=plan(id,ids,allowed)
        if preview["token"]!=token: raise ValueError("Export preview expired")
    def worker():
        total=sum(x["included"]+int(wt._options(chapter(id,x["id"])["settings"]).save_strip) for x in preview["chapters"]);done=0
        for row in preview["chapters"]:
            c=chapter(id,row["id"])
            current_inventory(c,allowed)
            obj=virtual(c,allowed,True)
            opts=wt._options(c["settings"])
            included=[p for p in c["panels"] if p["include"]]
            fingerprint=hashlib.sha256(json.dumps([c["files"],c["panels"],c["settings"]],sort_keys=True).encode()).hexdigest()
            expected=[]
            if opts.save_strip: expected.append((c["name"]+"_strip.png",[0,0,obj.width,obj.height]))
            pad=max(3,len(str(len(included))))
            expected.extend((f'{c["name"]}_{i:0{pad}d}.png',p["box"]) for i,p in enumerate(included,1))
            prior=next((e for e in reversed(c["exports"]) if e["fingerprint"]==fingerprint and e["state"] in {"partial","running"}),None)
            if prior:
                dest=Path(prior["destination"])
                verified={f["name"]:f for f in prior["files"]}
                if not allowed(dest) or dest.resolve()!=dest.absolute() or not dest.is_dir() or any(p.name not in verified for p in dest.iterdir()) or any(not (dest/n).is_file() or fs.is_link(dest/n) or sha256_file(dest/n)!=f["sha"] for n,f in verified.items()):
                    prior=None
            if not prior:
                dest=fresh_destination(c,allowed)
                prior=dict(destination=str(dest),fingerprint=fingerprint,state="running",files=[],error="")
                with LOCK: c["exports"].append(prior);persist()
            verified={f["name"]:f for f in prior["files"]}
            try:
                for name,box in expected:
                    progress(done,total,"Exporting "+name)
                    path=dest/name
                    if dest.resolve()!=dest.absolute() or not allowed(path): raise ValueError("Unsafe output")
                    if name not in verified:
                        if any(p.stem.casefold()==path.stem.casefold() for p in dest.iterdir()): raise ValueError("Output collision: "+name)
                        with obj.crop(box) as im:
                            if not wt._save_png(im,path,False): raise FileExistsError(str(path))
                        with LOCK:
                            prior["files"].append(dict(name=name,box=box,sha=sha256_file(path)));persist()
                    done+=1
                    progress(done,total,"Verified "+name)
                with LOCK: prior["state"]="complete";c["state"]="exported";persist()
            except Exception as exc:
                with LOCK: prior.update(state="partial",error=str(exc));persist()
                raise
    return launch(id,"export",worker)

def report(id,fmt):
    with LOCK:
        s=session(id)
        if fmt=="json": return json.dumps(s,ensure_ascii=False,indent=2)
        lines=["WEBTOON PANEL REFINEMENT",s["root"]]
        for c in s["chapters"].values():
            lines.append(f'{c["name"]} | {c["state"]}')
            for p in c["panels"]: lines.append(f'  {"INCLUDE" if p["include"] else "EXCLUDE"} {p["box"]}')
            for e in c["exports"]:
                lines.append(f'  {e["state"]}: {e["destination"]} ({len(e["files"])} files)')
                if e["error"]: lines.append(e["error"])
        return "\n".join(lines)+"\n"
