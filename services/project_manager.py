"""Local workspace library. Never creates or modifies dataset files."""
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json
import os
import threading

from services.paths import user_path
from services import dataset_inspection as fs

LOCK=threading.RLock()
MAX_BYTES=4*1024*1024
MAX_PROJECTS=500
TOOLS={"tags","health","duplicates","culling","crop","webtoon"}

def now():
    return datetime.now(timezone.utc).isoformat()

def registry_path():
    return user_path("data","projects","registry.json")

def read():
    path=registry_path()
    if not path.exists(): return {"version":1,"projects":[]}
    if fs.is_link(path) or path.stat().st_size>MAX_BYTES: raise ValueError("Project library exceeds storage limit")
    data=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data,dict) or data.get("version")!=1 or not isinstance(data.get("projects"),list):
        raise ValueError("Invalid project library; original retained")
    projects=data["projects"]
    if len(projects)>MAX_PROJECTS or any(not isinstance(p,dict) or any(not isinstance(p.get(k),str) for k in ("id","root","dataset","name","type")) or p["type"] not in {"structured","standalone"} for p in projects):
        raise ValueError("Invalid project entry; original library retained")
    if len({p["id"] for p in projects})!=len(projects):
        raise ValueError("Duplicate project identity; original library retained")
    return data

def write(data):
    raw=json.dumps(data,ensure_ascii=False,separators=(",",":")).encode("utf-8")
    if len(raw)>MAX_BYTES: raise ValueError("Project library exceeds storage limit")
    fs.atomic_bytes(registry_path(),raw)

def identity(path):
    return os.path.normcase(str(Path(path))).rstrip("/\\")

def safe_folder(raw,allowed):
    if not isinstance(raw,str) or not raw.strip(): raise ValueError("Choose a folder")
    p=Path(raw).expanduser()
    if not p.is_absolute(): raise ValueError("Use an absolute folder path")
    if any(fs.is_link(a) for a in (p,*p.parents)): raise ValueError("Links and junctions are not supported")
    p=p.resolve()
    if not allowed(p) or not p.is_dir() or p==p.parent: raise ValueError("Folder unavailable or outside allowed roots")
    if any(a.casefold() in {"database","_temp","_quarantine","_recovery"} or a.casefold().endswith(("_quarantine","_recovery")) for a in p.parts):
        raise ValueError("Reference, staging and recovery folders cannot be working projects")
    storage=registry_path().resolve()
    if p in storage.parents or storage.parent in p.parents: raise ValueError("Choose a folder outside BatchBench state storage")
    return p

def recognize(raw,allowed):
    root=safe_folder(raw,allowed)
    if root.name.casefold()=="dataset" and (root.parent/"database").is_dir():
        root=safe_folder(str(root.parent),allowed)
    structured=(root/"dataset").is_dir() and (root/"database").is_dir()
    if not structured and ((root/"database").exists() or ((root/"dataset").exists() and (root/"prompt.txt").exists())):
        raise ValueError("Incomplete structured project. Initialize explicitly in Tag Editor, or select a standalone image folder.")
    dataset=safe_folder(str(root/"dataset"),allowed) if structured else root
    if structured:
        safe_folder_ref=root/"database"
        if fs.is_link(safe_folder_ref) or not allowed(safe_folder_ref.resolve()): raise ValueError("Unsafe reference folder")
    return dict(root=str(root),dataset=str(dataset),type="structured" if structured else "standalone")

def find(data,id):
    for p in data["projects"]:
        if p["id"]==id:return p
    raise ValueError("Unknown project")

def library():
    with LOCK: return read()["projects"]

def open_project(raw,allowed):
    info=recognize(raw,allowed)
    with LOCK:
        data=read()
        p=next((p for p in data["projects"] if identity(p["root"])==identity(info["root"])),None)
        if p is None:
            if len(data["projects"])>=MAX_PROJECTS: raise ValueError("Project library full; remove unused entries")
            p=dict(id=uuid4().hex,name=Path(info["root"]).name,pinned=False,notes="",last_tool="",last_activity="",activity=[],skipped=[],**info)
            data["projects"].append(p)
        if any(p.get(k)!=info[k] for k in ("root","dataset","type")):
            p.update(context_revision=int(p.get("context_revision",0))+1,last_tool="",last_activity="",activity=[],skipped=[],last_health=None)
        p.update(info,last_opened=now())
        write(data)
        return p

def activate(id,allowed):
    with LOCK:
        data=read();p=find(data,id)
        info=recognize(p["root"],allowed)
        if info["root"]!=p["root"] or info["dataset"]!=p["dataset"] or info["type"]!=p["type"]:
            raise ValueError("Workspace layout changed; reopen or relocate explicitly")
        p["last_opened"]=now();write(data);return p

def edit(id,changes,allowed):
    if not isinstance(changes,dict):raise ValueError("Invalid project metadata")
    with LOCK:
        data=read();p=find(data,id)
        if "root" in changes:
            info=recognize(changes["root"],allowed)
            if any(x["id"]!=id and identity(x["root"])==identity(info["root"]) for x in data["projects"]):
                raise ValueError("Folder already registered")
            p.update(info,context_revision=int(p.get("context_revision",0))+1,last_tool="",last_activity="",activity=[],skipped=[],last_health=None,webtoon_source="")
        if "webtoon_source" in changes:
            raw=changes["webtoon_source"]
            if not isinstance(raw,str):raise ValueError("Invalid source folder")
            p["webtoon_source"]=str(safe_folder(raw,allowed)) if raw.strip() else ""
        if "name" in changes:
            name=changes["name"]
            if not isinstance(name,str) or not name.strip() or len(name)>120: raise ValueError("Display name required (120 characters maximum)")
            p["name"]=name.strip()
        if "notes" in changes:
            if not isinstance(changes["notes"],str) or len(changes["notes"])>4000: raise ValueError("Notes exceed 4000 characters")
            p["notes"]=changes["notes"]
        if "pinned" in changes:
            if type(changes["pinned"])!=bool: raise ValueError("Invalid pin")
            p["pinned"]=changes["pinned"]
        if "skipped" in changes:
            val=changes["skipped"]
            if not isinstance(val,list) or any(not isinstance(t,str) or t not in TOOLS for t in val): raise ValueError("Invalid skipped activity")
            p["skipped"]=sorted(set(val))
        write(data);return p

def forget(id):
    with LOCK:
        data=read();p=find(data,id);data["projects"].remove(p);write(data)
        return True

def record(id,tool,event,path=None):
    if tool not in TOOLS or event not in {"opened","resumed","completed","scan_completed","export_completed","operation_finished"}: raise ValueError("Invalid activity")
    health=None
    if tool=="health" and event=="scan_completed":
        from services.project_summary import health_snapshot
        health=health_snapshot(Path(path or ""))
    with LOCK:
        data=read();p=find(data,id)
        if path is not None and identity(path) not in {identity(p["root"]),identity(p["dataset"]),identity(p.get("webtoon_source") or p["root"])}:
            raise ValueError("Activity does not belong to this project")
        if health is not None and identity(health["path"])==identity(p["dataset"]):p["last_health"]=health
        p["last_tool"]=tool
        p["last_activity"]=now()
        if not p["activity"] or p["activity"][0]["tool"]!=tool or p["activity"][0]["event"]!=event:
            p["activity"]=[dict(tool=tool,event=event,time=p["last_activity"]),*p["activity"]][:20]
        write(data);return p

def blockers():
    """Nonblocking checks: never acquire another tool's lock while holding registry lock."""
    from services import image_culling as ic, crop_workspace as cw, duplicate_finder as df, dataset_health as dh, webtoon_splitter as wt, webtoon_refinement as wr
    blocked=[]
    for name,module in (("Image Culling",ic),("Crop Workspace",cw),("Duplicate Finder",df),("Dataset Health",dh),("Panel Refinement",wr)):
        lock=module.LOCK
        if not lock.acquire(blocking=False): blocked.append(name);continue
        try:
            j=getattr(module,"JOB",None)
            if j and (j.get("state") in {"running","applying"} or j.get("analysis") in {"running","pending"} or j.get("mutating")): blocked.append(name)
            if module is wr and wr.TASK and wr.TASK.get("state")=="running": blocked.append(name)
        finally:lock.release()
    if wt._SPLIT_LOCK.locked():blocked.append("Webtoon Splitter")
    from services.pipeline import PIPELINE_MANAGER
    from services import context_suggestions as suggestions
    for name,lock,active in (("Workflow",PIPELINE_MANAGER.lock,lambda:any(j.status in {"QUEUED","RUNNING"} for j in PIPELINE_MANAGER.jobs.values())),("Context Suggestions",suggestions._LOCK,lambda:any(j.status in {"queued","running"} for j in suggestions._JOBS.values()))):
        if not lock.acquire(blocking=False):blocked.append(name);continue
        try:
            if active():blocked.append(name)
        finally:lock.release()
    return sorted(set(blocked))
