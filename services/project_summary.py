"""Read-only project summaries; never resume, inventory, decode, or hash images."""
from pathlib import Path
from collections import Counter
import json
from services import project_manager as pm, tag_editor, image_culling as ic, crop_workspace as cw, duplicate_finder as df, dataset_health as dh, webtoon_refinement as wr, dataset_inspection as fs

LIMIT=32*1024*1024

def read(path):
    if not path.exists():return None
    if any(fs.is_link(p) for p in (path,*path.parents)) or path.stat().st_size>LIMIT:raise ValueError("Session unavailable or too large")
    d=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d,dict):raise ValueError("Invalid saved session")
    return d

def item(tool,state="not_started",**kw):
    return dict(tool=tool,state=state,**kw)

def progress(tool,completed,total,**kw):
    return item(tool,"completed" if total>0 and completed==total else "in_progress",completed=completed,total=total,**kw)

def tagging(p,root):
    if p["type"]!="structured": return item("tags","not_required",detail="Structured project required")
    d=read(tag_editor.tagging_session_path(Path(p["root"])))
    if not d:return item("tags")
    if pm.identity(d.get("project_root",p["root"]))!=pm.identity(p["root"]):raise ValueError("Tagging session root mismatch")
    images=d.get("images",{})
    if not isinstance(images,dict) or any(not isinstance(r,dict) for r in images.values()):raise ValueError("Invalid tagging session")
    rows=[r for r in images.values() if isinstance(r,dict) and not r.get("missing")]
    return progress("tags",sum(r.get("status")=="completed" for r in rows),len(rows),resume=True,detail="Last saved guided tagging progress")

def culling(root):
    d=read(ic.session_path(root))
    if not d:return item("culling")
    if d.get("root")!=str(root):raise ValueError("Session root mismatch")
    rows=list(d["decisions"].values())
    return progress("culling",sum(r["state"]!="unreviewed" for r in rows),len(rows),resume=True,marked=sum(r.get("crop") is True and r.get("state")=="keep" for r in rows),detail="Last saved decisions; validate on resume")

def crop(root):
    d=read(cw.session_path(root))
    if not d:return item("crop")
    if d.get("root")!=str(root):raise ValueError("Session root mismatch")
    rows=list(d["records"].values())
    result=progress("crop",sum(r["state"] in cw.DONE for r in rows),len(rows),resume=True,detail="Last saved crop queue")
    if any(r["state"] in {"failed","changed","saving"} for r in rows):result["state"]="attention"
    return result

def duplicates(root):
    d=read(df.cache_file(root,"reviews"))
    if not d:return item("duplicates")
    return item("duplicates","in_progress",resume=True,detail="Saved decisions; rescan to verify",reviewed=len(d.get("reviewed",{})),settings=d.get("settings",{}),reference=d.get("reference",""))

def refinement(p,root,allowed):
    sources=[root,Path(p["root"])]
    if p.get("webtoon_source"):
        sources.insert(0,pm.safe_folder(p["webtoon_source"],allowed))
    for source in dict.fromkeys(sources):
        d=read(wr.store_path(source))
        if not d:continue
        if d.get("root")!=str(source):raise ValueError("Session root mismatch")
        rows=list(d["chapters"].values())
        result=progress("webtoon",sum(r["state"]=="exported" for r in rows),len(rows),resume=True,source=str(source),form=d["form"],cursor=d.get("cursor"),detail="Last saved chapter progress")
        result["approved"]=sum(r["state"] in {"approved","exported"} for r in rows)
        if any(r["state"] in {"stale","failed"} for r in rows):result["state"]="attention"
        return result
    return item("webtoon",source=p.get("webtoon_source",""),detail="Choose source folder explicitly")

def health_snapshot(root):
    if not dh.LOCK.acquire(blocking=False):return None
    try:
        j=dh.JOB
        if not j or str(j["root"])!=str(root) or j["state"]!="done":return None
        r=j.get("report")
        if not r or not r.get("complete") or r.get("stale"):return None
        s=r["summary"]
        return dict(path=str(root),state="stale",recursive=bool(r.get("options",{}).get("recursive",True)),summary={k:s.get(k) for k in ("total_images","valid_pairs","missing_txt")},errorGroups=len(r.get("errors",[])),warningGroups=len(r.get("warnings",[])),otherGroups=sum(g.get("code")!="missing_captions" for g in [*r.get("errors",[]),*r.get("warnings",[])]),inspected_at=r.get("inspected_at"))
    finally:dh.LOCK.release()

def health(root,p):
    current=health_snapshot(root)
    saved=current or p.get("last_health")
    if saved and saved.get("path")==str(root):
        return item("health","attention" if saved["errorGroups"] or saved["warningGroups"] else "unknown",detail="Last recorded inspection; reinspection required for current readiness",snapshot=saved)
    return item("health","unknown",detail="Inspect explicitly")

def summarize(id,allowed):
    with pm.LOCK:p=dict(pm.find(pm.read(),id))
    info=pm.recognize(p["root"],allowed)
    if any(info[k]!=p[k] for k in ("root","dataset","type")):raise ValueError("Workspace layout changed; reopen explicitly")
    root=Path(p["dataset"])
    activities=[]
    for tool,fn in (("tags",lambda:tagging(p,root)),("culling",lambda:culling(root)),("crop",lambda:crop(root)),("duplicates",lambda:duplicates(root)),("webtoon",lambda:refinement(p,root,allowed)),("health",lambda:health(root,p))):
        try:a=fn()
        except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:a=item(tool,"attention",detail=str(exc))
        if tool in p.get("skipped",[]) and a["state"] in {"not_started","unknown"}:a["state"]="not_required"
        activities.append(a)
    trigger=""
    if p["type"]=="structured":
        prompt=Path(p["root"])/"prompt.txt"
        try:
            if prompt.is_file() and not fs.is_link(prompt) and allowed(prompt) and prompt.stat().st_size<=65536:trigger=tag_editor.extract_trigger_word(prompt)
        except OSError:pass
    return dict(project=p,activities=activities,trigger=trigger)
