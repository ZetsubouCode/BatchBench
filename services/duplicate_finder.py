"""Local duplicate scan, review decisions and guarded resolution."""
from collections import Counter, defaultdict, OrderedDict
from pathlib import Path
from uuid import uuid4
from io import BytesIO
from datetime import datetime, timezone
import hashlib
import json
import threading
import warnings

from PIL import Image, ImageOps
from services import dataset_inspection as fs, dataset_health, image_fingerprints as fp, quarantine as q
from services.paths import user_path

LOCK = threading.RLock()
JOB = None
PLAN = None
COPY = None
MAX_IMAGES = 20000
MAX_EDGES = 20000
MAX_COMPARISONS = 500000
CACHE_BYTES = 24*1024*1024
CACHE_ROOTS = 8
PREVIEWS = OrderedDict()
PREVIEW_LOCK = threading.Lock()
PREVIEW_BYTES = 16*1024*1024

def config(raw):
    raw = raw or {}
    if not isinstance(raw,dict):
        raise ValueError("Invalid scan settings")
    out={}
    for key,allowed,default in (
        ("mode",{"exact","visual"},"visual"),("sensitivity",set(fp.LIMITS),"balanced"),
        ("keeper",{"quality","tagging","balanced"},"balanced")):
        value=raw.get(key,default)
        if value not in allowed:
            raise ValueError("Invalid "+key)
        out[key]=value
    for key,default in (("recursive",True),("mirrored",False),("cache",True),("force",False)):
        value=raw.get(key,default)
        if not isinstance(value,bool):
            raise ValueError("Invalid "+key)
        out[key]=value
    return out

def root_path(root, writable=True):
    root=Path(root).resolve()
    if not root.is_dir() or root.parent==root:
        raise ValueError("Choose an existing dataset folder, not a drive root")
    if any(p.casefold() in {"_temp","_quarantine","_recovery"} or p.casefold().endswith(("_quarantine","_recovery")) for p in root.parts):
        raise ValueError("Staging and quarantine folders are excluded")
    if writable and any(p.casefold()=="database" for p in root.parts):
        raise ValueError("Reference database cannot be the working folder")
    if (root/"dataset").is_dir() and (root/"database").is_dir():
        raise ValueError("Select the project dataset subfolder instead")
    return root

def cache_file(root, kind="fingerprints"):
    key=hashlib.sha256(str(root).encode()).hexdigest()
    path=user_path("data","cache","duplicate_finder",kind,key+".json")
    if root==path.resolve() or root in path.resolve().parents:
        raise ValueError("App cache must be outside the dataset")
    return path

def load(path):
    try:
        if path.stat().st_size<=CACHE_BYTES:
            data=q.read_json(path)
            return data if isinstance(data,dict) else {}
    except (OSError,ValueError,TypeError):
        pass
    return {}

def store(path,data):
    raw=json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()
    if len(raw)>CACHE_BYTES:
        return False
    fs.atomic_bytes(path,raw)
    try:
        for old in sorted(path.parent.glob("*.json"),key=lambda p:p.stat().st_mtime_ns,reverse=True)[CACHE_ROOTS:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
    return True

def inventory(root, recursive):
    rows,_,problems=fs.inventory(root,recursive)
    return [r for r in rows if not any(p.casefold() in {"database","_quarantine","_temp","_recovery"} or p.casefold().endswith(("_quarantine","_recovery")) for p in Path(r["path"]).parts)],problems

def describe_caption(root, image, bucket):
    captions=[r for r in bucket if r["kind"]=="caption"]
    images=[r for r in bucket if r["kind"]=="image"]
    if len(images)!=1 or len(captions)>1:
        return dict(caption_state="ambiguous",caption=None,caption_hash=None,tags=0)
    if not captions:
        return dict(caption_state="missing",caption=None,caption_hash=None,tags=0)
    rel=captions[0]["path"]
    try:
        p=fs.safe_path(root,rel)
        if p.stat().st_size>fs.MAX_CAPTION:
            raise ValueError("Caption too large")
        raw=p.read_bytes()
        text=raw.decode("utf-8-sig")
        lines,main=fs.caption_parts(text)
        tags=sum(bool(x.strip()) for x in lines[main[0]].split(",")) if main else 0
        return dict(caption_state="present" if tags else "empty",caption=rel,caption_hash=hashlib.sha256(raw).hexdigest(),tags=tags)
    except (OSError,ValueError,UnicodeError):
        return dict(caption_state="unreadable",caption=rel,caption_hash=None,tags=0)

def pairing_key(path):
    return str(Path(path).with_suffix("")).replace("\\","/").casefold()

def keeper(records,preference):
    def rank(r):
        # Prefer protected reference in cross-folder mode. Tag count is not
        # a quality score: a nonempty caption alone signals prior work.
        quality=(bool(r.get("pixel")),r.get("width",0)*r.get("height",0),r.get("format") in {"PNG","BMP"},bool(r.get("alpha")))
        caption=r["caption_state"]=="present"
        order=(caption,*quality) if preference=="tagging" else (*quality,caption) if preference=="quality" else (quality[0],caption,*quality[1:])
        return (not r["writable"],*order)
    return max(sorted(records,key=lambda r:r["id"]),key=rank)["id"]

def valid_cached(old,key,mode):
    if not isinstance(old,dict) or old.get("key")!=key or not isinstance(old.get("data"),dict):
        return False
    d=old["data"]
    if d.get("sha") and (not isinstance(d["sha"],str) or len(d["sha"])!=64):
        return False
    if mode=="exact":
        return True
    if not all(isinstance(d.get(k),int) and 0<d[k]<=fs.MAX_PIXELS for k in ("width","height")) or not isinstance(d.get("pixel"),str) or len(d["pixel"])!=64:
        return False
    def valid(v):
        return isinstance(v,list) and len(v)==3 and all(isinstance(x,int) and 0<=x<2**64 for x in v[:2]) and isinstance(v[2],list) and len(v[2])==3 and all(isinstance(x,(int,float)) and 0<=x<=255 for x in v[2])
    return valid(d.get("perceptual")) and (valid(d.get("mirror")) if key[-1] else d.get("mirror") is None)


def scan(root, reference, opt, progress=lambda *a:None, cancelled=lambda:False):
    roots=[root]+([reference] if reference else [])
    rows={}
    input_count=0
    errors=[]
    fingerprints={}
    input_snapshots=[]
    for ix,folder in enumerate(roots):
        listed,problems=inventory(folder,opt["recursive"])
        input_snapshots.append([(r["path"],r["stamp"]) for r in listed])
        errors.extend({"path":f"{folder}: {p}","reason":d} for _,p,d in problems)
        buckets=defaultdict(list)
        for r in listed:
            buckets[pairing_key(r["path"])].append(r)
        for r in listed:
            if r["kind"]!="image":
                continue
            rid=f"{ix}:{r['path']}"
            rows[rid]={**r,"id":rid,"source":ix,"writable":ix==0,**describe_caption(folder,r,buckets[pairing_key(r["path"])])}
            input_count+=1
    if input_count>MAX_IMAGES:
        raise ValueError("Dataset exceeds 20,000 image scan limit; split the scan scope")
    sizes=Counter(r["stamp"][0] for r in rows.values())
    caches=[load(cache_file(folder)) if opt["cache"] and not opt["force"] else {} for folder in roots]
    cache_hits=0
    for n,r in enumerate(rows.values()):
        if cancelled():
            raise InterruptedError("Scan cancelled")
        progress("Fingerprinting",n,input_count,r["path"],cache_hits)
        folder=roots[r["source"]]
        path=fs.safe_path(folder,r["path"])
        old=caches[r["source"]].get(r["path"],{})
        key=[fp.VERSION,r["stamp"],opt["mode"],opt["mirrored"]]
        data={}
        try:
            if valid_cached(old,key,opt["mode"]):
                data={k:v for k,v in old["data"].items() if k in {"sha","pixel","perceptual","mirror","width","height","alpha","format"}}
                if sizes[r["stamp"][0]]>1 and not data.get("sha"):
                    data["sha"]=fp.sha256_file(path,cancelled)
                cache_hits+=1
            else:
                if sizes[r["stamp"][0]]>1:
                    data["sha"]=fp.sha256_file(path,cancelled)
                if opt["mode"]=="visual":
                    try:
                        data.update(fp.visual(path,opt["mirrored"]))
                    except (OSError,ValueError,MemoryError,Image.DecompressionBombWarning,Image.DecompressionBombError) as exc:
                        data["visual_skip"]=str(exc)
            if fs.file_stamp(path)!=r["stamp"]:
                raise ValueError("File changed during scan")
            if data.get("visual_skip"):
                errors.append(dict(path=r["id"],reason=data["visual_skip"]))
            else:
                fingerprints.setdefault(r["source"],{})[r["path"]]=dict(key=key,data=data)
            r.update(data)
        except InterruptedError:
            raise
        except (OSError,ValueError,TypeError) as exc:
            errors.append(dict(path=r["id"],reason=str(exc)))
    if opt["cache"]:
        for ix,folder in enumerate(roots):
            try:
                store(cache_file(folder),fingerprints.get(ix,{}))
            except OSError:
                pass
    progress("Building matches",0,None,"",cache_hits)
    # Exact and pixel equivalence groups can overlap. Merge only these
    # proven equivalence edges, never a chain of perceptual matches.
    parent={rid:rid for rid in rows}
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]
            a=parent[a]
        return a
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:
            parent[b]=a
    for key in ("sha","pixel"):
        buckets=defaultdict(list)
        for r in rows.values():
            if r.get(key):
                buckets[r[key]].append(r["id"])
        for ids in buckets.values():
            for rid in ids[1:]:
                union(ids[0],rid)
    components=defaultdict(list)
    for rid in rows:
        components[find(rid)].append(rid)
    groups=[]
    def add(kind,ids,detail=None):
        if reference and len({rows[i]["source"] for i in ids})<2:
            return
        if reference and kind=="visual" and len(ids)!=2:
            return
        members=[rows[i] for i in ids]
        cap={r["caption_hash"] for r in members if r["caption_hash"]}
        conflict=len(cap)>1 or any(r["caption_state"] in {"ambiguous","unreadable"} for r in members)
        suggested=keeper(members,opt["keeper"])
        conflict=conflict or (rows[suggested]["caption_state"]!="present" and any(r["caption_state"]=="present" for r in members))
        gid=hashlib.sha256(json.dumps([kind,sorted(ids)],ensure_ascii=False).encode()).hexdigest()[:24]
        groups.append(dict(id=gid,kind=kind,members=ids,keeper=suggested,caption_conflict=conflict,detail=detail))
    for ids in components.values():
        if len(ids)>1:
            shas={rows[i].get("sha") for i in ids}
            kind="exact" if len(shas)==1 and None not in shas else "pixel"
            add(kind,ids)
    # Indexed pHash candidates, followed by dHash/color/aspect verification.
    # Each visual result is a direct pair, not a transitive duplicate cluster.
    if opt["mode"]=="visual":
        index=defaultdict(list)
        threshold=fp.LIMITS[opt["sensitivity"]][0]
        comparisons=0
        limited=False
        for n,r in enumerate(rows.values()):
            if cancelled():
                raise InterruptedError("Scan cancelled")
            if n%100==0:
                progress("Comparing fingerprints",n,input_count,r["path"],cache_hits)
            if not r.get("perceptual"):
                continue
            candidates=set()
            for band in fp.bands(r["perceptual"][0],threshold):
                candidates.update(index.get(band,()))
            for other in sorted(candidates):
                if cancelled():
                    raise InterruptedError("Scan cancelled")
                b=rows[other]
                comparisons+=1
                if comparisons>MAX_COMPARISONS or len(groups)>=MAX_EDGES:
                    limited=True
                    break
                if find(r["id"])==find(other) or (reference and b["source"]==r["source"]):
                    continue
                distance=fp.distance(r,b,opt["sensitivity"])
                if distance is not None:
                    add("visual",[other,r["id"]],dict(phash=distance[0],dhash=distance[1],color=distance[2],mirrored=distance[3]))
            if limited:
                break
            for variant in (r["perceptual"],r.get("mirror")):
                if variant:
                    for band in fp.bands(variant[0],threshold):
                        index[band].append(r["id"])
        if limited:
            errors.append(dict(path="Scan",reason="Visual candidate budget reached; use Strict or a smaller scope. Results are partial."))
    for ix,folder in enumerate(roots):
        latest,_=inventory(folder,opt["recursive"])
        if [(r["path"],r["stamp"]) for r in latest]!=input_snapshots[ix]:
            raise ValueError("Dataset changed during scan; inspect again")
    groups.sort(key=lambda g:({"exact":0,"pixel":1,"visual":2}[g["kind"]],g["id"]))
    return dict(records=rows,groups=groups,errors=errors,cache_hits=cache_hits,count=input_count,
                matched=len({i for g in groups for i in g["members"]}),cross=bool(reference))

def review_path(job):
    return cache_file(job["root"],"reviews")

def persist(job):
    result=job["result"]
    saved=dict(reference=str(job["reference"] or ""),settings={k:v for k,v in job["opt"].items() if k not in {"force","cache"}},
               decisions={i:{"stamp":result["records"][i]["stamp"],"caption_hash":result["records"][i]["caption_hash"],"action":action} for i,action in job["decisions"].items()},
               reviewed={gid:[(i,result["records"][i]["stamp"],result["records"][i]["caption_hash"]) for i in next(g["members"] for g in result["groups"] if g["id"]==gid)] for gid in job["reviewed"]})
    try:
        return store(review_path(job),saved)
    except OSError:
        return False

def resume(job):
    saved=load(review_path(job))
    result=job["result"]
    if saved.get("reference")!=str(job["reference"] or "") or saved.get("settings")!={k:v for k,v in job["opt"].items() if k not in {"force","cache"}}:
        return
    eligible={i for g in result["groups"] for i in g["members"]}
    if not isinstance(saved.get("decisions",{}),dict) or not isinstance(saved.get("reviewed",{}),dict):
        return
    for i,d in saved.get("decisions",{}).items():
        if not isinstance(d,dict):
            continue
        r=result["records"].get(i)
        if r and i in eligible and r["stamp"]==d.get("stamp") and r["caption_hash"]==d.get("caption_hash") and d.get("action") in {"keep","quarantine"} and r["writable"]:
            job["decisions"][i]=d["action"]
    for g in result["groups"]:
        if saved.get("reviewed",{}).get(g["id"])==[[i,result["records"][i]["stamp"],result["records"][i]["caption_hash"]] for i in g["members"]]:
            job["reviewed"].add(g["id"])

def start(root,reference,opt):
    global JOB,PLAN,COPY
    root=root_path(root)
    reference=root_path(reference,False) if reference else None
    if reference and (root==reference or root in reference.parents or reference in root.parents):
        raise ValueError("Working and reference folders must not overlap")
    cache_file(root)
    if reference:
        cache_file(reference)
    with LOCK, dataset_health.LOCK:
        if JOB and JOB["state"] in {"running","applying"}:
            raise ValueError("Duplicate Finder is already working")
        if dataset_health.JOB and dataset_health.JOB["state"]=="running":
            raise ValueError("Finish or cancel Dataset Health inspection first")
        PLAN=COPY=None
        job=dict(id=uuid4().hex,root=root,reference=reference,opt=opt,state="running",phase="Discovering files",done=0,total=None,current="",hits=0,
                 result=None,error="",cancel=threading.Event(),decisions={},reviewed=set())
        JOB=job
        def progress(phase,done,total,current,hits):
            with LOCK:
                job.update(phase=phase,done=done,total=total,current=current,hits=hits)
        def worker():
            try:
                result=scan(root,reference,opt,progress,job["cancel"].is_set)
                with LOCK:
                    job["result"]=result
                    resume(job)
                    job["state"]="done" if not job["cancel"].is_set() else "cancelled"
            except InterruptedError:
                with LOCK:
                    job["state"]="cancelled"
            except Exception as exc:
                with LOCK:
                    job.update(state="failed",error=str(exc))
        threading.Thread(target=worker,daemon=True,name="bb-duplicate-scan").start()
        return job["id"]

def get(job_id=None,ready=False):
    if not JOB or (job_id and JOB["id"]!=job_id):
        raise ValueError("Scan expired; scan again")
    if ready and JOB["state"]!="done":
        raise ValueError("Scan must be complete before review")
    return JOB

def status(job_id=None):
    with LOCK:
        if not JOB or job_id and JOB["id"]!=job_id:
            return dict(ok=True,state="idle")
        job=JOB
        result=job["result"]
        out={k:job[k] for k in ("id","state","phase","done","total","current","hits","error")}
        out.update(ok=True,root=str(job["root"]),reference=str(job["reference"] or ""),options=job["opt"])
        if result:
            out.update(count=result["count"],matched=result["matched"],groups=len(result["groups"]),reviewed=len(job["reviewed"]),
                       pending=sum(v=="quarantine" for v in job["decisions"].values()),skipped=len(result["errors"]),limitations=result["errors"][:10])
        return out

def cancel(job_id):
    with LOCK:
        get(job_id)["cancel"].set()
        return dict(ok=True)

def list_groups(job_id,kind="",page=1,review=""):
    with LOCK:
        job=get(job_id,True)
        groups=[g for g in job["result"]["groups"] if (not kind or g["kind"]==kind) and
                (not review or (g["id"] in job["reviewed"])==(review=="reviewed"))]
        offset=max(0,page-1)*40
        return dict(ok=True,total=len(groups),groups=[{**g,"reviewed":g["id"] in job["reviewed"]} for g in groups[offset:offset+40]])

def group(job_id,gid):
    with LOCK:
        job=get(job_id,True)
        g=next((g for g in job["result"]["groups"] if g["id"]==gid),None)
        if not g:
            raise ValueError("Unknown group")
        records=[]
        for i in g["members"]:
            r=job["result"]["records"][i]
            records.append({k:v for k,v in r.items() if k not in {"perceptual","mirror","pixel","sha","caption_hash"}} | {"decision":job["decisions"].get(i,"keep" if not r["writable"] else "")})
        return dict(ok=True,group=g,records=records,reviewed=gid in job["reviewed"])

def record(job,rid):
    r=job["result"]["records"].get(rid)
    if not r:
        raise ValueError("Unknown image")
    root=job["root"] if r["source"]==0 else job["reference"]
    path=fs.safe_path(root,r["path"])
    if fs.file_stamp(path)!=r["stamp"]:
        raise ValueError("Image changed; scan again")
    return r,root,path

def caption(job_id,rid):
    with LOCK:
        job=get(job_id,True)
        r,root,_=record(job,rid)
        if not r["caption"] or r["caption_state"] in {"ambiguous","unreadable"}:
            return dict(ok=True,content="",state=r["caption_state"])
        p=fs.safe_path(root,r["caption"])
        if p.stat().st_size>fs.MAX_CAPTION:
            raise ValueError("Caption too large")
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r["caption_hash"]:
            raise ValueError("Caption changed; scan again")
        return dict(ok=True,content=raw.decode("utf-8-sig"),state=r["caption_state"])

def preview_image(job_id,rid,size):
    with LOCK:
        job=get(job_id,True)
        _,_,path=record(job,rid)
    if size not in {"original","thumb","compare"}:
        raise ValueError("Invalid preview size")
    if size=="original":
        # Restrict original delivery to known image formats.
        with fs.DECODE_LOCK, Image.open(path) as im:
            if im.width*im.height>fs.MAX_PIXELS:
                raise ValueError("Original exceeds browser preview safety limit; open from disk")
        return path,None
    limit=384 if size=="thumb" else 768
    key=(str(path),tuple(fs.file_stamp(path)),limit)
    with PREVIEW_LOCK, fs.DECODE_LOCK, warnings.catch_warnings():
        if key in PREVIEWS:
            PREVIEWS.move_to_end(key)
            return BytesIO(PREVIEWS[key]),"image/png"
        warnings.simplefilter("error",Image.DecompressionBombWarning)
        with Image.open(path) as im:
            if im.width*im.height>fs.MAX_PIXELS:
                raise ValueError("Preview exceeds safe pixel limit")
            im.thumbnail((limit,limit),Image.Resampling.LANCZOS)
            with ImageOps.exif_transpose(im) as oriented, oriented.convert("RGBA") as rgba:
                buf=BytesIO()
                rgba.save(buf,"PNG")
                raw=buf.getvalue()
        PREVIEWS[key]=raw
        while len(PREVIEWS)>32 or sum(map(len,PREVIEWS.values()))>PREVIEW_BYTES:
            PREVIEWS.popitem(last=False)
        return BytesIO(raw),"image/png"


def decide(job_id,gid,changes,reviewed=False):
    global PLAN,COPY
    with LOCK:
        job=get(job_id,True)
        g=next((g for g in job["result"]["groups"] if g["id"]==gid),None)
        if not g or not isinstance(changes,dict):
            raise ValueError("Invalid group or decisions")
        for i,action in changes.items():
            if i not in g["members"] or action not in {"keep","quarantine",""} or not job["result"]["records"][i]["writable"]:
                raise ValueError("Invalid or protected image decision")
        for i,action in changes.items():
            if action:
                job["decisions"][i]=action
            else:
                job["decisions"].pop(i,None)
        if reviewed:
            job["reviewed"].add(gid)
        else:
            job["reviewed"].discard(gid)
        PLAN=COPY=None
        return dict(ok=True,persisted=persist(job),**{k:v for k,v in status(job_id).items() if k!="ok"})

def batch_mark(job_id):
    global PLAN,COPY
    with LOCK:
        job=get(job_id,True)
        for g in job["result"]["groups"]:
            if g["kind"]=="visual" or g["caption_conflict"] or g["id"] in job["reviewed"]:
                continue
            if any(i in job["decisions"] for i in g["members"]):
                continue
            for i in g["members"]:
                if job["result"]["records"][i]["writable"]:
                    job["decisions"][i]="keep" if i==g["keeper"] else "quarantine"
            job["reviewed"].add(g["id"])
        PLAN=COPY=None
        return dict(ok=True,persisted=persist(job),**{k:v for k,v in status(job_id).items() if k!="ok"})

def validate_caption_state(job,r,root):
    members=q.pair_members(root,r["path"])
    captions=[p for p in members if p.suffix.lower()==".txt"]
    current=sha_caption(captions[0]) if captions else None
    if r["caption_state"] in {"ambiguous","unreadable"} or current!=r["caption_hash"]:
        raise ValueError("Caption changed or ambiguous: "+r["path"])
    return members

def sha_caption(path):
    if path.stat().st_size>fs.MAX_CAPTION:
        raise ValueError("Caption exceeds safe size")
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build_plan(job):
    result=job["result"]
    removed={i for i,a in job["decisions"].items() if a=="quarantine"}
    if not removed:
        raise ValueError("No images marked for quarantine")
    matches=defaultdict(list)
    for g in result["groups"]:
        if g["caption_conflict"] and g["id"] not in job["reviewed"]:
            continue
        for rid in g["members"]:
            if rid in removed:
                matches[rid].append(g)
    hashes={}
    pixels={}
    def digest(rid,path):
        if rid not in hashes:
            hashes[rid]=fp.sha256_file(path)
        return hashes[rid]
    def pixel(rid,path):
        if rid not in pixels:
            pixels[rid]=fp.visual(path)["pixel"]
        return pixels[rid]
    plan=[]
    for rid in sorted(removed):
        r,root,path=record(job,rid)
        if not r["writable"]:
            raise ValueError("Reference images cannot be moved")
        retained=None
        for g in matches[rid]:
            possible=[i for i in g["members"] if i!=rid and i not in removed and (not result["records"][i]["writable"] or job["decisions"].get(i)=="keep")]
            if g["kind"]=="visual" and g["id"] not in job["reviewed"]:
                continue
            for other in sorted(possible,key=lambda i:(i!=g["keeper"],i)):
                rr,rr_root,rr_path=record(job,other)
                if rr["caption"]:
                    caption(job["id"],other)
                elif any(p.suffix.lower()==".txt" and p.stem.casefold()==rr_path.stem.casefold() for p in rr_path.parent.iterdir()):
                    raise ValueError("Keeper caption changed; scan again")
                a,b=digest(rid,path),digest(other,rr_path)
                if g["kind"]=="exact" and a!=b:
                    raise ValueError("Exact duplicate no longer matches; force a full scan")
                if g["kind"]=="pixel" and a!=b and pixel(rid,path)!=pixel(other,rr_path):
                    raise ValueError("Pixel duplicate no longer matches; force a full scan")
                retained=dict(id=other,stamp=rr["stamp"],sha=b)
                break
            if retained:
                break
        if not retained:
            raise ValueError("Keep a directly matching image and finish reviewing its group before removing "+r["path"])
        members=validate_caption_state(job,r,root)
        plan.append(dict(image=r["path"],state="pending",retained=[retained],files=[dict(path=p.relative_to(root).as_posix(),sha=digest(rid,p) if p==path else fp.sha256_file(p),size=p.stat().st_size,state="pending") for p in members]))
    return plan


def plan(job_id):
    global PLAN
    with LOCK:
        job=get(job_id,True)
        changes=build_plan(job)
        dest=q.quarantine_base(job["root"])
        # Reference must not contain the quarantine destination.
        if job["reference"] and (dest==job["reference"] or job["reference"] in dest.parents):
            raise ValueError("Quarantine would enter the reference folder")
        op=uuid4().hex
        dest=q._operation_root(job["root"],op)
        PLAN=dict(id=uuid4().hex,job=job_id,changes=changes,operation=op)
        return dict(ok=True,plan_id=PLAN["id"],destination=str(dest),images=len(changes),captions=sum(p["path"].lower().endswith(".txt") for c in changes for p in c["files"]),bytes=sum(p["size"] for c in changes for p in c["files"]),paths=[c["image"] for c in changes])

def apply(job_id,token):
    global PLAN
    with LOCK, dataset_health.LOCK:
        job=get(job_id,True)
        if not PLAN or PLAN["job"]!=job_id or PLAN["id"]!=token:
            raise ValueError("Preview expired")
        expected=PLAN["changes"]
        operation=PLAN["operation"]
        PLAN=None
        if build_plan(job)!=expected:
            raise ValueError("Files or decisions changed; preview again")
        if dataset_health.JOB and dataset_health.JOB["state"]=="running":
            raise ValueError("Finish Dataset Health inspection first")
        job["state"]="applying"
        try:
            def guard(pair):
                for keeper in pair["retained"]:
                    _,_,path=record(job,keeper["id"])
                    if fp.sha256_file(path)!=keeper["sha"]:
                        raise ValueError("Retained image changed after preview")
            result=q.execute(job["root"],expected,operation,guard)
            invalidate_health(job["root"])
            job["state"]="stale"
            result.update(revalidate(job))
            return dict(ok=True,**result)
        finally:
            if job["state"]=="applying":
                job["state"]="stale"

def copy_preview(job_id,source,target):
    global COPY
    with LOCK:
        job=get(job_id,True)
        if source==target or not any(source in g["members"] and target in g["members"] for g in job["result"]["groups"]):
            raise ValueError("Choose matching images")
        s,sroot,_=record(job,source)
        t,troot,_=record(job,target)
        if not t["writable"] or s["caption_state"]!="present":
            raise ValueError("Select a readable source and a writable target")
        members=validate_caption_state(job,t,troot)
        caption(job_id,source)
        raw=fs.safe_path(sroot,s["caption"]).read_bytes()
        existing=next((p for p in members if p.suffix.lower()==".txt"),None)
        path=existing or fs.safe_path(troot,t["path"]).with_suffix(".txt")
        before=existing.read_bytes() if existing else None
        COPY=dict(id=uuid4().hex,job=job_id,source=source,target=target,path=path,before=before,after=raw)
        return dict(ok=True,token=COPY["id"],path=str(path),before=before.decode("utf-8-sig") if before is not None else "",after=raw.decode("utf-8-sig"))

def revalidate(job):
    try:
        return {"job_id":start(job["root"],job["reference"],{**job["opt"],"force":False})}
    except (ValueError,OSError) as exc:
        return {"revalidation_error":str(exc)}


def invalidate_health(root):
    with dataset_health.LOCK:
        active=dataset_health.JOB
        if active and active["root"]==root and active.get("report"):
            active["report"].update(stale=True,complete=False,ok=False)


def copy_apply(job_id,token):
    global COPY
    with LOCK, dataset_health.LOCK:
        job=get(job_id,True)
        if not COPY or COPY["job"]!=job_id or COPY["id"]!=token:
            raise ValueError("Caption preview expired")
        if dataset_health.JOB and dataset_health.JOB["state"]=="running":
            raise ValueError("Finish Dataset Health inspection first")
        p=COPY
        COPY=None
        s,sroot,_=record(job,p["source"])
        t,troot,_=record(job,p["target"])
        validate_caption_state(job,t,troot)
        caption(job_id,p["source"])
        if fs.safe_path(sroot,s["caption"]).read_bytes()!=p["after"]:
            raise ValueError("Source caption changed")
        dest=p["path"]
        def guard():
            validate_caption_state(job,t,troot)
            if (dest.read_bytes() if dest.exists() else None)!=p["before"]:
                raise ValueError("Target caption changed")
        guard()
        # Keep original bytes outside dataset; restore is guarded by post-copy hash.
        location=q.quarantine_base(troot)
        op=uuid4().hex
        folder=fs.safe_path(troot.parent,location.relative_to(troot.parent).as_posix()+"/"+op)
        if job["reference"] and (folder==job["reference"] or job["reference"] in folder.parents):
            raise ValueError("Recovery destination overlaps protected reference")
        folder.mkdir(parents=True,exist_ok=False)
        if p["before"] is not None:
            fs.atomic_bytes(folder/"original.txt",p["before"])
        manifest=dict(id=op,version=1,root=str(troot),state="caption_copy",created_at=datetime.now(timezone.utc).isoformat(),pairs=[],caption=dict(path=dest.relative_to(troot).as_posix(),had_original=p["before"] is not None,before_hash=hashlib.sha256(p["before"]).hexdigest() if p["before"] is not None else None,after_hash=hashlib.sha256(p["after"]).hexdigest()))
        q.write_json(folder/"manifest.json",manifest)
        fs.atomic_bytes(dest,p["after"],create_parent=False,guard=guard)
        job["state"]="stale"
        invalidate_health(troot)
        return dict(ok=True,operation=op,**revalidate(job))

def history(root):
    with LOCK:
        return dict(ok=True,operations=q.operations(root_path(root)))

def restore(root,op,images=None):
    root=root_path(root)
    with LOCK, dataset_health.LOCK:
        if JOB and JOB["state"] in {"running","applying"}:
            raise ValueError("Finish scan before restoring")
        if dataset_health.JOB and dataset_health.JOB["state"]=="running":
            raise ValueError("Finish Dataset Health inspection first")
        result=q.restore(root,op,images)
        invalidate_health(root)
        if JOB and JOB["root"]==root:
            JOB["state"]="stale"
            return dict(ok=True,results=result,**revalidate(JOB))
        return dict(ok=True,results=result)

def report(job_id,fmt):
    with LOCK:
        job=get(job_id)
        if not job["result"]:
            raise ValueError("No scan report")
        data=dict(root=str(job["root"]),reference=str(job["reference"] or ""),options=job["opt"],state=job["state"],groups=job["result"]["groups"],errors=job["result"]["errors"],decisions=job["decisions"],reviewed=sorted(job["reviewed"]),count=job["result"]["count"])
        if fmt=="json":
            return json.dumps(data,ensure_ascii=False,indent=2)
        lines=["BATCHBENCH DUPLICATE FINDER",f"Working folder: {data['root']}",f"Reference: {data['reference']}",f"State: {data['state']}",f"Images scanned: {data['count']}",""]
        for g in data["groups"]:
            lines.extend([g["kind"].upper()+(" — caption conflict" if g["caption_conflict"] else ""),*[f"  {i} [{data['decisions'].get(i,'unreviewed')}]" for i in g["members"]]])
        lines.extend(["","Skipped / limitations",*[f"{e['path']}: {e['reason']}" for e in data["errors"]]])
        return "\n".join(lines)+"\n"
