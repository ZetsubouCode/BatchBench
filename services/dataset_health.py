"""Dataset Health review jobs, guarded caption changes and recovery."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image
from services import dataset_inspection as engine
from services.paths import user_path
from utils.tags import tag_compare_key, to_caption_tag

LOCK = threading.RLock()
JOB = None
PLAN = None
MAX_RECOVERY = 32 * 1024 * 1024
THUMB_LOCK = threading.Lock()
THUMBS = OrderedDict()
THUMB_LIMIT = 16 * 1024 * 1024
THUMB_BYTES = 0


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(path):
    if path.stat().st_size > engine.MAX_CAPTION:
        raise ValueError("Caption exceeds safe read limit.")
    return path.read_bytes()


def _caption_path(root, relative):
    path = engine.safe_path(root, relative)
    if path.suffix.lower() not in engine.IMAGE_EXTS | {".txt"}:
        raise ValueError("Choose an image or TXT caption.")
    candidates = [p for p in path.parent.iterdir() if p.is_file() and p.stem.casefold() == path.stem.casefold() and p.suffix.lower() == ".txt"]
    if len(candidates) > 1:
        raise ValueError("Ambiguous caption path.")
    return engine.safe_path(root, candidates[0].relative_to(root).as_posix()) if candidates else path.with_suffix(".txt")


def inspect_pair_image(root, relative):
    root = Path(root).resolve()
    path = engine.safe_path(root, relative)
    if path.suffix.lower() in engine.IMAGE_EXTS and path.is_file():
        return path
    matches = [p for p in path.parent.iterdir() if p.is_file() and p.stem.casefold() == path.stem.casefold() and p.suffix.lower() in engine.IMAGE_EXTS]
    if len(matches) > 1:
        raise ValueError("Ambiguous image pair.")
    return engine.safe_path(root, matches[0].relative_to(root).as_posix()) if matches else None


def _writable(root, target):
    rel = target.relative_to(root)
    if any(p.lower() in {"_temp", "database"} for p in rel.parts) or any(p.lower() == "database" for p in root.parts):
        raise ValueError("Source/reference and staging files are read-only here.")
    if target.name.lower() == "prompt.txt" and (root / "dataset").is_dir() and (root / "database").is_dir():
        raise ValueError("Project prompt is not a caption.")
    if not target.parent.is_dir():
        raise ValueError("Caption parent folder is missing.")
    matches = [p for p in target.parent.iterdir() if p.is_file() and p.stem.casefold() == target.stem.casefold() and p.suffix.lower() in engine.IMAGE_EXTS]
    if len(matches) > 1:
        raise ValueError("Resolve ambiguous image pairing first.")
    if not target.exists() and len(matches) != 1:
        raise ValueError("A missing caption requires an unambiguous image.")
    engine.safe_path(root, target.relative_to(root).as_posix())


def _guarded_write(root, target, original, new):
    def guard():
        _writable(root,target)
        current = _read(target) if target.exists() else None
        if current != original:
            raise ValueError("Caption changed before atomic replacement.")
    guard()
    engine.atomic_bytes(target, new, create_parent=False, guard=guard)


def inspect_caption(root, relative):
    root = Path(root).resolve()
    target = _caption_path(root, relative)
    raw = _read(target) if target.exists() else None
    writable = True
    try:
        _writable(root, target)
    except (OSError, ValueError):
        writable = False
    return dict(ok=True, relative_path=target.relative_to(root).as_posix(), exists=raw is not None,
                content=raw.decode("utf-8-sig") if raw is not None else "", fingerprint=_hash(raw) if raw is not None else None,
                writable=writable)


def save_caption(root, relative, content, expected_hash):
    root = Path(root).resolve()
    with LOCK:
        if JOB and JOB["state"] == "running":
            raise ValueError("Wait for inspection to finish.")
        target = _caption_path(root, relative)
        _writable(root, target)
        raw = _read(target) if target.exists() else None
        if (_hash(raw) if raw is not None else None) != expected_hash:
            raise ValueError("Caption changed since opening. Inspect again before saving.")
        new = str(content).replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
        if len(new) > engine.MAX_CAPTION:
            raise ValueError("Caption exceeds safe write limit.")
        _guarded_write(root, target, raw, new)
        return inspect_caption(root, relative)


def save_and_revalidate(root, relative, content, expected_hash, job_id):
    with LOCK:
        job = _ready_job(job_id)
        if job["root"] != Path(root).resolve() or fresh(job_id)["stale"]:
            raise ValueError("Dataset changed; inspect again before saving.")
        if not any(r["path"] == relative and r["kind"] in {"image","caption"} for r in job["report"]["records"]):
            raise ValueError("Caption is outside the inspected file scope.")
        result = save_caption(job["root"], relative, content, expected_hash)
        result["job_id"] = start(job["root"], {**job["options"], "force":False}, job["report"]["_cache_entries"])
        return result


def thumbnail(root, relative):
    global THUMB_BYTES
    image = inspect_pair_image(root, relative)
    if image is None:
        raise ValueError("Paired image not found.")
    key = (str(image), tuple(engine.file_stamp(image)))
    with THUMB_LOCK, engine.DECODE_LOCK:
        if key in THUMBS:
            THUMBS.move_to_end(key)
            return BytesIO(THUMBS[key])
        with Image.open(image) as im:
            if im.width * im.height > engine.MAX_PIXELS:
                raise ValueError("Preview skipped due to pixel safety limit.")
            im.thumbnail((384, 384))
            converted = im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB")
            out = BytesIO()
            converted.save(out, "PNG")
            converted.close()
            raw = out.getvalue()
        THUMBS[key] = raw
        THUMB_BYTES += len(raw)
        while THUMB_BYTES > THUMB_LIMIT or len(THUMBS) > 128:
            _, evicted = THUMBS.popitem(last=False)
            THUMB_BYTES -= len(evicted)
        return BytesIO(raw)


def target_info(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("Dataset folder not found.")
    if (root / "dataset").is_dir() and (root / "database").is_dir() and not engine.is_link(root / "dataset"):
        return {"ok": True, "suggested_dataset": str(root / "dataset"), "project_root": str(root)}
    parent = root.parent
    project = str(parent) if root.name.lower() == "dataset" and (parent / "database").is_dir() else None
    return {"ok": True, "suggested_dataset": None, "project_root": project}


def _ready_job(job_id):
    if not JOB or JOB["id"] != job_id or JOB["state"] != "done":
        raise ValueError("Inspection is unavailable or has changed. Inspect again.")
    return JOB


def start(root, opt, prior_cache=None):
    global JOB, PLAN
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("Dataset folder not found.")
    if opt["profile"] != "raw" and opt["trigger_mode"] == "manual" and not opt["trigger"]:
        raise ValueError("Enter a manual trigger or disable trigger validation.")
    with LOCK:
        from services import duplicate_finder
        if duplicate_finder.JOB and duplicate_finder.JOB["state"] in {"running","applying"}:
            raise ValueError("Finish or cancel Duplicate Finder first.")
        if JOB and JOB["state"] == "running":
            raise ValueError("An inspection is already running.")
        PLAN = None
        job = dict(id=uuid4().hex, root=root, options=opt, state="running", done=0, total=None, current="", cache_hits=0,
                   cancel=threading.Event(), report=None, error=None)
        JOB = job
        def progress(done, total, current, hits):
            with LOCK:
                job.update(done=done, total=total, current=current, cache_hits=hits)
        def run():
            try:
                report = engine.scan(root, opt, progress=progress, cancelled=job["cancel"].is_set, prior_cache=prior_cache)
                report["project_root"] = target_info(root)["project_root"] if root.name.lower() == "dataset" else None
                report["inspected_at"] = datetime.now(timezone.utc).isoformat()
                with LOCK:
                    job.update(report=report, state="cancelled" if job["cancel"].is_set() else "done")
            except Exception as exc:
                with LOCK:
                    job.update(state="failed", error=str(exc))
        threading.Thread(target=run, name="bb-health-inspection", daemon=True).start()
        return job["id"]


def status(job_id=None):
    with LOCK:
        if not JOB or job_id and JOB["id"] != job_id:
            return {"ok": True, "state": "idle"}
        job = JOB
        result = {k: job[k] for k in ("id", "state", "done", "total", "current", "cache_hits", "error", "options")}
        result.update(ok=True, dataset_path=str(job["root"]))
        if job["report"]:
            report = job["report"]
            result["report"] = {k: v for k, v in report.items() if k not in {"records", "snapshot", "extra_snapshot", "problem_snapshot", "_cache_entries", "errors", "warnings", "info"}}
            result["report"]["recovery_available"] = recovery_available(job["root"])
            for group in ("errors", "warnings", "info"):
                result["report"][group] = [{k: v for k, v in g.items() if k != "items"} for g in report[group]]
        return result


def cancel(job_id):
    with LOCK:
        if JOB and JOB["id"] == job_id and JOB["state"] == "running":
            JOB["cancel"].set()
        return {"ok": True}


def page(job_id, code="", query="", severity="", page_number=1, issues_only=False, sort="path"):
    with LOCK:
        if not JOB or JOB["id"] != job_id or not JOB.get("report"):
            raise ValueError("Inspection unavailable.")
        rows = JOB["report"]["records"]
        matches = [r for r in rows if (not issues_only or r["issues"]) and (not code or any(i["code"] == code for i in r["issues"])) and
                   (not severity or any(i["severity"] == severity for i in r["issues"])) and
                   query.casefold() in r["path"].casefold()]
        if sort == "size":
            matches.sort(key=lambda r: (-r.get("stamp",[0])[0], r["path"].casefold()))
        elif sort == "severity":
            matches.sort(key=lambda r: (min(({"error":0,"warning":1,"info":2}.get(i["severity"],3) for i in r["issues"]),default=3),r["path"].casefold()))
        else:
            matches.sort(key=lambda r: r["path"].casefold())
        offset = max(0, page_number-1)*50
        row_index = {r["path"]:r for r in rows}
        def compact(r):
            result = {k: v for k,v in r.items() if k not in {"tags","stamp","fingerprint"}}
            image = row_index.get(r.get("pair")) if r["kind"] == "caption" else r
            if image:
                for k in ("width","height","format","frames","alpha"):
                    if k in image:
                        result[k] = image[k]
                result["preview_version"] = "-".join(str(x) for x in image.get("stamp",[]))
            result["bytes"] = r.get("stamp",[0])[0]
            return result
        return dict(ok=True, total=len(matches), rows=[compact(r) for r in matches[offset:offset+50]])


def fresh(job_id):
    with LOCK:
        job = _ready_job(job_id)
        report = job["report"]
        rows, extras, problems = engine.inventory(job["root"], job["options"]["recursive"])
        changed = ([(r["path"], r["stamp"]) for r in rows] != report["snapshot"] or
                   extras != report["extra_snapshot"] or problems != report["problem_snapshot"] or
                   engine.resolve_trigger(job["root"], job["options"]) != report["trigger"])
        if changed:
            report["stale"] = True
            report["complete"] = False
        return dict(ok=True, stale=report["stale"])


def _fix(raw, code, trigger):
    text = raw.decode("utf-8-sig")
    lines, main = engine.caption_parts(text)
    if len(main) != 1:
        return raw
    i = main[0]
    line = lines[i]
    body = line.rstrip("\r\n")
    end = line[len(body):]
    parts = body.split(",")
    tags = [p.strip() for p in parts]
    def key(t):
        return ("literal:" + t) if t == trigger else tag_compare_key(t)
    if code == "duplicate_tags":
        seen = set()
        keep = []
        for p,t in zip(parts,tags):
            k = key(t)
            if t and k in seen:
                continue
            keep.append(p)
            if t:
                seen.add(k)
        parts = keep
    elif code == "noncanonical_tags":
        parts = [p if t == trigger or "_" not in t else p[:len(p)-len(p.lstrip())]+to_caption_tag(t)+p[len(p.rstrip()):] for p,t in zip(parts,tags)]
    elif code == "empty_entries":
        parts = [p for p,t in zip(parts,tags) if t]
    elif code == "malformed_tags":
        parts = [(("" if n == 0 else " ") + (t if t == trigger else " ".join(t.split()))) if t else p for n,(p,t) in enumerate(zip(parts,tags))]
    elif code == "trigger_position" and trigger in tags:
        n = tags.index(trigger)
        if n:
            parts.pop(n)
            parts = [trigger, " " + parts[0].lstrip()] + parts[1:]
    lines[i] = ",".join(parts) + end
    new = "".join(lines).encode("utf-8")
    return (b"\xef\xbb\xbf" + new) if raw.startswith(b"\xef\xbb\xbf") else new


def _recovery_path():
    return user_path("data", "recovery", "dataset-health-last.json")


def recovery_available(root):
    try:
        p = _recovery_path()
        if not p.is_file() or p.stat().st_size > MAX_RECOVERY*2:
            return False
        return json.loads(p.read_text(encoding="utf-8")).get("root") == str(root)
    except (OSError, ValueError, TypeError):
        return False


def preview(job_id, code, paths, all_affected=False):
    global PLAN
    if code not in engine.FIXES:
        raise ValueError("Unsupported Quick Fix.")
    with LOCK:
        job = _ready_job(job_id)
        if fresh(job_id)["stale"]:
            raise ValueError("Dataset changed; inspect again.")
        report = job["report"]
        eligible = {r["path"]: r for r in report["records"] if r["kind"] == "caption" and r.get("editable") and any(i["code"] == code for i in r["issues"])}
        wanted = set(eligible) if all_affected else set(paths)
        if not wanted or not wanted <= set(eligible):
            raise ValueError("Choose eligible caption files.")
        changes = []
        budget = 0
        for rel in sorted(wanted):
            target = engine.safe_path(job["root"], rel)
            _writable(job["root"], target)
            raw = _read(target)
            if _hash(raw) != eligible[rel].get("fingerprint"):
                raise ValueError("Caption changed; inspect again.")
            new = _fix(raw, code, report["trigger"])
            if new != raw:
                budget += len(raw) + len(new)
                if budget > MAX_RECOVERY:
                    raise ValueError("Selection too large for safe recovery. Select fewer captions.")
                changes.append(dict(path=rel, before=raw, after=new))
        if not changes:
            raise ValueError("No deterministic changes available.")
        PLAN = dict(id=uuid4().hex, job_id=job_id, code=code, changes=changes)
        return dict(ok=True, plan_id=PLAN["id"], count=len(changes), paths=[c["path"] for c in changes])


def preview_item(plan_id, index):
    with LOCK:
        if not PLAN or PLAN["id"] != plan_id or not 0 <= index < len(PLAN["changes"]):
            raise ValueError("Preview expired.")
        c = PLAN["changes"][index]
        return dict(ok=True, path=c["path"], before=c["before"].decode("utf-8-sig"), after=c["after"].decode("utf-8-sig"))


def apply(plan_id):
    global PLAN
    with LOCK:
        if not PLAN or PLAN["id"] != plan_id:
            raise ValueError("Preview expired.")
        plan, PLAN = PLAN, None
        job = _ready_job(plan["job_id"])
        if fresh(job["id"])["stale"]:
            raise ValueError("Dataset changed; inspect again.")
        root = job["root"]
        for c in plan["changes"]:
            target = engine.safe_path(root,c["path"])
            _writable(root,target)
            if _read(target) != c["before"]:
                raise ValueError("Caption changed; preview again.")
        # Persist all recovery data before touching any caption. Recovery verifies
        # the intended post-write digest, so failed/untouched entries are skipped.
        recovery = {"root": str(root), "entries": [{"path": c["path"], "before": base64.b64encode(c["before"]).decode("ascii"),
                                                     "after_hash": _hash(c["after"])} for c in plan["changes"]]}
        if root in _recovery_path().resolve().parents:
            raise ValueError("Recovery storage is inside the selected dataset. Choose the actual dataset folder.")
        engine.atomic_bytes(_recovery_path(), json.dumps(recovery).encode("utf-8"))
        results = []
        for c in plan["changes"]:
            try:
                target = engine.safe_path(root,c["path"])
                _writable(root,target)
                if _read(target) != c["before"]:
                    raise ValueError("Caption changed after confirmation.")
                _guarded_write(root,target,c["before"],c["after"])
                results.append(dict(path=c["path"], status="changed"))
            except (OSError, ValueError) as exc:
                results.append(dict(path=c["path"], status="failed", error=str(exc)))
        next_id = start(root, {**job["options"], "force": False}, job["report"]["_cache_entries"])
        return dict(ok=True, results=results, job_id=next_id)


def recover(job_id):
    with LOCK:
        job = _ready_job(job_id)
        path = _recovery_path()
        if not path.is_file() or path.stat().st_size > MAX_RECOVERY * 2:
            raise ValueError("No recovery data available.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["root"] != str(job["root"]):
            raise ValueError("Last Quick Fix belongs to another dataset.")
        results = []
        for c in data["entries"]:
            try:
                target = engine.safe_path(job["root"],c["path"])
                _writable(job["root"],target)
                current = _read(target)
                if _hash(current) != c["after_hash"]:
                    results.append(dict(path=c["path"], status="skipped", error="Caption no longer matches Quick Fix output"))
                    continue
                _guarded_write(job["root"],target,current,base64.b64decode(c["before"], validate=True))
                results.append(dict(path=c["path"], status="restored"))
            except (OSError, ValueError) as exc:
                results.append(dict(path=c["path"], status="failed", error=str(exc)))
        return dict(ok=True, results=results, job_id=start(job["root"], {**job["options"], "force": False}, job["report"]["_cache_entries"]))


def export_report(job_id, fmt, client_stale=False):
    with LOCK:
        if not JOB or JOB["id"] != job_id or not JOB.get("report"):
            raise ValueError("No inspection report.")
        if JOB["state"] == "done":
            fresh(job_id)
        report = {k:v for k,v in JOB["report"].items() if k not in {"snapshot","extra_snapshot","problem_snapshot","records","_cache_entries"}}
        report["dataset_root"] = str(JOB["root"])
        report["job_state"] = JOB["state"]
        if client_stale:
            report["stale"] = True
            report["complete"] = False
        report["status"] = "Inspection incomplete" if not report["complete"] or report["stale"] else "Needs attention" if report["errors"] else "Review recommended" if report["warnings"] else "Checks passed"
        if fmt == "json":
            return json.dumps(report, indent=2, ensure_ascii=False)
        lines = ["BATCHBENCH DATASET HEALTH REPORT", f"Dataset: {report['dataset_root']}", f"Profile: {report['profile']}",
                 f"Scan: {report['depth']}", f"Inspected: {report['inspected_at']}", f"Status: {report['status']}", f"Complete: {report['complete']}", f"Stale: {report['stale']}",
                 f"Exact token counts: {report['exact_count']}; estimated: {report['estimated_count']}", "", "SUMMARY"]
        lines += [f"{k}: {v}" for k,v in report["summary"].items()]
        for severity in ("errors","warnings","info"):
            lines += ["",severity.upper()]
            for group in report[severity]:
                lines.append(group["message"])
                lines.extend(f"  {i['path']}: {i['detail']}" for i in group["items"])
        lines += ["", "LIMITATIONS", *report["skipped"], "", "RULES", json.dumps(report["options"], ensure_ascii=False)]
        return "\n".join(lines)+"\n"


def clear_cache(root):
    with LOCK:
        if JOB and JOB["state"] == "running":
            raise ValueError("Cancel or finish inspection first.")
        engine.cache_path(root.resolve()).unlink(missing_ok=True)
    global THUMB_BYTES
    with THUMB_LOCK:
        THUMBS.clear()
        THUMB_BYTES = 0
