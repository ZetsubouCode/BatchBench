"""Journaled, no-overwrite quarantine for image pairs; no permanent deletion."""
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from services import dataset_inspection as fs
from services.image_fingerprints import sha256_file

def write_json(path, obj):
    fs.atomic_bytes(path, json.dumps(obj, ensure_ascii=False, separators=(",",":")).encode("utf-8"))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def pair_members(root, relative):
    image = fs.safe_path(root, relative)
    if not image.is_file() or image.suffix.lower() not in fs.IMAGE_EXTS:
        raise ValueError("Image is unavailable")
    if any(p.lower() in {"database","_temp","_quarantine"} for p in (*root.parts,*Path(relative).parts)):
        raise ValueError("Reference, staging and quarantine files cannot be moved")
    stem = image.stem.casefold()
    same = [p for p in image.parent.iterdir() if p.stem.casefold()==stem and p.suffix.lower() in fs.IMAGE_EXTS]
    if len(same)!=1:
        raise ValueError("Ambiguous image stem; resolve in Dataset Health")
    names = {image.name.casefold(), stem+".txt", stem+".txt.bak", stem+".bak", image.name.casefold()+".bak"}
    result = [p for p in image.parent.iterdir() if p.name.casefold() in names]
    if len({p.name.casefold() for p in result}) != len(result):
        raise ValueError("Ambiguous sidecar names")
    for p in result:
        fs.safe_path(root,p.relative_to(root).as_posix())
        if not p.is_file():
            raise ValueError("Sidecar is not a regular file")
    return sorted(result,key=lambda p:(p!=image,p.name.casefold()))

def quarantine_base(root, category="duplicates"):
    if category not in {"duplicates","culling"}:
        raise ValueError("Invalid quarantine category")
    root = root.resolve()
    if root.parent==root:
        raise ValueError("Choose a dataset folder, not a drive root")
    if root.name.casefold()=="dataset" and (root.parent/"database").is_dir():
        return root.parent/"_quarantine"/category
    return root.parent/(root.name+"_quarantine")/category

def checked_child(root, relative):
    # The trusted anchor exists; check every existing component before creating dirs.
    return fs.safe_path(root, relative)

def _operation_root(root, op, category="duplicates"):
    base=quarantine_base(root,category)
    return checked_child(root.parent,base.relative_to(root.parent).as_posix()+"/"+op)

def _move_no_replace(src,dst,digest):
    if fs.is_link(src) or not src.is_file():
        raise ValueError("Source is not a regular file")
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(str(dst))
    if sha256_file(src)!=digest:
        raise ValueError("Source changed")
    dst.parent.mkdir(parents=True,exist_ok=True)
    # A hard link is an exclusive same-volume destination. Fall back to an
    # exclusive, verified copy on filesystems without hard-link support.
    try:
        os.link(src,dst)
    except FileExistsError:
        raise
    except OSError:
        created=False
        try:
            with dst.open("xb") as out:
                created=True
                with src.open("rb") as inp:
                    shutil.copyfileobj(inp,out,1024*1024)
                out.flush()
                os.fsync(out.fileno())
            shutil.copystat(src,dst)
            if sha256_file(dst)!=digest:
                raise ValueError("Destination verification failed")
        except Exception:
            # Never remove an unrelated destination.
            if created:
                dst.unlink(missing_ok=True)
            raise
    if sha256_file(src)!=digest or sha256_file(dst)!=digest:
        raise ValueError("File changed during move; both paths retained")
    src.unlink()

def execute(root, plan, operation=None, guard=None, category="duplicates"):
    op=operation or uuid4().hex
    folder=_operation_root(root,op,category)
    folder.mkdir(parents=True,exist_ok=False)
    manifest=folder/"manifest.json"
    data=dict(version=1,id=op,root=str(root),state="running",category=category,created_at=datetime.now(timezone.utc).isoformat(),pairs=plan)
    # Persist intent before the first move, including hashes for recovery.
    write_json(manifest,data)
    results=[]
    for pair in data["pairs"]:
        moved=[]
        try:
            if guard is not None:
                guard(pair)
            expected={x["path"] for x in pair["files"]}
            actual={p.relative_to(root).as_posix() for p in pair_members(root,pair["image"])}
            if actual!=expected:
                raise ValueError("Pair membership changed after preview")
            for item in pair["files"]:
                if sha256_file(fs.safe_path(root,item["path"]))!=item["sha"]:
                    raise ValueError("Pair changed after preview")
            for item in pair["files"]:
                rel=item["path"]
                src=fs.safe_path(root,rel)
                dst=fs.safe_path(folder,"files/"+rel)
                _move_no_replace(src,dst,item["sha"])
                moved.append(item)
                item["state"]="moved"
                write_json(manifest,data)
            pair["state"]="moved"
        except Exception as exc:
            pair["state"]="failed"
            pair["error"]=str(exc)
            for item in reversed(moved):
                try:
                    _move_no_replace(fs.safe_path(folder,"files/"+item["path"]),fs.safe_path(root,item["path"]),item["sha"])
                    item["state"]="rolled_back"
                except Exception as rollback:
                    item["state"]="recovery_needed"
                    pair["error"]+="; rollback: "+str(rollback)
        write_json(manifest,data)
        results.append(dict(image=pair["image"],state=pair["state"],error=pair.get("error","")))
    data["state"]="finished"
    write_json(manifest,data)
    return dict(operation=op,folder=str(folder),results=results)

def operations(root, category="duplicates"):
    base=quarantine_base(root,category)
    if not base.is_dir():
        return []
    fs.safe_path(root.parent,base.relative_to(root.parent).as_posix())
    result=[]
    for p in sorted(base.iterdir(),key=lambda x:x.name):
        if fs.is_link(p) or not p.is_dir() or len(p.name)!=32:
            continue
        try:
            data=read_json(fs.safe_path(p,"manifest.json"))
            if data["root"]==str(root) and data["id"]==p.name and data.get("category","duplicates")==category:
                result.append(dict(id=p.name,state=data["state"],created_at=data.get("created_at",""),pairs=[dict(image=x["image"],state=x.get("state","pending")) for x in data["pairs"]],caption=data.get("caption",{}).get("path")))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return sorted(result,key=lambda x:x["created_at"],reverse=True)

def restore(root,op,images=None,category="duplicates"):
    if len(op)!=32 or any(c not in "0123456789abcdef" for c in op):
        raise ValueError("Invalid operation")
    folder=_operation_root(root,op,category)
    manifest=fs.safe_path(folder,"manifest.json")
    data=read_json(manifest)
    if data["root"]!=str(root) or data["id"]!=op or data.get("category","duplicates")!=category:
        raise ValueError("Operation belongs to another dataset")
    results=[]
    if "caption" in data:
        item=data["caption"]
        try:
            if images is not None:
                raise ValueError("Restore the caption operation as a whole")
            dest=fs.safe_path(root,item["path"])
            if not dest.is_file() or sha256_file(dest)!=item["after_hash"]:
                raise ValueError("Copied caption changed or is missing")
            if item["had_original"]:
                original=fs.safe_path(folder,"original.txt")
                if sha256_file(original)!=item["before_hash"]:
                    raise ValueError("Recovery caption changed")
                def guard():
                    fs.safe_path(root,item["path"])
                    if sha256_file(dest)!=item["after_hash"]:
                        raise ValueError("Caption changed before restore")
                fs.atomic_bytes(dest,original.read_bytes(),create_parent=False,guard=guard)
            else:
                _move_no_replace(dest,fs.safe_path(folder,"copied-caption.txt"),item["after_hash"])
            data["state"]="caption_restored"
            write_json(manifest,data)
            return [dict(image=item["path"],state="restored",error="")]
        except (OSError,ValueError) as exc:
            return [dict(image=item["path"],state="restore_failed",error=str(exc))]
    for pair in data["pairs"]:
        if images is not None and pair["image"] not in images:
            continue
        moved=[]
        try:
            pending=[]
            for item in pair["files"]:
                rel=item["path"]
                src=fs.safe_path(folder,"files/"+rel)
                dst=fs.safe_path(root,rel)
                if not src.exists() and dst.is_file() and sha256_file(dst)==item["sha"]:
                    continue
                if not src.is_file() or dst.exists() or sha256_file(src)!=item["sha"]:
                    raise ValueError("Original path occupied, quarantined file changed, or file missing: "+rel)
                if dst.parent.is_dir():
                    for existing in dst.parent.iterdir():
                        if existing.name.casefold()==dst.name.casefold() or (dst.suffix.lower() in fs.IMAGE_EXTS and existing.suffix.lower() in fs.IMAGE_EXTS and existing.stem.casefold()==dst.stem.casefold()):
                            raise ValueError("Case or image stem conflict: "+existing.name)
                pending.append((src,dst,item))
            # Reject new sidecars of a quarantined image, even if the original
            # pair did not have a caption. Never attach unrelated tagging work.
            image=fs.safe_path(root,pair["image"])
            expected={x["path"].casefold() for x in pair["files"]}
            if image.parent.is_dir():
                for existing in image.parent.iterdir():
                    if existing.stem.casefold()==image.stem.casefold() and existing.suffix.lower()==".txt" and existing.relative_to(root).as_posix().casefold() not in expected:
                        raise ValueError("Unexpected caption at restore destination: "+existing.name)
            # Check all members before restoring any.
            for src,dst,item in pending:
                _move_no_replace(src,dst,item["sha"])
                moved.append((src,dst,item))
                item["state"]="restored"
                write_json(manifest,data)
            pair["state"]="restored"
            pair.pop("error",None)
        except Exception as exc:
            pair["state"]="restore_failed"
            pair["error"]=str(exc)
            for src,dst,item in reversed(moved):
                try:
                    _move_no_replace(dst,src,item["sha"])
                    item["state"]="moved"
                except Exception as rollback:
                    pair["error"]+="; rollback: "+str(rollback)
        write_json(manifest,data)
        results.append(dict(image=pair["image"],state=pair["state"],error=pair.get("error","")))
    return results
