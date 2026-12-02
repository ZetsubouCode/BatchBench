"""Crop output journal. Only verified staged files are published."""
import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

from services import dataset_inspection as fs, quarantine as q
from services.image_fingerprints import sha256_file


def recovery_base(root):
    return root.parent/("_recovery" if root.name.casefold()=="dataset" and (root.parent/"database").is_dir() else root.name+"_recovery")/"cropping"


def operation_folder(root,op):
    if len(op)!=32 or any(c not in "0123456789abcdef" for c in op):
        raise ValueError("Invalid operation ID")
    return fs.safe_path(root.parent,(recovery_base(root)/op).relative_to(root.parent).as_posix())


def create(root,path,output,mode,action):
    op=uuid4().hex
    folder=operation_folder(root,op)
    folder.mkdir(parents=True,exist_ok=False)
    data=dict(id=op,root=str(root),source=path,output=str(output),mode=mode,action=action,state="preparing",files=[],created_at=datetime.now(timezone.utc).isoformat())
    write(folder,data)
    return folder,data


def write(folder,data):
    q.write_json(folder/"manifest.json",data)


def stage(destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=".bb-crop-",suffix=".tmp",dir=destination.parent)
    os.close(fd)
    return Path(name)


def copy_verified(src,dst,digest):
    with src.open("rb") as inp,dst.open("xb") as out:
        shutil.copyfileobj(inp,out,1024*1024)
        out.flush()
        os.fsync(out.fileno())
    if sha256_file(dst)!=digest or sha256_file(src)!=digest:
        raise ValueError("Copy verification failed")


def collision(destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Output already exists: "+str(destination))
    if destination.parent.is_dir():
        for p in destination.parent.iterdir():
            if p.name.casefold()==destination.name.casefold() or (p.stem.casefold()==destination.stem.casefold() and p.suffix.lower() in fs.IMAGE_EXTS|{".txt"}):
                raise FileExistsError("Output stem already occupied: "+str(p))


def publish(folder,data,staged,guard):
    """staged contains (temp, destination, digest); replace only original image."""
    committed=[]
    try:
        guard()
        if data["mode"]=="replace":
            src=Path(data["root"])/data["source"]
            original=folder/"original"
            digest=sha256_file(src)
            data["original_sha"]=digest
            data["original_stamp"]=fs.file_stamp(src)
            write(folder,data)
            copy_verified(src,original,digest)
            guard()
        else:
            for _,dest,_ in staged:
                collision(dest)
        for tmp,_,digest in staged:
            with tmp.open("r+b") as stream:
                os.fsync(stream.fileno())
            if sha256_file(tmp)!=digest:
                raise ValueError("Staged output changed before publication")
        data["files"]=[dict(path=str(dest),sha=digest,state="pending") for _,dest,digest in staged]
        data["state"]="publishing"
        write(folder,data)
        for (tmp,dest,digest),item in zip(staged,data["files"]):
            guard()
            if data["mode"]=="replace":
                if sha256_file(dest)!=data["original_sha"]:
                    raise ValueError("Original changed before replace")
                os.replace(tmp,dest)
            else:
                # Exclusive publish of staged file; no overwrite. Verified copy fallback.
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError(str(dest))
                try:
                    os.link(tmp,dest)
                except FileExistsError:
                    raise
                except OSError:
                    # Exclusive destination; a failed partial copy is retained and reported.
                    copy_verified(tmp,dest,digest)
            committed.append(item)
            item["state"]="written"
            if sha256_file(dest)!=digest:
                raise ValueError("Published output verification failed")
            write(folder,data)
        data["state"]="complete"
        write(folder,data)
    except Exception as exc:
        data["state"]="partial" if data["files"] else "failed"
        data["error"]=str(exc)
        write(folder,data)
        raise
    finally:
        for tmp,_,_ in staged:
            tmp.unlink(missing_ok=True)


def history(root):
    base=recovery_base(root)
    if not base.exists():
        return []
    fs.safe_path(root.parent,base.relative_to(root.parent).as_posix())
    result=[]
    for child in base.iterdir():
        try:
            folder=operation_folder(root,child.name)
            data=q.read_json(fs.safe_path(folder,"manifest.json"))
            if data.get("root")==str(root) and data.get("id")==child.name:
                result.append(data)
        except (OSError,ValueError,TypeError,KeyError):
            continue
    return sorted(result,key=lambda x:x.get("created_at",""),reverse=True)


def restore(root,op):
    folder=operation_folder(root,op)
    data=q.read_json(fs.safe_path(folder,"manifest.json"))
    if data.get("root")!=str(root) or data.get("id")!=op:
        raise ValueError("Operation does not belong to this dataset")
    if data.get("mode")=="separate":
        return withdraw_outputs(root,folder,data)
    if data.get("mode")!="replace":
        raise ValueError("Unsupported recovery mode")
    if data.get("state") not in {"complete","partial","publishing"} or len(data.get("files",[]))!=1:
        raise ValueError("No recoverable replacement recorded")
    dest=fs.safe_path(root,data["source"])
    original=fs.safe_path(folder,"original")
    expected=data["files"][0]["sha"]
    if not dest.is_file() or not original.is_file():
        raise ValueError("Current image or recovery original missing")
    if sha256_file(dest)==data["original_sha"] and data["state"]!="complete":
        data["state"]="restored"
        write(folder,data)
        return data
    if sha256_file(dest)!=expected or sha256_file(original)!=data["original_sha"]:
        raise ValueError("Current image or recovery original changed; no overwrite performed")
    tmp=stage(dest)
    try:
        with original.open("rb") as inp,tmp.open("wb") as out:
            shutil.copyfileobj(inp,out,1024*1024)
            out.flush()
            os.fsync(out.fileno())
        if sha256_file(tmp)!=data["original_sha"] or sha256_file(dest)!=expected:
            raise ValueError("Restore verification failed")
        os.replace(tmp,dest)
        data["state"]="restored"
        write(folder,data)
    finally:
        tmp.unlink(missing_ok=True)
    return data


def withdraw_outputs(root,folder,data):
    """Explicitly withdraw unchanged outputs into recovery, never delete them."""
    from services.crop_workspace import output_path
    output=output_path(root,data["output"])
    if data.get("state") not in {"partial","publishing","complete"}:
        raise ValueError("No published outputs to recover")
    pending=[]
    for item in data["files"]:
        rel=Path(item["path"]).relative_to(output).as_posix()
        src=fs.safe_path(output,rel)
        dest=fs.safe_path(folder,"withdrawn/"+rel)
        if not src.exists():
            if dest.is_file() and sha256_file(dest)==item["sha"]:
                continue
            if item["state"]=="pending":
                continue
            raise ValueError("Previously published file missing: "+rel)
        if item["state"]=="pending":
            raise ValueError("Interrupted publication ownership is uncertain; inspect manually: "+rel)
        if sha256_file(src)!=item["sha"] or dest.exists():
            raise ValueError("Output changed or recovery destination occupied: "+rel)
        pending.append((src,dest,item))
    for src,dest,item in pending:
        q._move_no_replace(src,dest,item["sha"])
        item["state"]="withdrawn"
        write(folder,data)
    data["state"]="restored"
    write(folder,data)
    return data
