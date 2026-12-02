"""Shared read-only plan and guarded file transfer for assembly tools."""
import hashlib
import json
import shutil
from threading import Lock
from utils.io import readable_path
from utils.parse import parse_int

LOCK = Lock()


def folders(form, source_key, output_key, default, allowed):
    raw = str(form.get(source_key) or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("Source folder is required.")
    source = readable_path(raw).resolve()
    if not source.is_dir():
        raise ValueError("Source folder not found.")
    raw = str(form.get(output_key) or "").strip().strip('"').strip("'")
    candidate = readable_path(raw) if raw else (source / default)
    if candidate.is_symlink():
        raise ValueError("Output folder must not be a symbolic link.")
    output = candidate.resolve()
    if output == source or output in source.parents:
        raise ValueError("Choose a separate output folder.")
    if output.exists() and not output.is_dir():
        raise ValueError("Output path is not a folder.")
    if not allowed(source) or not allowed(output):
        raise ValueError("Folder is outside the allowed paths.")
    return source, output


def fingerprint(settings, sources, output):
    def state(p):
        s = p.lstat()
        return (str(p), s.st_size, s.st_mtime_ns)
    entries = sorted((state(p) for p in output.iterdir()), key=lambda x:x[0]) if output.is_dir() else []
    return hashlib.sha256(json.dumps([settings, [state(p) for p in sources], entries], sort_keys=True).encode()).hexdigest()


def require_review(form, token):
    if form.get("assembly_ui") and form.get("assembly_token") != token:
        raise ValueError("Preview is missing or outdated. Preview again.")


def page_items(form, items, limit=40):
    pages = max(1, (len(items)+limit-1)//limit)
    page = min(pages-1,max(0,parse_int(form.get("assembly_page"),0)))
    return dict(page=page,pages=pages,rows=items[page*limit:(page+1)*limit])


def copy_exclusive(src,dst):
    with dst.open("xb"):
        pass
    try:
        shutil.copy2(src,dst)
    except Exception:
        dst.unlink(missing_ok=True)
        raise


def transfer_pair(src,dst,txt=None,dest=None,move=False):
    pairs=[(src,dst)]+([(txt,dest)] if txt and dest else [])
    created,removed=[],[]
    try:
        def signature(path):
            st=path.lstat()
            return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
        if any(a.is_symlink() for a,_ in pairs):
            raise ValueError("Source changed to a symbolic link.")
        original_state={a:signature(a) for a,_ in pairs}
        for a,b in pairs:
            copy_exclusive(a,b)
            created.append((a,b))
        if move:
            if any(signature(a)!=original_state[a] for a,_ in pairs):
                raise ValueError("Source changed during copy; originals were not removed.")
            for a,b in pairs:
                a.unlink()
                removed.append((a,b))
        return True,""
    except Exception as exc:
        issues=[]
        for a,b in reversed(removed):
            try:
                copy_exclusive(b,a)
            except OSError as err:
                issues.append(f"Recovery failed for {a}: {err}; retained {b}")
        if not issues:
            for _,b in reversed(created):
                try:
                    b.unlink()
                except OSError as err:
                    issues.append(f"Cleanup failed for {b}: {err}")
        return False,"; ".join([str(exc)]+issues)
