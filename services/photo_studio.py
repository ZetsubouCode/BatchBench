"""Local Photo Adjust studio: read-only previews, versioned presets and safe copy export."""
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from threading import RLock, Thread, Event, BoundedSemaphore
from uuid import uuid4
import json
import os
import re
import shutil
import tempfile
import time

from PIL import Image, ImageOps, ImageCms
from utils.image_ops import apply_preset, normalize_adjustments
from utils.io import readable_path
from services.paths import user_path

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MARKER = ".bb-photo-adjust-output"
LOCK = RLock()
CACHE = OrderedDict()
CACHE_BYTES = 96 * 1024 * 1024
PLANS = OrderedDict()
JOBS = OrderedDict()
PRESET_LOCK = RLock()
RENDER_SLOTS = BoundedSemaphore(2)


def signature(path):
    st = path.stat()
    return st.st_size, st.st_mtime_ns


def within(path, root):
    return path == root or root in path.parents


def is_output(path):
    return path.name.lower().startswith("_batch_adjust_out") or (path / MARKER).is_file()


def scan(root, recursive=True, exclude=None):
    """Deterministic snapshot; never traverse symlinks or previous studio outputs."""
    result = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        here = Path(directory)
        dirs[:] = sorted((d for d in dirs if not (here / d).is_symlink()
                          and within((here / d).resolve(), root)
                          and not is_output(here / d)
                          and (exclude is None or (here / d).resolve() != exclude)),
                         key=str.casefold) if recursive else []
        for name in sorted(names, key=str.casefold):
            path = here / name
            if path.suffix.lower() in EXTS and not path.is_symlink() and path.is_file() and within(path.resolve(), root):
                result.append(path.relative_to(root).as_posix())
    return result


def load_image(path, size):
    # Cache only bounded, decoded originals. Copy before returning to prevent mutation.
    key = (str(path), signature(path), size)
    if size:
        with LOCK:
            if key in CACHE:
                CACHE.move_to_end(key)
                return CACHE[key].copy()
    with Image.open(path) as src:
        if getattr(src, "n_frames", 1) != 1:
            raise ValueError("Animated/multi-frame images are not supported.")
        if src.width * src.height > 32_000_000:
            raise ValueError("Image exceeds the 32 megapixel safety limit.")
        if size and src.format == "JPEG":
            src.draft("RGB", (size, size))
        source = ImageOps.exif_transpose(src)
        has_alpha = "A" in source.getbands() or "transparency" in source.info
        alpha = source.convert("RGBA").getchannel("A") if has_alpha else None
        metadata = {k: source.info[k] for k in ("exif", "dpi") if k in source.info}
        icc = source.info.get("icc_profile")
        if icc:
            input_mode = source.mode if source.mode in ("RGB", "CMYK", "L", "LAB") else "RGB"
            profile = ImageCms.ImageCmsProfile(BytesIO(icc))
            srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
            img = ImageCms.profileToProfile(source.convert(input_mode), profile, srgb, outputMode="RGB")
            metadata["icc_profile"] = srgb.tobytes()
        else:
            img = source.convert("RGB")
        if alpha is not None:
            img.putalpha(alpha)
        img.info.update(metadata)
        if size:
            img.thumbnail((size, size), Image.Resampling.LANCZOS)
    if size:
        with LOCK:
            old = CACHE.pop(key, None)
            if old is not None:
                old.close()
            CACHE[key] = img.copy()
            CACHE.move_to_end(key)
            while sum(x.width*x.height*len(x.getbands()) for x in CACHE.values()) > CACHE_BYTES:
                CACHE.popitem(last=False)[1].close()
    return img


def adjusted(img, cfg):
    out = apply_preset(img, cfg)
    if "A" in img.getbands():
        out.putalpha(img.getchannel("A"))
    out.info.update({k: img.info[k] for k in ("exif", "icc_profile", "dpi") if k in img.info})
    return out


def preview(path, cfg, size, original=False):
    with RENDER_SLOTS:
        img = load_image(path, size)
        out = img if original else adjusted(img, cfg)
        buf = BytesIO()
        # PNG for transparent images and original-resolution inspection.
        if "A" in out.getbands() or not size:
            out.save(buf, "PNG", compress_level=1)
            mime = "image/png"
        else:
            out.save(buf, "JPEG", quality=93, optimize=False)
            mime = "image/jpeg"
        buf.seek(0)
        return buf, mime


def preset_path():
    return user_path("settings", "photo_adjust_presets.json")


def read_presets():
    path = preset_path()
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Invalid custom preset store.")
    return {name: normalize_adjustments(cfg, 2) for name, cfg in raw.items()}


def edit_preset(payload):
    name = str(payload.get("name") or "").strip()
    if not name or len(name) > 80 or any(ord(c) < 32 for c in name):
        raise ValueError("Preset name must contain 1–80 printable characters.")
    action = payload.get("action")
    with PRESET_LOCK:
        data = read_presets()
        if action == "delete":
            if name not in data:
                raise ValueError("Preset not found.")
            del data[name]
        elif action in ("save", "update"):
            if (action == "save") == (name in data):
                raise ValueError("Preset already exists or no longer exists.")
            if len(data) >= 200 and name not in data:
                raise ValueError("Custom preset limit reached.")
            data[name] = normalize_adjustments(payload.get("cfg"), 2)
        elif action == "rename":
            new_name = str(payload.get("new_name") or "").strip()
            if not new_name or len(new_name) > 80 or any(ord(c) < 32 for c in new_name) or new_name in data or name not in data:
                raise ValueError("Invalid or duplicate preset name.")
            data[new_name] = data.pop(name)
        else:
            raise ValueError("Unknown preset action.")
        path = preset_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".photo-presets-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return data


def output_root(root, raw):
    if raw:
        return readable_path(raw).resolve()
    base = root / "_batch_adjust_out"
    dst = base
    i = 1
    while dst.exists():
        dst = root / f"{base.name}_{i}"
        i += 1
    return dst


def plan_export(root, dst, payload):
    if within(root, dst):
        raise ValueError("Output must not be the source or an ancestor.")
    if dst.exists() and not dst.is_dir():
        raise ValueError("Output is not a folder.")
    if within(dst, root) and dst.is_dir() and any(dst.iterdir()) and not is_output(dst):
        raise ValueError("Choose an empty or previous Photo Adjust output folder inside the source.")
    suffix = str(payload.get("suffix", "_adj"))
    if len(suffix) > 64 or re.search(r'[<>:"/\\|?*\x00-\x1f]', suffix) or suffix.endswith((" ", ".")):
        raise ValueError("Invalid filename suffix.")
    fmt = payload.get("format", "same")
    if fmt not in ("same", "jpg", "png", "webp"):
        raise ValueError("Invalid output format.")
    cfg = normalize_adjustments(payload.get("cfg"), 2)
    limit = int(payload.get("limit", 0))
    if limit < 0:
        raise ValueError("File limit must be nonnegative.")
    rels = scan(root, bool(payload.get("recursive", True)), dst)
    selected = payload.get("selected")
    if selected is not None:
        if not isinstance(selected, list) or any(not isinstance(x, str) for x in selected):
            raise ValueError("Invalid selected images.")
        selected = set(selected)
        if not selected.issubset(rels):
            raise ValueError("Selected images changed. Reload source.")
        rels = [r for r in rels if r in selected]
    if limit:
        rels = rels[:limit]
    if not rels:
        raise ValueError("No images to export.")
    copy_txt = bool(payload.get("copy_captions", True))
    rows, reserved, occupied_by_parent, captions_by_parent = [], set(), {}, {}
    for rel in rels:
        src = root / rel
        parent = dst / Path(rel).parent
        if not within(parent.resolve(), dst):
            raise ValueError("Output subfolder escapes destination.")
        caption = src.with_suffix(".txt")
        # Windows case variants are naturally handled; Linux needs explicit lookup.
        if copy_txt:
            if src.parent not in captions_by_parent:
                by_stem = {}
                for p in src.parent.iterdir():
                    if p.is_file() and p.suffix.lower() == ".txt":
                        by_stem.setdefault(p.stem.casefold(), []).append(p)
                captions_by_parent[src.parent] = by_stem
            matches = captions_by_parent[src.parent].get(src.stem.casefold(), [])
            if len(matches) > 1:
                raise ValueError(f"Ambiguous caption: {rel}")
            if matches:
                caption = matches[0]
        caption = caption if copy_txt and caption.is_file() else None
        if caption and (caption.is_symlink() or not within(caption.resolve(), root)):
            raise ValueError(f"Unsafe caption: {rel}")
        ext = src.suffix.lower() if fmt == "same" else "." + fmt
        stem = src.stem + suffix
        if parent not in occupied_by_parent:
            occupied_by_parent[parent] = {p.stem.casefold() for p in parent.iterdir()} if parent.is_dir() else set()
        occupied = occupied_by_parent[parent]
        bump = 0
        while True:
            candidate = stem if not bump else f"{stem}_{bump}"
            key = (str(parent).casefold(), candidate.casefold())
            if candidate.casefold() not in occupied and key not in reserved:
                reserved.add(key)
                break
            bump += 1
        out = parent / (candidate + ext)
        rows.append((src, signature(src), caption, signature(caption) if caption else None, out, bump > 0))
    return {"root": root, "dst": dst, "cfg": cfg, "rows": rows, "copy_txt": copy_txt,
            "rels": rels, "created": time.monotonic()}


def publish(temp, dest):
    # Prefer atomic exclusive publication. Fall back to exclusive copy on
    # filesystems without hardlinks, removing partial output on failure.
    try:
        os.link(temp, dest)
        return
    except FileExistsError:
        raise
    except OSError:
        pass
    created = False
    try:
        with dest.open("xb") as target:
            created = True
            with temp.open("rb") as source:
                shutil.copyfileobj(source, target)
    except Exception:
        if created:
            dest.unlink(missing_ok=True)
        raise


def export_one(row, cfg, root, dst):
    src, sig, caption, csig, out, _ = row
    if signature(src) != sig or (caption and signature(caption) != csig):
        raise ValueError("Source changed after export review.")
    if not within(src.resolve(), root) or (caption and not within(caption.resolve(), root)):
        raise ValueError("Source path changed.")
    if not within(out.parent.resolve(), dst) or dst.resolve() != dst:
        raise ValueError("Output path changed.")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not within(out.parent.resolve(), dst) or dst.resolve() != dst:
        raise ValueError("Output path changed.")
    if any(p.stem.casefold() == out.stem.casefold() for p in out.parent.iterdir()):
        raise FileExistsError("Output image or caption name is no longer available.")
    with RENDER_SLOTS:
        img = load_image(src, 0)
        result = adjusted(img, cfg)
    fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP", ".bmp": "BMP"}[out.suffix.lower()]
    if "A" in result.getbands() and fmt not in ("PNG", "WEBP"):
        if result.getchannel("A").getextrema()[0] != 255:
            raise ValueError("Output format cannot preserve transparency. Choose PNG or WebP.")
        result = result.convert("RGB")
    options = {"quality": 95} if fmt in ("JPEG", "WEBP") else {}
    if fmt == "WEBP":
        options["method"] = 4
    if fmt in ("JPEG", "PNG", "WEBP"):
        for key in ("icc_profile", "exif"):
            if result.info.get(key):
                options[key] = result.info[key]
    if fmt in ("JPEG", "PNG") and result.info.get("dpi"):
        options["dpi"] = result.info["dpi"]
    published = []
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".bb-adjust-") as stage:
        tmp = Path(stage) / out.name
        result.save(tmp, fmt, **options)
        with Image.open(tmp) as check:
            check.verify()
        if caption:
            shutil.copyfile(caption, Path(stage) / "caption.txt")
        if signature(src) != sig or (caption and signature(caption) != csig):
            raise ValueError("Source changed during processing.")
        try:
            publish(tmp, out)
            published.append(out)
            if caption:
                dest_txt = out.with_suffix(".txt")
                publish(Path(stage) / "caption.txt", dest_txt)
                published.append(dest_txt)
        except Exception:
            for path in reversed(published):
                path.unlink(missing_ok=True)
            raise


def run_job(job, plan):
    try:
        dst = plan["dst"]
        dst.mkdir(parents=True, exist_ok=True)
        if dst.resolve() != dst:
            raise ValueError("Output path changed.")
        if within(dst, plan["root"]):
            marker = dst / MARKER
            if marker.is_symlink():
                raise ValueError("Unsafe output marker.")
            if not marker.exists():
                with marker.open("x", encoding="utf-8") as f:
                    f.write("BatchBench Photo Adjust output folder\n")
        for row in plan["rows"]:
            if job["stop"].is_set():
                break
            try:
                export_one(row, plan["cfg"], plan["root"], dst)
                with LOCK:
                    job["succeeded"] += 1
            except Exception as exc:
                with LOCK:
                    job["failed"] += 1
                    if len(job["errors"]) < 100:
                        job["errors"].append(f"{row[0].name}: {exc}")
            with LOCK:
                job["processed"] += 1
        with LOCK:
            job["status"] = "cancelled" if job["stop"].is_set() else ("partial" if job["failed"] else "completed")
    except Exception as exc:
        with LOCK:
            job["errors"].append(str(exc))
            job["status"] = "failed"


def register_photo_studio(app, allowed, work_dir, builtins):
    from flask import request, jsonify, send_file

    def root_of(raw):
        root = readable_path(raw or str(work_dir)).resolve()
        if not allowed(root):
            raise ValueError("Source is outside allowed roots.")
        if not root.is_dir():
            raise ValueError("Source folder not found. Select a valid folder.")
        return root

    def target_of(root, rel):
        relative = Path(str(rel or ""))
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            raise ValueError("Invalid image path.")
        path = (root / relative).resolve()
        if not within(path, root) or not allowed(path) or not path.is_file() or path.suffix.lower() not in EXTS:
            raise ValueError("Invalid or missing image.")
        return path

    def error(exc):
        return jsonify(ok=False, error=str(exc)), 400

    @app.get("/api/photo-studio/images")
    def photo_studio_images():
        try:
            root = root_of(request.args.get("folder"))
            rels = scan(root, request.args.get("recursive", "1") == "1")
            return jsonify(ok=True, folder=str(root), images=rels, total=len(rels))
        except Exception as exc:
            return error(exc)

    @app.route("/api/photo-studio/preview", methods=["GET", "POST"])
    def photo_studio_preview():
        try:
            p = request.args if request.method == "GET" else request.get_json()
            root = root_of(p.get("folder"))
            target = target_of(root, p.get("rel"))
            size = int(p.get("size", 960))
            if size != 0:
                size = max(96, min(size, 2048))
            cfg = normalize_adjustments(p.get("cfg", {}), 2)
            buf, mime = preview(target, cfg, size, request.method == "GET")
            response = send_file(buf, mimetype=mime, conditional=False)
            response.headers["Cache-Control"] = "no-store"
            return response
        except Exception as exc:
            return error(exc)

    @app.route("/api/photo-studio/presets", methods=["GET", "POST"])
    def photo_studio_presets():
        try:
            with PRESET_LOCK:
                custom = read_presets() if request.method == "GET" else edit_preset(request.get_json())
            return jsonify(ok=True, builtins=builtins, custom=custom)
        except Exception as exc:
            return error(exc)

    @app.post("/api/photo-studio/plan")
    def photo_studio_plan():
        try:
            p = request.get_json()
            root = root_of(p.get("folder"))
            dst = output_root(root, p.get("output"))
            if not allowed(dst):
                raise ValueError("Output outside allowed roots.")
            plan = plan_export(root, dst, p)
            token = uuid4().hex
            with LOCK:
                PLANS[token] = plan
                while len(PLANS) > 4:
                    PLANS.popitem(last=False)
            rows = plan["rows"]
            return jsonify(ok=True, token=token, output=str(dst), total=len(rows),
                           renamed=sum(r[5] for r in rows), captions=sum(r[2] is not None for r in rows),
                           missing=sum(r[2] is None for r in rows) if plan["copy_txt"] else 0,
                           examples=[str(r[4].relative_to(dst)) for r in rows[:6]])
        except Exception as exc:
            return error(exc)

    @app.post("/api/photo-studio/export")
    def photo_studio_export():
        try:
            token = request.get_json().get("token")
            with LOCK:
                if any(j["status"] == "running" for j in JOBS.values()):
                    raise ValueError("Another photo export is running.")
                plan = PLANS.pop(token, None)
                if not plan or time.monotonic() - plan["created"] > 300:
                    raise ValueError("Export review expired. Review again.")
                for src, sig, cap, csig, out, _ in plan["rows"]:
                    if signature(src) != sig or (cap and signature(cap) != csig) or out.exists() or (cap and out.with_suffix(".txt").exists()):
                        raise ValueError("Files changed since review. Review again.")
                job_id = uuid4().hex
                job = {"status": "running", "total": len(plan["rows"]), "processed": 0,
                       "succeeded": 0, "failed": 0, "errors": [], "output": str(plan["dst"]), "stop": Event()}
                JOBS[job_id] = job
                while len(JOBS) > 8:
                    JOBS.popitem(last=False)
                Thread(target=run_job, args=(job, plan), daemon=True).start()
            return jsonify(ok=True, job=job_id)
        except Exception as exc:
            return error(exc)

    @app.route("/api/photo-studio/jobs/<job_id>", methods=["GET", "POST"])
    def photo_studio_job(job_id):
        with LOCK:
            job = JOBS.get(job_id)
            if not job:
                return jsonify(ok=False, error="Job not found."), 404
            if request.method == "POST":
                job["stop"].set()
            return jsonify(ok=True, **{k: list(v) if k == "errors" else v for k, v in job.items() if k != "stop"})
