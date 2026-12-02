"""Read-only dataset inventory and inspection shared by Health and Workflow."""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
import threading
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageStat
from services.paths import user_path
from services.clip_token_check import estimate_token_count, exact_token_count, try_get_clip_tokenizer
from utils.tags import tag_compare_key, to_caption_tag
from utils.parse import parse_bool

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
VERSION = 1
MAX_PIXELS = 16_000_000
DECODE_LOCK = threading.Lock()
MAX_CAPTION = 2 * 1024 * 1024
CACHE_LIMIT = 24 * 1024 * 1024
CACHE_ENTRIES = 20000
CACHE_ROOTS = 8
RULES = {
    "no_images": ("No images found", "Pair integrity", "EEE"),
    "missing_captions": ("Missing captions", "Pair integrity", "IWE"),
    "orphan_txt": ("Orphan captions", "Pair integrity", "IWW"),
    "ambiguous_pair": ("Ambiguous image-caption pairs", "Pair integrity", "EEE"),
    "case_collision": ("Case collisions", "Pair integrity", "EEE"),
    "duplicate_stems": ("Same basename in different folders", "Pair integrity", "III"),
    "failed_reads": ("Unreadable captions", "Caption quality", "WEE"),
    "empty_captions": ("Empty captions", "Caption quality", "IWE"),
    "duplicate_tags": ("Duplicate logical tags", "Caption quality", "WWW"),
    "noncanonical_tags": ("Noncanonical descriptive tags", "Caption quality", "IWW"),
    "malformed_tags": ("Excessive whitespace", "Caption quality", "IWW"),
    "empty_entries": ("Empty tag entries", "Caption quality", "IWW"),
    "caption_structure": ("Caption requires manual review", "Caption quality", "IWW"),
    "special_blocks": ("Optional or warning blocks", "Caption quality", "IIW"),
    "missing_trigger": ("Missing configured trigger", "Caption quality", "-WE"),
    "trigger_position": ("Trigger position", "Caption quality", "-WW"),
    "token_limit": ("Token budget exceeded", "Caption quality", "-WW"),
    "invalid_image": ("Invalid or damaged images", "Image quality", "EEE"),
    "zero_image": ("Zero-byte images", "Image quality", "EEE"),
    "low_resolution": ("Low resolution", "Image quality", "WWW"),
    "aspect_ratio": ("Extreme aspect ratio", "Image quality", "WWW"),
    "large_image": ("Large images", "Image quality", "WWW"),
    "format_mismatch": ("Image format mismatch", "Image quality", "WWW"),
    "animated": ("Animated images", "Image quality", "IIW"),
    "transparent": ("Transparency present", "Image quality", "III"),
    "fully_transparent": ("Fully transparent images", "Image quality", "WWW"),
    "blank": ("Potentially blank images", "Image quality", "WWW"),
    "skipped_verification": ("Verification skipped", "Image quality", "WWW"),
    "unreadable": ("Unreadable files or directories", "Pair integrity", "EEE"),
    "unsafe_path": ("Excluded links or unsafe paths", "Cleanliness", "WWW"),
    "staged_pairs": ("Staged images", "Cleanliness", "IIW"),
    "bak_files": ("Backup files", "Cleanliness", "IIW"),
    "unsupported": ("Unsupported files", "Cleanliness", "IIW"),
}
FIXES = {"duplicate_tags", "noncanonical_tags", "malformed_tags", "empty_entries", "trigger_position"}


def options(raw=None, legacy=False):
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValueError("Inspection options must be an object.")
    def choice(k, allowed, default):
        v = raw.get(k, default)
        if v not in allowed:
            raise ValueError("Invalid " + k)
        return v
    def number(k, default, low, high):
        v = float(raw.get(k, default))
        if not math.isfinite(v) or not low <= v <= high:
            raise ValueError("Invalid " + k)
        return v
    trigger = str(raw.get("trigger") or "").strip()
    if len(trigger) > 512 or any(c in trigger for c in ",\r\n"):
        raise ValueError("Trigger must be one literal tag.")
    return dict(profile=choice("profile", ("raw", "wip", "final"), "final" if legacy else "wip"),
                depth=choice("depth", ("quick", "deep"), "quick"),
                recursive=parse_bool(raw.get("recursive"), True),
                min_short_edge=int(number("min_short_edge", 512, 1, 65536)),
                max_aspect_ratio=number("max_aspect_ratio", 3, 1, 1000),
                large_image_mp=number("large_image_mp", 16, .01, 10000),
                token_mode=choice("token_mode", ("off", "estimate", "exact"), "estimate"),
                token_limit=int(number("token_limit", 77, 1, 100000)),
                trigger_mode=choice("trigger_mode", ("auto", "manual", "off"), "auto"),
                trigger=trigger, trigger_first=parse_bool(raw.get("trigger_first"), False),
                cache=parse_bool(raw.get("cache"), True),
                force=parse_bool(raw.get("force"), False))


def is_link(path):
    s = path.lstat()
    return path.is_symlink() or bool(getattr(s, "st_file_attributes", 0) & 0x400)


def safe_path(root, relative):
    root = Path(root).resolve()
    rel = Path(str(relative).replace("\\", "/"))
    if not relative or rel.is_absolute() or rel.drive or ".." in rel.parts or ":" in str(rel):
        raise ValueError("Invalid dataset-relative path.")
    target = root
    for part in rel.parts:
        target = target / part
        if (target.exists() or target.is_symlink()) and is_link(target):
            raise ValueError("Links and junctions are excluded.")
    if root not in target.resolve().parents:
        raise ValueError("Path outside dataset.")
    return target


def file_stamp(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]


def atomic_bytes(path, data, *, create_parent=True, guard=None):
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".bb-health-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if guard is not None:
            guard()
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def inventory(root, recursive, exts=IMAGE_EXTS):
    rows, extras, problems = [], [], []
    # Project metadata is excluded only for a recognized project layout.
    project = (root / "dataset").is_dir() and (root / "database").is_dir()
    stack = [(root, False)]
    while stack:
        folder, staged = stack.pop()
        try:
            children = sorted(folder.iterdir(), key=lambda p: (p.name.casefold(), p.name))
        except OSError as e:
            problems.append(("unreadable", folder.relative_to(root).as_posix(), str(e)))
            continue
        for p in children:
            rel = p.relative_to(root).as_posix()
            low = p.name.lower()
            try:
                if is_link(p):
                    problems.append(("unsafe_path", rel, "Link or junction excluded"))
                    continue
                if p.is_dir():
                    if low == "_temp":
                        # Staging is accounted separately, never interpreted as captions.
                        if recursive or folder == root:
                            stack.append((p, True))
                    elif recursive and not low.startswith(".") and not (project and folder == root and low == "database"):
                        stack.append((p, staged))
                    continue
                if not p.is_file():
                    continue
                ext = p.suffix.lower()
                if staged:
                    if ext in exts:
                        extras.append(("staged_pairs", rel, "Staged image"))
                    else:
                        extras.append(("staged_runtime", rel, "Staging metadata or other file"))
                    continue
                if low.startswith(".") or low in {"state.json", "thumbs.db", "desktop.ini"}:
                    continue
                if project and folder == root and low == "prompt.txt":
                    continue
                if ext == ".bak":
                    extras.append(("bak_files", rel, "Backup file"))
                elif ext in exts or ext == ".txt":
                    rows.append(dict(path=rel, kind="caption" if ext == ".txt" else "image", stamp=file_stamp(p)))
                else:
                    extras.append(("unsupported", rel, "Outside supported dataset formats"))
            except OSError as e:
                problems.append(("unreadable", rel, str(e)))
    return sorted(rows, key=lambda r: (r["path"].casefold(), r["path"])), extras, problems


def resolve_trigger(root, opt):
    # Known literals remain protected even when validation is disabled.
    if opt["trigger_mode"] == "manual":
        return opt["trigger"]
    project = root.parent if root.name.lower() == "dataset" else root
    prompt = project / "prompt.txt"
    try:
        if not ((project / "dataset").is_dir() and (project / "database").is_dir() and prompt.is_file()) or is_link(prompt):
            return ""
        from services.tag_editor import extract_trigger_word
        value = extract_trigger_word(prompt)
        return value if value and "," not in value and value != "trigger_word" else ""
    except (OSError, ValueError):
        return ""


def caption_parts(text):
    lines = text.splitlines(keepends=True)
    main = [i for i, line in enumerate(lines) if line.strip() and not line.lstrip().startswith("#")]
    return lines, main


def caption_analysis(path, trigger, opt, tokenizer):
    data = {}
    findings = []
    try:
        if path.stat().st_size > MAX_CAPTION:
            raise ValueError("Caption exceeds safe read limit.")
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")
    except (OSError, UnicodeError, ValueError) as e:
        return data, [("failed_reads", str(e))]
    lines, main = caption_parts(text)
    primary = lines[main[0]].rstrip("\r\n") if main else ""
    parts = primary.split(",")
    tags = [p.strip() for p in parts if p.strip()]
    data.update(tags=tags, fingerprint=hashlib.sha256(raw).hexdigest(), editable=len(main) <= 1)
    if not tags:
        findings.append(("empty_captions", "No usable main tags"))
    if len(main) > 1:
        findings.append(("caption_structure", "Multiple main caption lines; manual review required"))
    if any(l.lstrip().lower().startswith(("#optional:", "#warning:")) for l in lines):
        findings.append(("special_blocks", "Special caption blocks are present"))
    keys = [tag_compare_key(t) if t != trigger else ("literal:" + t) for t in tags]
    duplicates = [k for k, n in Counter(keys).items() if n > 1]
    if duplicates:
        findings.append(("duplicate_tags", ", ".join(duplicates)))
    if any(t != trigger and "_" in t and to_caption_tag(t) != t for t in tags):
        findings.append(("noncanonical_tags", "Descriptive tags use underscores"))
    if primary and any(not p.strip() for p in parts):
        findings.append(("empty_entries", "Empty comma-separated entry"))
    if any(p != (p.strip() if i == 0 else " " + p.strip()) or
           (p.strip() != trigger and " ".join(p.split()) != p.strip()) for i, p in enumerate(parts) if p.strip()):
        findings.append(("malformed_tags", "Noncanonical whitespace"))
    check_trigger = bool(trigger and opt["profile"] != "raw" and opt["trigger_mode"] != "off")
    if check_trigger and tags:
        if trigger not in tags:
            findings.append(("missing_trigger", trigger))
        elif opt["trigger_first"] and tags[0] != trigger:
            findings.append(("trigger_position", trigger))
    elif check_trigger:
        findings.append(("missing_trigger", trigger))
    if opt["profile"] != "raw" and opt["token_mode"] != "off":
        mode = "estimate"
        count = estimate_token_count(primary)
        if tokenizer is not None:
            try:
                count = exact_token_count(tokenizer, primary)
                mode = "exact"
            except Exception:
                pass
        data.update(tokens=count, token_mode=mode)
        if count > opt["token_limit"]:
            findings.append(("token_limit", f"{count} / {opt['token_limit']} ({mode})"))
    return data, findings


def image_analysis(path, opt):
    with DECODE_LOCK:
        return _image_analysis(path, opt)


def _image_analysis(path, opt):
    data, findings = {}, []
    try:
        if path.stat().st_size == 0:
            return data, [("zero_image", "Empty file")]
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as im:
                w, h = im.size
                fmt = im.format or ""
                frames = getattr(im, "n_frames", 1)
                alpha = "A" in im.getbands() or "transparency" in im.info
                data.update(width=w, height=h, format=fmt, frames=frames, alpha=alpha)
                if min(w, h) < opt["min_short_edge"]:
                    findings.append(("low_resolution", f"{w} × {h}"))
                if max(w, h) / max(1, min(w, h)) > opt["max_aspect_ratio"]:
                    findings.append(("aspect_ratio", f"{w} × {h}"))
                if w * h > opt["large_image_mp"] * 1_000_000:
                    findings.append(("large_image", f"{w*h/1_000_000:.1f} MP"))
                expected = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP", ".bmp": "BMP", ".gif": "GIF"}.get(path.suffix.lower())
                if expected and expected != fmt:
                    findings.append(("format_mismatch", fmt))
                if frames > 1:
                    findings.append(("animated", f"{frames} frames"))
                if alpha:
                    findings.append(("transparent", "Alpha channel or transparency metadata"))
                if opt["depth"] != "deep":
                    return data, findings
                if w*h > MAX_PIXELS or frames > 1:
                    return data, findings + [("skipped_verification", "Pixel safety limit or animated image; full verification not performed")]
                im.verify()
            with Image.open(path) as im:
                im.load()
                if alpha:
                    rgba = im.convert("RGBA")
                    if rgba.getchannel("A").getextrema()[1] == 0:
                        findings.append(("fully_transparent", "All alpha values are zero"))
                    rgba.close()
                thumb = im.convert("RGB")
                thumb.thumbnail((64, 64))
                if max(ImageStat.Stat(thumb).stddev) < 1:
                    findings.append(("blank", "Nearly uniform sampled image; review manually"))
                thumb.close()
                data["verified"] = True
    except (Image.DecompressionBombWarning, Image.DecompressionBombError, MemoryError) as e:
        findings.append(("skipped_verification", str(e) or "Resource limit"))
    except (OSError, ValueError, SyntaxError, EOFError, ZeroDivisionError) as e:
        findings.append(("invalid_image", str(e)))
    return data, findings


def cache_path(root):
    key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()
    return user_path("data", "cache", "dataset_health", key + ".json")


def valid_cache_entry(old, key):
    if not isinstance(old, dict) or old.get('key') != key or not isinstance(old.get('data'), dict) or not isinstance(old.get('findings'), list):
        return False
    data = old['data']
    if 'tags' in data and (not isinstance(data['tags'], list) or not all(isinstance(t,str) for t in data['tags'])):
        return False
    for field in ('width','height','tokens','frames'):
        if field in data and (not isinstance(data[field],int) or data[field] < 0 or (field in ('width','height') and data[field] == 0)):
            return False
    if 'width' in data and ('height' not in data or not isinstance(data.get('format'),str)):
        return False
    return all(isinstance(item,(tuple,list)) and len(item)==2 and isinstance(item[0],str) and item[0] in RULES and isinstance(item[1],str) for item in old['findings'])


def load_cache(root, opt):
    p = cache_path(root)
    try:
        if opt["cache"] and not opt["force"] and p.stat().st_size <= CACHE_LIMIT:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if obj.get("version") == VERSION and isinstance(obj.get("entries"), dict):
                return obj["entries"]
    except (OSError, ValueError, TypeError):
        pass
    return {}


def store_cache(root, entries):
    try:
        p = cache_path(root)
        limited = dict(list(entries.items())[-CACHE_ENTRIES:])
        raw = json.dumps({"version": VERSION, "entries": limited}, ensure_ascii=False).encode("utf-8")
        if len(raw) <= CACHE_LIMIT:
            atomic_bytes(p, raw)
            candidates = sorted(p.parent.glob("*.json"), key=lambda v: v.stat().st_mtime_ns, reverse=True)
            for old in candidates[CACHE_ROOTS:]:
                old.unlink(missing_ok=True)
    except (OSError, ValueError, MemoryError):
        pass


def scan(root, opt, *, exts=IMAGE_EXTS, legacy=False, inspect_images=True, progress=None, cancelled=None, prior_cache=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("Dataset folder not found.")
    trigger = "" if legacy else resolve_trigger(root, opt)
    rows, extras, problems = inventory(root, opt["recursive"], set(exts))
    groups, by_path = defaultdict(list), {r["path"]: r for r in rows}
    index = defaultdict(list)
    basename = defaultdict(list)
    findings_by_path = defaultdict(list)
    skipped = []
    cache = load_cache(root, opt) if not legacy else {}
    if prior_cache is not None and not opt["force"]:
        cache = {**cache, **prior_cache}
    next_cache = {}
    stats = Counter()
    tag_counts, formats, orientations, sizes = Counter(), Counter(), Counter(), Counter()
    tag_buckets, token_buckets, aspect_buckets = Counter(), Counter(), Counter()
    exact = estimate = hits = 0
    complete = True
    def add(code, path, detail=""):
        if legacy:
            sev = ("error" if code in {"failed_reads", "ambiguous_pair", "case_collision", "unreadable", "unsafe_path", "staged_pairs"} or
                   (code in {"missing_captions", "empty_captions"} and opt["profile"] == "final") else "warning")
            if code in {"no_images", "noncanonical_tags", "empty_entries", "special_blocks", "caption_structure", "unsupported", "missing_trigger", "trigger_position"}:
                return
            if code == "missing_captions" and opt["profile"] != "final":
                return
            if code == "staged_pairs":
                code = "temp_files"
        else:
            letter = RULES[code][2][{"raw": 0, "wip": 1, "final": 2}[opt["profile"]]]
            if letter == "-":
                return
            sev = {"E": "error", "W": "warning", "I": "info"}[letter]
        item = {"path": path, "detail": detail}
        groups[(code, sev)].append(item)
        findings_by_path[path].append({"code": code, "severity": sev, "detail": detail})
    for r in rows:
        index[str(Path(r["path"]).with_suffix("")).replace("\\", "/").casefold()].append(r)
        stats["total_images" if r["kind"] == "image" else "total_txt"] += 1
        stats["bytes"] += r["stamp"][0]
        if r["kind"] == "image":
            basename[Path(r["path"]).stem.casefold()].append(r["path"])
    for bucket in index.values():
        images = [r for r in bucket if r["kind"] == "image"]
        captions = [r for r in bucket if r["kind"] == "caption"]
        if len(images) > 1 or len(captions) > 1:
            for r in bucket:
                add("ambiguous_pair", r["path"], "Multiple files share one pairing key")
            if len({r["path"].casefold() for r in bucket}) != len(bucket):
                for r in bucket:
                    add("case_collision", r["path"], "Case-insensitive filename conflict")
        elif images and captions:
            images[0]["pair"], captions[0]["pair"] = captions[0]["path"], images[0]["path"]
            stats["valid_pairs"] += 1
        elif images:
            stats["missing_txt"] += 1
            add("missing_captions", images[0]["path"], "No sidecar")
        else:
            stats["orphan_txt"] += 1
            add("orphan_txt", captions[0]["path"], "No paired image")
    for paths in basename.values():
        if len({str(Path(p).parent).casefold() for p in paths}) > 1:
            stats["duplicate_stems"] += 1
            for p in paths:
                add("duplicate_stems", p, "Basename reused in another folder")
    for code, path, detail in extras + problems:
        if code == "staged_runtime":
            if legacy:
                add("staged_pairs", path, detail)
        else:
            add(code, path, detail)
    stats["temp_files"] = sum(code == "staged_pairs" or (legacy and code == "staged_runtime") for code, _, _ in extras)
    stats["bak_files"] = sum(code == "bak_files" for code, _, _ in extras)
    if not stats["total_images"]:
        add("no_images", ".", "No supported images in selected scope")
    if problems:
        complete = False
    tokenizer = try_get_clip_tokenizer() if opt["profile"] != "raw" and opt["token_mode"] == "exact" else None
    if opt["profile"] != "raw" and opt["token_mode"] == "exact" and tokenizer is None:
        skipped.append("Exact tokenizer unavailable; estimated counts used.")
    key_opts = {k: v for k, v in opt.items() if k not in {"cache", "force", "recursive", "trigger", "trigger_mode"}}
    for i, r in enumerate(rows):
        if cancelled and cancelled():
            complete = False
            break
        p = r["path"]
        if progress:
            progress(i, len(rows), p, hits)
        if r["kind"] == "image" and not inspect_images:
            continue
        key = json.dumps([r["stamp"], key_opts, trigger, tokenizer is not None], sort_keys=True)
        old = cache.get(p)
        try:
            target = safe_path(root, p)
            if valid_cache_entry(old, key):
                data, found = old["data"], old["findings"]
                hits += 1
            elif r["kind"] == "caption":
                data, found = caption_analysis(target, trigger, opt, tokenizer)
            else:
                data, found = image_analysis(target, opt)
            if file_stamp(target) != r["stamp"]:
                complete = False
                found = [("unreadable", "File changed during inspection")]
                data = {}
            elif not any(code in {"failed_reads", "unreadable", "skipped_verification"} for code, _ in found) and not (opt["token_mode"] == "exact" and data.get("token_mode") == "estimate" and tokenizer is not None):
                next_cache[p] = {"key": key, "data": data, "findings": found}
        except (OSError, ValueError) as e:
            data, found = {}, [("unreadable", str(e))]
        r.update(data)
        if r["kind"] == "caption":
            if data.get("tags"):
                stats["nonempty_captions"] += 1
                if r.get("pair"):
                    stats["nonempty_pairs"] += 1
                stats["tags"] += len(data["tags"])
                tag_counts.update(set(to_caption_tag(t).lower() if t != trigger else t for t in data["tags"]))
                n = len(data["tags"])
                tag_buckets["1–10" if n <= 10 else "11–25" if n <= 25 else "26–50" if n <= 50 else "51+"] += 1
            if data.get("tokens") is not None:
                n = data["tokens"]
                token_buckets["0–38" if n <= 38 else "39–77" if n <= 77 else "78–154" if n <= 154 else "155+"] += 1
            if data.get("token_mode") == "exact":
                exact += 1
            elif data.get("token_mode") == "estimate":
                estimate += 1
        elif data.get("width"):
            w, h = data["width"], data["height"]
            stats["dimension_count"] += 1
            stats["pixels"] += w*h
            formats[data["format"]] += 1
            orientations["Square" if w == h else "Portrait" if h > w else "Landscape"] += 1
            ratio = max(w,h) / max(1,min(w,h))
            aspect_buckets["1:1" if ratio == 1 else "1–2:1" if ratio <= 2 else "2–3:1" if ratio <= 3 else ">3:1"] += 1
            short = min(w,h)
            sizes["<512" if short < 512 else "512–767" if short < 768 else "768–1023" if short < 1024 else "1024+"] += 1
        for code, detail in found:
            add(code, p, detail)
            if code in {"unreadable", "failed_reads", "skipped_verification"}:
                complete = False
            if code == "empty_captions":
                stats["empty_txt"] += 1
            if code == "token_limit":
                stats["token_warnings"] += 1
    cache_target = cache_path(root).resolve() if opt["cache"] and not legacy else None
    if cache_target and root not in cache_target.parents and not (cancelled and cancelled()):
        store_cache(root, next_cache)
    if cancelled and cancelled():
        complete = False
    # Re-enumerate to detect additions/removals, including file modifications.
    after, after_extras, after_problems = inventory(root, opt["recursive"], set(exts))
    snapshot = [(r["path"], r["stamp"]) for r in rows]
    stale = snapshot != [(r["path"], r["stamp"]) for r in after] or extras != after_extras or problems != after_problems or (not legacy and trigger != resolve_trigger(root, opt))
    complete = complete and not stale
    errors, warns, info = [], [], []
    for (code, sev), items in groups.items():
        title, category, _ = RULES.get(code, ("Files remain in staging", "Cleanliness", "EEE"))
        group = {"code": code, "severity": sev, "category": category, "message": f"{len(items)} · {title}", "count": len(items), "items": items}
        {"error": errors, "warning": warns, "info": info}[sev].append(group)
    for r in rows:
        r["issues"] = findings_by_path[r["path"]]
    for p, issues in findings_by_path.items():
        if p not in by_path:
            rows.append({"path": p, "kind": "other", "issues": issues})
    for key in ("total_images","total_txt","valid_pairs","missing_txt","orphan_txt","empty_txt","temp_files","bak_files","duplicate_stems","token_warnings","bytes","nonempty_captions","nonempty_pairs","dimension_count","pixels","tags"):
        stats.setdefault(key, 0)
    if opt["depth"] == "quick" and inspect_images:
        skipped.append("Full image decode and pixel checks not requested.")
    if opt["token_mode"] == "exact" and estimate and tokenizer is not None:
        skipped.append("Exact counting failed for some captions; estimates used.")
    summary = dict(stats)
    summary.update(unique_tags=len(tag_counts), errors=sum(g["count"] for g in errors), warnings=sum(g["count"] for g in warns), information=sum(g["count"] for g in info))
    return dict(ok=not errors and complete, summary=summary, errors=errors, warnings=warns, info=info, records=rows,
                complete=complete, stale=stale, profile=opt["profile"], depth=opt["depth"], options=opt, trigger=trigger,
                skipped=skipped, exact_count=exact, estimated_count=estimate, cache_hits=hits,
                statistics=dict(tags=tag_counts.most_common(100), formats=dict(formats), orientations=dict(orientations), resolutions=dict(sizes),
                                aspect_ratios=dict(aspect_buckets), tag_counts=dict(tag_buckets), token_counts=dict(token_buckets)),
                snapshot=snapshot, extra_snapshot=extras, problem_snapshot=problems, _cache_entries=next_cache if not legacy else {})
