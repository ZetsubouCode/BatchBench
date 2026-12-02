from typing import List, Optional, Tuple
from dataclasses import dataclass
from io import BytesIO
import base64
import math
import os
import tempfile
from threading import Lock
from pathlib import Path
import re
from PIL import Image

from utils.io import readable_path, ensure_out_dir
from utils.merge_groups_core import merge_many
from services.webtoon_virtual import Chapter
from utils.tool_result import build_tool_result
from utils.parse import parse_bool

Color = Tuple[int, int, int]
DEFAULT_STRIPE_COLORS: List[Color] = [(255, 255, 255)]


def _natural_key(name: str):
    parts = []
    for token in re.findall(r"\d+|\D+", name):
        if token.isdigit():
            parts.append((0, int(token)))
        else:
            parts.append((1, token.lower()))
    return parts


def _created_ts(path: Path) -> float:
    stat = path.stat()
    return float(getattr(stat, "st_birthtime", stat.st_ctime))


def _sort_paths(paths: List[Path], sort_by: str, sort_dir: str) -> List[Path]:
    sort_by = sort_by if sort_by in ("name", "ctime") else "name"
    sort_dir = sort_dir if sort_dir in ("asc", "desc") else "asc"
    if sort_by == "ctime":
        multiplier = -1.0 if sort_dir == "desc" else 1.0
        return sorted(paths, key=lambda p: (_created_ts(p) * multiplier, _natural_key(p.name)))
    return sorted(paths, key=lambda p: _natural_key(p.name), reverse=(sort_dir == "desc"))


def _list_images(folder: Path, glob_pat: str, exts: List[str], sort_by: str, sort_dir: str) -> List[Path]:
    extset = {(e if e.startswith(".") else f".{e}").lower().strip() for e in exts if e.strip()}
    return _sort_paths([p for p in folder.glob(glob_pat) if p.is_file() and not p.is_symlink() and p.suffix.lower() in extset], sort_by, sort_dir)


def _fill_small_gaps(rows: List[bool], max_gap: int) -> List[bool]:
    if max_gap <= 0:
        return rows
    out = rows[:]
    i = 0
    n = len(rows)
    while i < n:
        if out[i]:
            i += 1
            continue
        start = i
        while i < n and not out[i]:
            i += 1
        end = i - 1
        if start > 0 and i < n and (end - start + 1) <= max_gap:
            for k in range(start, end + 1):
                out[k] = True
    return out


def _parse_stripe_colors(raw: str) -> Tuple[List[Color], List[str]]:
    colors: List[Color] = []
    invalid: List[str] = []
    seen = set()
    for token in re.split(r"[\s,;]+", str(raw or "")):
        value = token.strip()
        if not value:
            continue
        if value.startswith("#"):
            value = value[1:]
        if len(value) == 3 and re.fullmatch(r"[0-9a-fA-F]{3}", value):
            value = "".join(ch * 2 for ch in value)
        if not re.fullmatch(r"[0-9a-fA-F]{6}", value):
            invalid.append(token.strip())
            continue
        color = (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
        if color not in seen:
            seen.add(color)
            colors.append(color)
    return colors or DEFAULT_STRIPE_COLORS[:], invalid


def _format_stripe_colors(colors: List[Color]) -> str:
    return ", ".join(f"#{r:02X}{g:02X}{b:02X}" for r, g, b in colors)


def _matching_rows(
    img: Image.Image,
    threshold: int,
    min_height: int,
    ratio: float,
    max_gap: int,
    stripe_colors: Optional[List[Color]] = None,
) -> List[Tuple[int, int]]:
    import numpy as np

    # Bound temporary RGB/mask allocations while preserving exact source-pixel rules.
    h = img.height
    if not img.width or not h:
        return []
    tolerance = 255 - max(0, min(255, int(threshold)))
    colors = [np.asarray(color, dtype=np.int16) for color in stripe_colors or DEFAULT_STRIPE_COLORS]
    rows = []
    block_height = max(1, min(512, 1_000_000 // img.width))
    for top in range(0, h, block_height):
        with img.crop((0, top, img.width, min(h, top + block_height))) as block:
            rgb = np.asarray(block.convert("RGB"), dtype=np.int16)
        matches = np.zeros(rgb.shape[:2], dtype=bool)
        for target in colors:
            matches |= (np.abs(rgb - target).max(axis=2) <= tolerance)
        rows.extend((matches.mean(axis=1) >= ratio).tolist())
    return rows


def _stripes_from_rows(rows, min_height, max_gap):
    rows = _fill_small_gaps(rows, max_gap)
    h = len(rows)
    stripes: List[Tuple[int, int]] = []
    y = 0
    while y < h:
        if not rows[y]:
            y += 1
            continue
        start = y
        while y < h and rows[y]:
            y += 1
        end = y - 1
        if (end - start + 1) >= min_height:
            stripes.append((start, end))
    return stripes


def _find_stripes(img, threshold, min_height, ratio, max_gap, stripe_colors=None):
    return _stripes_from_rows(_matching_rows(img, threshold, min_height, ratio, max_gap, stripe_colors), min_height, max_gap)


def _segments_from_stripes(img_height: int, stripes: List[Tuple[int, int]], min_panel: int):
    segments: List[Tuple[int, int]] = []
    last = 0
    for start, end in stripes:
        if start - last >= min_panel:
            segments.append((last, start))
        last = end + 1
    if img_height - last >= min_panel:
        segments.append((last, img_height))
    return segments


def _chapter_dirs(folder: Path, sort_by: str, sort_dir: str, output: Optional[Path] = None) -> List[Path]:
    pat = re.compile(r"^(?:chapter\s*)?\d+", re.IGNORECASE)
    subs = [d for d in folder.iterdir() if d.is_dir() and not d.is_symlink()
            and not re.search(r'_panels(?:_v\d+)?
            and (output is None or d.resolve() != output)]
    numbered = [d for d in subs if pat.match(d.name)]
    return _sort_paths(numbered or subs, sort_by, sort_dir)


def _targets(folder: Path, glob_pat: str, exts: List[str], sort_by: str, sort_dir: str, output: Optional[Path] = None) -> List[Tuple[Path, List[Path]]]:
    targets: List[Tuple[Path, List[Path]]] = []
    here = _list_images(folder, glob_pat, exts, sort_by, sort_dir)
    if here:
        targets.append((folder, here))
    for sub in _chapter_dirs(folder, sort_by, sort_dir, output):
        imgs = _list_images(sub, glob_pat, exts, sort_by, sort_dir)
        if imgs:
            targets.append((sub, imgs))
    return targets


# Serialize expensive detection/write operations (including Workflow calls).
_SPLIT_LOCK = Lock()
DEFAULT_EXTS = [".png", ".jpg", ".jpeg", ".webp"]


@dataclass
class SplitOptions:
    folder: Path
    output: Optional[Path]
    glob: str
    exts: List[str]
    sort_by: str
    sort_dir: str
    resize: str
    threshold: int
    colors: List[Color]
    ratio: float
    min_stripe: int
    max_gap: int
    min_panel: int
    save_strip: bool
    overwrite: bool


def _number(form, key, default, minimum, maximum=None, cast=int):
    raw = form.get(key)
    try:
        value = cast(default if raw is None or str(raw).strip() == "" else raw)
        if cast is int and isinstance(raw, float) and raw != value:
            raise ValueError("Expected an integer")
        finite = math.isfinite(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"Invalid value for {key}.") from None
    if not finite or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{key} must be at least {minimum}" + (f" and at most {maximum}." if maximum is not None else "."))
    return value


def _options(form):
    source = str(form.get("wt_folder") or "").strip()
    if not source:
        raise ValueError("Source folder is required.")
    folder = readable_path(source).resolve()
    if not folder.is_dir():
        raise ValueError("Source folder not found.")
    if folder.name.lower() == "_panels":
        raise ValueError("Select original pages, not a generated _panels folder.")
    output_raw = str(form.get("wt_out_dir") or "").strip()
    output = readable_path(output_raw).resolve() if output_raw else None
    if output is not None:
        if output == folder or output in folder.parents:
            raise ValueError("Custom output must not be the source folder or its parent.")
        if output.exists() and not output.is_dir():
            raise ValueError("Output destination is not a folder.")
    glob = str(form.get("wt_glob") or "*.*").strip() or "*.*"
    if "/" in glob or "\\" in glob or glob in (".", ".."):
        raise ValueError("Filename filter must match filenames only, not paths.")
    exts = []
    for item in str(form.get("wt_exts") or ",".join(DEFAULT_EXTS)).split(","):
        ext = item.strip().lower().lstrip(".")
        if not ext:
            continue
        if not re.fullmatch(r"[a-z0-9]+", ext):
            raise ValueError(f"Invalid image extension: {item}")
        if "." + ext not in exts:
            exts.append("." + ext)
    if not exts:
        raise ValueError("Select at least one image format.")
    colors, invalid = _parse_stripe_colors(form.get("wt_stripe_colors", "#FFFFFF"))
    if invalid:
        raise ValueError("Invalid separator color(s): " + ", ".join(invalid))
    sort_by = str(form.get("wt_sort_by") or "name").lower()
    sort_dir = str(form.get("wt_sort_dir") or "asc").lower()
    resize = str(form.get("wt_resize") or "match-width")
    return SplitOptions(folder, output, glob, exts,
                        sort_by if sort_by in ("name", "ctime") else "name",
                        sort_dir if sort_dir in ("asc", "desc") else "asc",
                        resize if resize in ("match-width", "none") else "match-width",
                        _number(form, "wt_white_threshold", 245, 0, 255),
                        colors, _number(form, "wt_row_ratio", 98, 0, 100, float) / 100,
                        _number(form, "wt_min_stripe", 12, 1),
                        _number(form, "wt_max_gap", 2, 0),
                        _number(form, "wt_min_panel", 128, 1),
                        parse_bool(form.get("wt_save_strip")), parse_bool(form.get("wt_overwrite")))


def _output_for(opts, chapter):
    return opts.output / chapter.name if opts.output else chapter / "_panels"


def _discover(opts, allowed=lambda p: True):
    if not allowed(opts.folder) or (opts.output is not None and not allowed(opts.output)):
        raise ValueError("Source or destination is outside allowed roots.")
    targets = _targets(opts.folder, opts.glob, opts.exts, opts.sort_by, opts.sort_dir, opts.output)
    if not targets:
        raise ValueError(f"No images found for {opts.glob} ({', '.join(opts.exts)}).")
    source_files = {p.resolve() for _, pages in targets for p in pages}
    destinations = set()
    for chapter, pages in targets:
        out = _output_for(opts, chapter)
        resolved = out.resolve()
        if out.is_symlink() or resolved != out.absolute():
            raise ValueError(f"Output cannot use a symbolic link: {out}")
        if resolved in destinations:
            raise ValueError(f"Chapter output folders collide: {out}")
        destinations.add(resolved)
        if any(resolved == p.parent or resolved in p.parents for p in source_files):
            raise ValueError(f"Output would overlap original pages: {out}")
        if not allowed(chapter) or not allowed(out) or any(not allowed(p) for p in pages):
            raise ValueError("A chapter or output is outside allowed roots.")
        if out.exists() and not out.is_dir():
            raise ValueError(f"Output is not a folder: {out}")
    return targets


def _chapter_info(opts, chapter, pages):
    return {
        "id": chapter.relative_to(opts.folder).as_posix(),
        "name": chapter.name,
        "pages": len(pages),
        "first_page": pages[0].name,
        "last_page": pages[-1].name,
        "output": str(_output_for(opts, chapter)),
    }


def inspect_source(form, allowed=lambda p: True):
    opts = _options(form)
    targets = _discover(opts, allowed)
    return {"chapters": [_chapter_info(opts, chapter, pages) for chapter, pages in targets],
            "pages": sum(len(pages) for _, pages in targets),
            "source": str(opts.folder)}


def _analyze(merged, opts, progress=lambda n,total: None):
    if hasattr(merged, 'pages'):
        rows = []
        for i,p in enumerate(merged.pages,1):
            with merged.page(p) as im:
                rows.extend(_matching_rows(im, opts.threshold, opts.min_stripe, opts.ratio, opts.max_gap, opts.colors))
            progress(i,len(merged.pages))
        stripes = _stripes_from_rows(rows,opts.min_stripe,opts.max_gap)
    else:
        stripes = _find_stripes(merged, opts.threshold, opts.min_stripe, opts.ratio, opts.max_gap, opts.colors)
    candidates = _segments_from_stripes(merged.height, stripes, 1)
    segments = [s for s in candidates if s[1] - s[0] >= opts.min_panel]
    discarded = [s for s in candidates if s[1] - s[0] < opts.min_panel]
    return stripes, segments, discarded


def _outputs(opts, chapter, segments):
    out = _output_for(opts, chapter)
    pad = max(3, len(str(len(segments))))
    if opts.save_strip:
        yield out / f"{chapter.name}_strip.png", None
    for idx, segment in enumerate(segments, start=1):
        yield out / f"{chapter.name}_{idx:0{pad}d}.png", segment


def _exists(path):
    return path.exists() or path.is_symlink()


def _thumbnail(merged):
    # Downsample only for display, never for detection. Bound payload size.
    if hasattr(merged, 'pages'):
        return merged.thumbnail()
    scale = min(1, 480 / merged.width, 12000 / merged.height)
    size = (max(1, round(merged.width * scale)), max(1, round(merged.height * scale)))
    with merged.resize(size, Image.Resampling.LANCZOS) as thumb:
        with BytesIO() as buffer:
            thumb.save(buffer, format="JPEG", quality=82)
            return base64.b64encode(buffer.getvalue()).decode("ascii")


def preview_chapter(form, allowed=lambda p: True):
    opts = _options(form)
    targets = _discover(opts, allowed)
    selected = str(form.get("wt_chapter") or targets[0][0].relative_to(opts.folder).as_posix())
    target = next(((chapter, pages) for chapter, pages in targets
                   if chapter.relative_to(opts.folder).as_posix() == selected), None)
    if target is None:
        raise ValueError("Selected chapter is no longer available. Inspect source again.")
    chapter, pages = target
    if not _SPLIT_LOCK.acquire(blocking=False):
        raise ValueError("Another Webtoon Splitter operation is running.")
    try:
        with Chapter(pages, opts.resize, allowed) as merged:
            stripes, segments, discarded = _analyze(merged, opts)
            outputs = list(_outputs(opts, chapter, segments))
            return {
                **_chapter_info(opts, chapter, pages),
                "width": merged.width, "height": merged.height,
                "thumbnail": _thumbnail(merged),
                "stripes": stripes, "segments": segments, "discarded": discarded,
                "panel_count": len(segments), "separator_count": len(stripes),
                "discarded_count": len(discarded),
                "conflicts": sum(_exists(path) for path, _ in outputs),
                "output_examples": [path.name for path, _ in outputs[:4]],
            }
    finally:
        _SPLIT_LOCK.release()


def _save_png(image, path, overwrite):
    # Stage in the destination directory. Never leave a partial PNG or
    # overwrite a racing file in skip mode. Do not follow output symlinks.
    if path.is_symlink():
        raise ValueError(f"Output is a symbolic link: {path.name}")
    if not overwrite and _exists(path):
        return False
    fd, temp_name = tempfile.mkstemp(prefix=".wt-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        image.save(temp, format="PNG")
        with Image.open(temp) as check:
            check.verify()
        if overwrite:
            os.replace(temp, path)
        else:
            try:
                if os.name == "nt":
                    os.rename(temp, path)
                else:
                    os.link(temp, path)
            except FileExistsError:
                return False
        return True
    finally:
        temp.unlink(missing_ok=True)


def handle(form, ctx):
    lines, issues = [], []
    counts = dict(scanned=0, changed=0, created=0, skipped=0, conflicts=0, warnings=0, errors=0)
    outputs = []
    dry_run = parse_bool(form.get("wt_dry_run"))
    scope = "Webtoon preview" if dry_run else "Webtoon split"
    allowed = (ctx or {}).get("webtoon_allowed_path") or (lambda p: True)

    def done(ok, error=""):
        state = "completed" if ok else ("partial" if counts["changed"] else "failed")
        return build_tool_result("webtoon", lines, ok=ok, error=error, scope=scope,
                                 state=state, output_path=outputs[0] if len(outputs) == 1 else "",
                                 artifacts={"output_folders": outputs}, issues=issues[:100], **counts)
    try:
        opts = _options(form)
        targets = _discover(opts, allowed)
    except (ValueError, OSError, RuntimeError) as exc:
        lines.append(str(exc))
        return done(False, str(exc))
    if not _SPLIT_LOCK.acquire(blocking=False):
        return done(False, "Another Webtoon Splitter operation is running.")
    try:
        lines.extend([f"Root: {opts.folder} | Chapters detected: {len(targets)}",
                      f"Order: {opts.sort_by} {opts.sort_dir}",
                      f"Separator colors: {_format_stripe_colors(opts.colors)}"])
        for i, (chapter, pages) in enumerate(targets, 1):
            counts["scanned"] += len(pages)
            target_out = _output_for(opts, chapter)
            lines.append(f"[{i}/{len(targets)}] {chapter.name}: {len(pages)} page(s) -> {target_out}")
            try:
                with Chapter(pages, opts.resize, allowed) as merged:
                    stripes, segments, discarded = _analyze(merged, opts)
                    lines.append(f"  Merged size: {merged.width}x{merged.height}px")
                    lines.append(f"  Stripes found: {len(stripes)} | Planned slices: {len(segments)} | Short segments discarded: {len(discarded)}")
                    if discarded or not segments:
                        counts["warnings"] += 1
                        issues.append(f"{chapter.name}: {len(discarded)} short segment(s) discarded; {len(segments)} panels planned.")
                    if dry_run:
                        for idx, (top, bottom) in enumerate(stripes, 1):
                            lines.append(f"  Stripe {idx}: y={top}..{bottom}")
                    for path, segment in _outputs(opts, chapter, segments):
                        if target_out.is_dir() and any(p.stem.casefold()==path.stem.casefold() and p.suffix.lower()=='.txt' for p in target_out.iterdir()):
                            counts['conflicts'] += 1
                            counts['skipped'] += 1
                            lines.append(f"  Skip (captioned output): {path.name}")
                            continue
                        existed = _exists(path)
                        if existed:
                            counts["conflicts"] += 1
                        if existed and not opts.overwrite:
                            counts["skipped"] += 1
                            lines.append(f"  Skip (exists): {path.name}")
                            continue
                        if dry_run:
                            lines.append(f"  Would write: {path.name}")
                            continue
                        try:
                            if target_out.resolve() != target_out.absolute() or not allowed(target_out) or not allowed(path):
                                raise ValueError("Output path changed or is outside allowed roots.")
                            ensure_out_dir(target_out)
                            if segment is None:
                                with merged.crop((0,0,merged.width,merged.height)) as strip:
                                    saved = _save_png(strip, path, opts.overwrite)
                            else:
                                with merged.crop((0, segment[0], merged.width, segment[1])) as piece:
                                    saved = _save_png(piece, path, opts.overwrite)
                            if saved:
                                counts["changed"] += 1
                                counts["created"] += int(not existed)
                                lines.append(f"  Saved: {path.name}")
                            else:
                                counts["skipped"] += 1
                                counts["conflicts"] += int(not existed)
                                lines.append(f"  Skip (exists): {path.name}")
                        except Exception as exc:
                            counts["errors"] += 1
                            issue = f"{path.name}: {exc}"
                            issues.append(issue)
                            lines.append(f"  [ERROR] {issue}")
                if not dry_run and target_out.is_dir():
                    outputs.append(str(target_out))
            except Exception as exc:
                counts["errors"] += 1
                issue = f"{chapter.name}: {exc}"
                issues.append(issue)
                lines.append(f"[ERROR] {issue}")
        if dry_run:
            lines.append("Dry run finished: no files were saved.")
        return done(counts["errors"] == 0, "" if not counts["errors"] else f"{counts['errors']} webtoon split operation(s) failed.")
    finally:
        _SPLIT_LOCK.release()
, d.name, re.I)
            and d.name.lower() not in {'database', '_temp', '_quarantine', '_recovery'}
            and (output is None or d.resolve() != output)]
    numbered = [d for d in subs if pat.match(d.name)]
    return _sort_paths(numbered or subs, sort_by, sort_dir)


def _targets(folder: Path, glob_pat: str, exts: List[str], sort_by: str, sort_dir: str, output: Optional[Path] = None) -> List[Tuple[Path, List[Path]]]:
    targets: List[Tuple[Path, List[Path]]] = []
    here = _list_images(folder, glob_pat, exts, sort_by, sort_dir)
    if here:
        targets.append((folder, here))
    for sub in _chapter_dirs(folder, sort_by, sort_dir, output):
        imgs = _list_images(sub, glob_pat, exts, sort_by, sort_dir)
        if imgs:
            targets.append((sub, imgs))
    return targets


# Serialize expensive detection/write operations (including Workflow calls).
_SPLIT_LOCK = Lock()
DEFAULT_EXTS = [".png", ".jpg", ".jpeg", ".webp"]


@dataclass
class SplitOptions:
    folder: Path
    output: Optional[Path]
    glob: str
    exts: List[str]
    sort_by: str
    sort_dir: str
    resize: str
    threshold: int
    colors: List[Color]
    ratio: float
    min_stripe: int
    max_gap: int
    min_panel: int
    save_strip: bool
    overwrite: bool


def _number(form, key, default, minimum, maximum=None, cast=int):
    raw = form.get(key)
    try:
        value = cast(default if raw is None or str(raw).strip() == "" else raw)
        if cast is int and isinstance(raw, float) and raw != value:
            raise ValueError("Expected an integer")
        finite = math.isfinite(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"Invalid value for {key}.") from None
    if not finite or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{key} must be at least {minimum}" + (f" and at most {maximum}." if maximum is not None else "."))
    return value


def _options(form):
    source = str(form.get("wt_folder") or "").strip()
    if not source:
        raise ValueError("Source folder is required.")
    folder = readable_path(source).resolve()
    if not folder.is_dir():
        raise ValueError("Source folder not found.")
    if folder.name.lower() == "_panels":
        raise ValueError("Select original pages, not a generated _panels folder.")
    output_raw = str(form.get("wt_out_dir") or "").strip()
    output = readable_path(output_raw).resolve() if output_raw else None
    if output is not None:
        if output == folder or output in folder.parents:
            raise ValueError("Custom output must not be the source folder or its parent.")
        if output.exists() and not output.is_dir():
            raise ValueError("Output destination is not a folder.")
    glob = str(form.get("wt_glob") or "*.*").strip() or "*.*"
    if "/" in glob or "\\" in glob or glob in (".", ".."):
        raise ValueError("Filename filter must match filenames only, not paths.")
    exts = []
    for item in str(form.get("wt_exts") or ",".join(DEFAULT_EXTS)).split(","):
        ext = item.strip().lower().lstrip(".")
        if not ext:
            continue
        if not re.fullmatch(r"[a-z0-9]+", ext):
            raise ValueError(f"Invalid image extension: {item}")
        if "." + ext not in exts:
            exts.append("." + ext)
    if not exts:
        raise ValueError("Select at least one image format.")
    colors, invalid = _parse_stripe_colors(form.get("wt_stripe_colors", "#FFFFFF"))
    if invalid:
        raise ValueError("Invalid separator color(s): " + ", ".join(invalid))
    sort_by = str(form.get("wt_sort_by") or "name").lower()
    sort_dir = str(form.get("wt_sort_dir") or "asc").lower()
    resize = str(form.get("wt_resize") or "match-width")
    return SplitOptions(folder, output, glob, exts,
                        sort_by if sort_by in ("name", "ctime") else "name",
                        sort_dir if sort_dir in ("asc", "desc") else "asc",
                        resize if resize in ("match-width", "none") else "match-width",
                        _number(form, "wt_white_threshold", 245, 0, 255),
                        colors, _number(form, "wt_row_ratio", 98, 0, 100, float) / 100,
                        _number(form, "wt_min_stripe", 12, 1),
                        _number(form, "wt_max_gap", 2, 0),
                        _number(form, "wt_min_panel", 128, 1),
                        parse_bool(form.get("wt_save_strip")), parse_bool(form.get("wt_overwrite")))


def _output_for(opts, chapter):
    return opts.output / chapter.name if opts.output else chapter / "_panels"


def _discover(opts, allowed=lambda p: True):
    if not allowed(opts.folder) or (opts.output is not None and not allowed(opts.output)):
        raise ValueError("Source or destination is outside allowed roots.")
    targets = _targets(opts.folder, opts.glob, opts.exts, opts.sort_by, opts.sort_dir, opts.output)
    if not targets:
        raise ValueError(f"No images found for {opts.glob} ({', '.join(opts.exts)}).")
    source_files = {p.resolve() for _, pages in targets for p in pages}
    destinations = set()
    for chapter, pages in targets:
        out = _output_for(opts, chapter)
        resolved = out.resolve()
        if out.is_symlink() or resolved != out.absolute():
            raise ValueError(f"Output cannot use a symbolic link: {out}")
        if resolved in destinations:
            raise ValueError(f"Chapter output folders collide: {out}")
        destinations.add(resolved)
        if any(resolved == p.parent or resolved in p.parents for p in source_files):
            raise ValueError(f"Output would overlap original pages: {out}")
        if not allowed(chapter) or not allowed(out) or any(not allowed(p) for p in pages):
            raise ValueError("A chapter or output is outside allowed roots.")
        if out.exists() and not out.is_dir():
            raise ValueError(f"Output is not a folder: {out}")
    return targets


def _chapter_info(opts, chapter, pages):
    return {
        "id": chapter.relative_to(opts.folder).as_posix(),
        "name": chapter.name,
        "pages": len(pages),
        "first_page": pages[0].name,
        "last_page": pages[-1].name,
        "output": str(_output_for(opts, chapter)),
    }


def inspect_source(form, allowed=lambda p: True):
    opts = _options(form)
    targets = _discover(opts, allowed)
    return {"chapters": [_chapter_info(opts, chapter, pages) for chapter, pages in targets],
            "pages": sum(len(pages) for _, pages in targets),
            "source": str(opts.folder)}


def _analyze(merged, opts):
    stripes = _find_stripes(merged, opts.threshold, opts.min_stripe, opts.ratio, opts.max_gap, opts.colors)
    candidates = _segments_from_stripes(merged.height, stripes, 1)
    segments = [s for s in candidates if s[1] - s[0] >= opts.min_panel]
    discarded = [s for s in candidates if s[1] - s[0] < opts.min_panel]
    return stripes, segments, discarded


def _outputs(opts, chapter, segments):
    out = _output_for(opts, chapter)
    pad = max(3, len(str(len(segments))))
    if opts.save_strip:
        yield out / f"{chapter.name}_strip.png", None
    for idx, segment in enumerate(segments, start=1):
        yield out / f"{chapter.name}_{idx:0{pad}d}.png", segment


def _exists(path):
    return path.exists() or path.is_symlink()


def _thumbnail(merged):
    # Downsample only for display, never for detection. Bound payload size.
    scale = min(1, 480 / merged.width, 12000 / merged.height)
    size = (max(1, round(merged.width * scale)), max(1, round(merged.height * scale)))
    with merged.resize(size, Image.Resampling.LANCZOS) as thumb:
        with BytesIO() as buffer:
            thumb.save(buffer, format="JPEG", quality=82)
            return base64.b64encode(buffer.getvalue()).decode("ascii")


def preview_chapter(form, allowed=lambda p: True):
    opts = _options(form)
    targets = _discover(opts, allowed)
    selected = str(form.get("wt_chapter") or targets[0][0].relative_to(opts.folder).as_posix())
    target = next(((chapter, pages) for chapter, pages in targets
                   if chapter.relative_to(opts.folder).as_posix() == selected), None)
    if target is None:
        raise ValueError("Selected chapter is no longer available. Inspect source again.")
    chapter, pages = target
    if not _SPLIT_LOCK.acquire(blocking=False):
        raise ValueError("Another Webtoon Splitter operation is running.")
    try:
        with Chapter(pages, opts.resize, allowed) as merged:
            stripes, segments, discarded = _analyze(merged, opts)
            outputs = list(_outputs(opts, chapter, segments))
            return {
                **_chapter_info(opts, chapter, pages),
                "width": merged.width, "height": merged.height,
                "thumbnail": _thumbnail(merged),
                "stripes": stripes, "segments": segments, "discarded": discarded,
                "panel_count": len(segments), "separator_count": len(stripes),
                "discarded_count": len(discarded),
                "conflicts": sum(_exists(path) for path, _ in outputs),
                "output_examples": [path.name for path, _ in outputs[:4]],
            }
    finally:
        _SPLIT_LOCK.release()


def _save_png(image, path, overwrite):
    # Stage in the destination directory. Never leave a partial PNG or
    # overwrite a racing file in skip mode. Do not follow output symlinks.
    if path.is_symlink():
        raise ValueError(f"Output is a symbolic link: {path.name}")
    if not overwrite and _exists(path):
        return False
    fd, temp_name = tempfile.mkstemp(prefix=".wt-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        image.save(temp, format="PNG")
        with Image.open(temp) as check:
            check.verify()
        if overwrite:
            os.replace(temp, path)
        else:
            try:
                if os.name == "nt":
                    os.rename(temp, path)
                else:
                    os.link(temp, path)
            except FileExistsError:
                return False
        return True
    finally:
        temp.unlink(missing_ok=True)


def handle(form, ctx):
    lines, issues = [], []
    counts = dict(scanned=0, changed=0, created=0, skipped=0, conflicts=0, warnings=0, errors=0)
    outputs = []
    dry_run = parse_bool(form.get("wt_dry_run"))
    scope = "Webtoon preview" if dry_run else "Webtoon split"
    allowed = (ctx or {}).get("webtoon_allowed_path") or (lambda p: True)

    def done(ok, error=""):
        state = "completed" if ok else ("partial" if counts["changed"] else "failed")
        return build_tool_result("webtoon", lines, ok=ok, error=error, scope=scope,
                                 state=state, output_path=outputs[0] if len(outputs) == 1 else "",
                                 artifacts={"output_folders": outputs}, issues=issues[:100], **counts)
    try:
        opts = _options(form)
        targets = _discover(opts, allowed)
    except (ValueError, OSError, RuntimeError) as exc:
        lines.append(str(exc))
        return done(False, str(exc))
    if not _SPLIT_LOCK.acquire(blocking=False):
        return done(False, "Another Webtoon Splitter operation is running.")
    try:
        lines.extend([f"Root: {opts.folder} | Chapters detected: {len(targets)}",
                      f"Order: {opts.sort_by} {opts.sort_dir}",
                      f"Separator colors: {_format_stripe_colors(opts.colors)}"])
        for i, (chapter, pages) in enumerate(targets, 1):
            counts["scanned"] += len(pages)
            target_out = _output_for(opts, chapter)
            lines.append(f"[{i}/{len(targets)}] {chapter.name}: {len(pages)} page(s) -> {target_out}")
            try:
                with Chapter(pages, opts.resize, allowed) as merged:
                    stripes, segments, discarded = _analyze(merged, opts)
                    lines.append(f"  Merged size: {merged.width}x{merged.height}px")
                    lines.append(f"  Stripes found: {len(stripes)} | Planned slices: {len(segments)} | Short segments discarded: {len(discarded)}")
                    if discarded or not segments:
                        counts["warnings"] += 1
                        issues.append(f"{chapter.name}: {len(discarded)} short segment(s) discarded; {len(segments)} panels planned.")
                    if dry_run:
                        for idx, (top, bottom) in enumerate(stripes, 1):
                            lines.append(f"  Stripe {idx}: y={top}..{bottom}")
                    for path, segment in _outputs(opts, chapter, segments):
                        existed = _exists(path)
                        if existed:
                            counts["conflicts"] += 1
                        if existed and not opts.overwrite:
                            counts["skipped"] += 1
                            lines.append(f"  Skip (exists): {path.name}")
                            continue
                        if dry_run:
                            lines.append(f"  Would write: {path.name}")
                            continue
                        try:
                            if target_out.resolve() != target_out.absolute() or not allowed(target_out) or not allowed(path):
                                raise ValueError("Output path changed or is outside allowed roots.")
                            ensure_out_dir(target_out)
                            if segment is None:
                                saved = _save_png(merged, path, opts.overwrite)
                            else:
                                with merged.crop((0, segment[0], merged.width, segment[1])) as piece:
                                    saved = _save_png(piece, path, opts.overwrite)
                            if saved:
                                counts["changed"] += 1
                                counts["created"] += int(not existed)
                                lines.append(f"  Saved: {path.name}")
                            else:
                                counts["skipped"] += 1
                                counts["conflicts"] += int(not existed)
                                lines.append(f"  Skip (exists): {path.name}")
                        except Exception as exc:
                            counts["errors"] += 1
                            issue = f"{path.name}: {exc}"
                            issues.append(issue)
                            lines.append(f"  [ERROR] {issue}")
                if not dry_run and target_out.is_dir():
                    outputs.append(str(target_out))
            except Exception as exc:
                counts["errors"] += 1
                issue = f"{chapter.name}: {exc}"
                issues.append(issue)
                lines.append(f"[ERROR] {issue}")
        if dry_run:
            lines.append("Dry run finished: no files were saved.")
        return done(counts["errors"] == 0, "" if not counts["errors"] else f"{counts['errors']} webtoon split operation(s) failed.")
    finally:
        _SPLIT_LOCK.release()
