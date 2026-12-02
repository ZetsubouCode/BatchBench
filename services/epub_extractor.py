from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import posixpath
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from utils.io import readable_path
from utils.parse import parse_bool, parse_int
from utils.tool_result import build_tool_result


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
SVG_EXT = ".svg"
_EXTRACT_LOCK = threading.Lock()
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
XHTML_HREF_RE = re.compile(
    r"""(?:src|href|xlink:href)\s*=\s*["']([^"']+)["']""",
    re.IGNORECASE,
)


def _tag_name(elem: ET.Element) -> str:
    return str(elem.tag).rsplit("}", 1)[-1].lower()


def _clean_href(href: str) -> str:
    value = str(href or "").strip()
    if not value:
        return ""
    parts = urlsplit(value)
    if parts.scheme or parts.netloc:
        return ""
    return unquote(parts.path or value.split("#", 1)[0]).replace("\\", "/")


def _safe_zip_path(path: str) -> str:
    value = str(path or "").replace("\\", "/").strip("/")
    if not value:
        return ""
    normalized = posixpath.normpath(value)
    if normalized in {"", "."}:
        return ""
    if normalized.startswith("../") or normalized == ".." or posixpath.isabs(normalized):
        return ""
    return normalized


def _resolve_member(base_file: str, href: str) -> str:
    clean = _clean_href(href)
    if not clean:
        return ""
    if clean.startswith("/"):
        return _safe_zip_path(clean)
    base_dir = posixpath.dirname(base_file)
    return _safe_zip_path(posixpath.join(base_dir, clean))


def _allowed_ext(path: str, extract_svg: bool) -> bool:
    ext = Path(path).suffix.lower()
    return ext in IMAGE_EXTS or (extract_svg and ext == SVG_EXT)


def _dedupe(paths: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for path in paths:
        if not path or path in seen:
            continue
        seen.add(path)
        out.append(path)
    return out


def _sanitize_stem(stem: str) -> str:
    clean = UNSAFE_NAME_RE.sub("_", str(stem or "").strip())
    clean = clean.strip(" ._")
    return clean or "epub"


def _sanitize_filename(name: str) -> str:
    clean = UNSAFE_NAME_RE.sub("_", Path(name).name)
    clean = clean.strip(" ._")
    return clean or "image"


def _unique_path(out_dir: Path, filename: str, used_names: Set[str], overwrite: bool) -> Path:
    filename = _sanitize_filename(filename)
    stem = Path(filename).stem or "image"
    suffix = Path(filename).suffix
    candidate = filename
    idx = 1
    while candidate.lower() in used_names or ((out_dir / candidate).exists() and not overwrite):
        candidate = f"{stem}_{idx}{suffix}"
        idx += 1
    used_names.add(candidate.lower())
    return out_dir / candidate


def _zip_image_order(zf: zipfile.ZipFile, extract_svg: bool) -> List[str]:
    paths: List[str] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        member = _safe_zip_path(info.filename)
        if member and member == info.filename.replace("\\", "/") and _allowed_ext(member, extract_svg):
            paths.append(member)
    return _dedupe(paths)


def _read_xml(zf: zipfile.ZipFile, member: str) -> ET.Element:
    with zf.open(member) as fh:
        return ET.fromstring(fh.read())


def _find_rootfile_path(zf: zipfile.ZipFile) -> str:
    root = _read_xml(zf, "META-INF/container.xml")
    for elem in root.iter():
        if _tag_name(elem) == "rootfile":
            full_path = _safe_zip_path(elem.attrib.get("full-path", ""))
            if full_path:
                return full_path
    raise ValueError("OPF package path not found in META-INF/container.xml")


def _parse_manifest_and_spine(
    zf: zipfile.ZipFile,
    opf_path: str,
) -> Tuple[Dict[str, Dict[str, str]], List[str], Optional[str]]:
    opf_root = _read_xml(zf, opf_path)
    opf_dir = posixpath.dirname(opf_path)
    manifest: Dict[str, Dict[str, str]] = {}
    spine_ids: List[str] = []
    cover_id: Optional[str] = None

    for elem in opf_root.iter():
        name = _tag_name(elem)
        if name == "item":
            item_id = elem.attrib.get("id", "")
            href = elem.attrib.get("href", "")
            if not item_id or not href:
                continue
            full_path = _safe_zip_path(posixpath.join(opf_dir, _clean_href(href)))
            if not full_path:
                continue
            manifest[item_id] = {
                "path": full_path,
                "media_type": elem.attrib.get("media-type", ""),
                "properties": elem.attrib.get("properties", ""),
            }
            if "cover-image" in elem.attrib.get("properties", "").split():
                cover_id = item_id
        elif name == "itemref":
            idref = elem.attrib.get("idref", "")
            if idref:
                spine_ids.append(idref)
        elif name == "meta":
            if elem.attrib.get("name", "").lower() == "cover":
                content = elem.attrib.get("content", "")
                if content:
                    cover_id = content

    return manifest, spine_ids, cover_id


def _image_refs_from_xhtml(zf: zipfile.ZipFile, xhtml_path: str) -> List[str]:
    try:
        with zf.open(xhtml_path) as fh:
            raw = fh.read()
    except Exception:
        return []

    refs: List[str] = []
    try:
        root = ET.fromstring(raw)
        for elem in root.iter():
            if _tag_name(elem) not in {"img", "image"}:
                continue
            for attr in ("src", "href", XLINK_HREF):
                value = elem.attrib.get(attr)
                if value:
                    refs.append(value)
    except ET.ParseError:
        text = raw.decode("utf-8", errors="ignore")
        refs.extend(match.group(1) for match in XHTML_HREF_RE.finditer(text))
    return refs


def _reading_order(
    zf: zipfile.ZipFile,
    name_set: Set[str],
    *,
    extract_cover: bool,
    extract_svg: bool,
) -> Tuple[List[str], str, Optional[str]]:
    opf_path = _find_rootfile_path(zf)
    manifest, spine_ids, cover_id = _parse_manifest_and_spine(zf, opf_path)

    cover_path: Optional[str] = None
    if cover_id and cover_id in manifest:
        candidate = manifest[cover_id]["path"]
        if candidate in name_set and _allowed_ext(candidate, extract_svg):
            cover_path = candidate

    ordered: List[str] = []
    for idref in spine_ids:
        item = manifest.get(idref)
        if not item:
            continue
        xhtml_path = item["path"]
        if xhtml_path not in name_set:
            continue
        for href in _image_refs_from_xhtml(zf, xhtml_path):
            member = _resolve_member(xhtml_path, href)
            if member in name_set and _allowed_ext(member, extract_svg):
                ordered.append(member)

    ordered = _dedupe(ordered)
    if cover_path:
        if extract_cover:
            ordered = [cover_path] + [path for path in ordered if path != cover_path]
        else:
            ordered = [path for path in ordered if path != cover_path]

    if not ordered:
        raise ValueError("No images found through OPF spine")
    return ordered, "reading_order", cover_path


def _output_filename(member: str, index: int, rename_mode: str, start_number: int, pad: int) -> str:
    suffix = Path(member).suffix.lower()
    if rename_mode == "original":
        return Path(member).name
    return f"{start_number + index - 1:0{pad}d}{suffix}"


def _scan_epubs(input_path: Path, recursive: bool) -> List[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() == ".epub" else []
    globber = input_path.rglob if recursive else input_path.glob
    return sorted((p for p in globber("*.epub") if p.is_file()), key=lambda p: str(p).lower())


def _signature(path: Path):
    try:
        stat = path.lstat()
        return [stat.st_size, stat.st_mtime_ns, stat.st_mode, stat.st_ino]
    except FileNotFoundError:
        return None


def _plan_book(epub_path: Path, output_root: Path, options: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = output_root / _sanitize_stem(epub_path.stem)
    plan = {
        "epub": str(epub_path), "output_dir": str(out_dir), "mode": "zip_order_fallback",
        "found_images": 0, "extracted": 0, "skipped": 0, "errors": [], "warnings": [],
        "files": [], "report": None, "source_signature": None,
    }
    try:
        if out_dir.resolve() != out_dir or out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
            raise ValueError(f"Unsafe output folder: {out_dir}")
        plan["source_signature"] = _signature(epub_path.resolve())
        with zipfile.ZipFile(epub_path) as zf:
            name_set = {
                _safe_zip_path(info.filename)
                for info in zf.infolist()
                if not info.is_dir() and _safe_zip_path(info.filename)
            }
            if options["use_reading_order"]:
                try:
                    images, plan["mode"], _ = _reading_order(
                        zf, name_set, extract_cover=options["extract_cover"],
                        extract_svg=options["extract_svg"],
                    )
                except Exception as exc:
                    plan["warnings"].append(f"Reading-order parse failed; used ZIP order fallback: {exc}")
                    images = _zip_image_order(zf, options["extract_svg"])
            else:
                images = _zip_image_order(zf, options["extract_svg"])
            if not images:
                plan["warnings"].append("No eligible images found in this EPUB.")
                return plan
            used_names: Set[str] = set()
            for idx, member in enumerate(images, start=1):
                filename = _output_filename(member, idx, options["rename_mode"],
                                            options["start_number"], options["pad"])
                target = _unique_path(out_dir, filename, used_names, options["overwrite"])
                plan["files"].append(_target_entry(target, _sanitize_filename(filename), member, idx))
            if options["create_report"]:
                target = _unique_path(out_dir, "extract_report.json", used_names, options["overwrite"])
                plan["report"] = _target_entry(target, "extract_report.json", "", 0)
            plan["found_images"] = len(images)
    except zipfile.BadZipFile:
        plan["errors"].append("Invalid/corrupt EPUB: not a readable ZIP archive.")
    except Exception as exc:
        plan["errors"].append(str(exc))
    if plan["errors"]:
        plan["files"] = []
        plan["report"] = None
    return plan


def _target_entry(target: Path, requested: str, member: str, index: int) -> Dict[str, Any]:
    if target.resolve() != target or target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"Unsafe output target: {target}")
    return {
        "index": index, "source": member, "output": target.name,
        "renamed": target.name != requested, "signature": _signature(target),
    }


def _write_stream(target: Path, source, entry: Dict[str, Any]) -> None:
    # Stage replacements before touching existing files; new files use exclusive
    # creation so a concurrent collision cannot silently overwrite an output.
    expected = entry["signature"]
    if target.is_symlink() or _signature(target) != expected:
        raise ValueError(f"Output changed since planning: {target.name}")
    if expected is None:
        created = False
        try:
            with target.open("xb") as dst:
                created = True
                shutil.copyfileobj(source, dst, length=1024 * 1024)
        except Exception:
            if created:
                target.unlink(missing_ok=True)
            raise
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".epub-", delete=False) as dst:
            temporary = Path(dst.name)
            shutil.copyfileobj(source, dst, length=1024 * 1024)
        if target.is_symlink() or _signature(target) != expected:
            raise ValueError(f"Output changed since planning: {target.name}")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _execute_book(plan: Dict[str, Any]) -> None:
    from io import BytesIO

    if plan["errors"] or not plan["files"]:
        return
    epub_path = Path(plan["epub"])
    out_dir = Path(plan["output_dir"])
    try:
        if _signature(epub_path.resolve()) != plan["source_signature"]:
            raise ValueError("Source EPUB changed since planning.")
        if out_dir.resolve() != out_dir or out_dir.is_symlink():
            raise ValueError("Output folder became a symbolic link or changed location.")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(epub_path) as zf:
            for entry in plan["files"]:
                try:
                    with zf.open(entry["source"]) as src:
                        _write_stream(out_dir / entry["output"], src, entry)
                    plan["extracted"] += 1
                except KeyError:
                    plan["skipped"] += 1
                    plan["errors"].append(f"Missing image member: {entry['source']}")
                except Exception as exc:
                    plan["errors"].append(f"{entry['source']}: {exc}")
        if plan["report"] is not None:
            report = {key: plan[key] for key in (
                "epub", "output_dir", "mode", "found_images", "extracted", "skipped", "errors", "warnings"
            )}
            report["files"] = [{key: row[key] for key in ("index", "source", "output")}
                               for row in plan["files"]]
            data = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
            _write_stream(out_dir / plan["report"]["output"], BytesIO(data), plan["report"])
            plan["report_written"] = True
    except Exception as exc:
        plan["errors"].append(str(exc))


def handle(form, ctx):
    if not _EXTRACT_LOCK.acquire(blocking=False):
        return build_tool_result("epub_extractor", ["Another EPUB operation is running."],
                                 ok=False, error="Another EPUB operation is running.", errors=1)
    try:
        return _handle(form, ctx)
    finally:
        _EXTRACT_LOCK.release()


def _handle(form, ctx):
    active_tab = "epub_extractor"
    lines: List[str] = []

    def fail(message: str):
        lines.append(message)
        return build_tool_result(active_tab, lines, ok=False, error=message, errors=1)

    input_raw = (form.get("epub_input", "") or "").strip()
    output_raw = (form.get("output_dir", "") or "").strip()
    if not input_raw:
        return fail("EPUB input is required.")
    if not output_raw:
        return fail("Output folder is required.")

    options = {
        "recursive": parse_bool(form.get("recursive"), default=False),
        "use_reading_order": parse_bool(form.get("use_reading_order"), default=True),
        "extract_cover": parse_bool(form.get("extract_cover"), default=True),
        "extract_svg": parse_bool(form.get("extract_svg"), default=False),
        "overwrite": parse_bool(form.get("overwrite"), default=False),
        "create_report": parse_bool(form.get("create_report"), default=True),
        "rename_mode": str(form.get("rename_mode", "sequential") or "sequential").strip().lower(),
        "start_number": max(0, parse_int(form.get("start_number"), default=1)),
        "pad": max(1, parse_int(form.get("pad"), default=3)),
        "limit": max(0, parse_int(form.get("limit"), default=0)),
    }
    dry_run = parse_bool(form.get("dry_run"), default=False)
    if options["rename_mode"] not in {"sequential", "original"}:
        options["rename_mode"] = "sequential"
    if options["pad"] > 20 or options["start_number"] > 10**15:
        return fail("Number padding must be 1–20 and start number at most 10^15.")

    try:
        epub_input = readable_path(input_raw).resolve()
        output_dir = readable_path(output_raw).resolve()
        allowed = ctx.get("epub_allowed_path", lambda path: True)
        if not allowed(epub_input) or not allowed(output_dir):
            return fail("Input or output is outside allowed roots.")
        if not epub_input.exists():
            return fail(f"EPUB input not found: {epub_input}")
        if epub_input.is_file() and epub_input.suffix.lower() != ".epub":
            return fail("EPUB input file must use the .epub extension.")
        if not epub_input.is_file() and not epub_input.is_dir():
            return fail("EPUB input must be a .epub file or a folder.")
        if output_dir.exists() and not output_dir.is_dir():
            return fail("Output must be a folder.")
        epub_files = _scan_epubs(epub_input, options["recursive"])
        if options["limit"]:
            epub_files = epub_files[:options["limit"]]
        if not epub_files:
            return fail("No EPUB files found.")
        if any(not allowed(p.resolve()) for p in epub_files):
            return fail("A selected EPUB is outside allowed roots.")
        stems = [_sanitize_stem(p.stem).casefold() for p in epub_files]
        if len(set(stems)) != len(stems):
            return fail("Multiple EPUB files resolve to the same output folder. Rename them or extract separately.")
        plans = [_plan_book(p, output_dir, options) for p in epub_files]
    except (ValueError, OSError) as exc:
        return fail(str(exc))

    token = hashlib.sha256(json.dumps(
        [str(epub_input), str(output_dir), options, plans], sort_keys=True
    ).encode("utf-8")).hexdigest()
    entries = [row for book in plans for row in book["files"] + ([book["report"]] if book["report"] else [])]
    replacements = sum(row["signature"] is not None for row in entries)
    conflicts = sum(row["renamed"] for row in entries)
    if not dry_run and options["overwrite"]:
        # Keep the legacy handler usable for existing non-UI callers, but the
        # workspace requires an exact reviewed plan before any replacement.
        submitted = form.get("epub_plan_token", "")
        if (form.get("epub_workspace") or submitted) and submitted != token:
            return fail("Extraction plan changed or was not reviewed. Preview again before replacing files.")

    lines.extend(["EPUB Image Extractor", f"Input: {epub_input}", f"Output: {output_dir}",
                  f"EPUB files: {len(plans)}", f"Options: {options}", ""])
    if not dry_run:
        for plan in plans:
            _execute_book(plan)

    found = sum(book["found_images"] for book in plans)
    extracted = sum(book["extracted"] for book in plans)
    skipped = sum(book["skipped"] for book in plans)
    warnings = sum(len(book["warnings"]) for book in plans)
    errors = sum(len(book["errors"]) for book in plans)
    failed = sum(max(0, book["found_images"] - book["extracted"] - book["skipped"])
                 for book in plans) if not dry_run else 0
    issues = []
    books = []
    for book in plans:
        name = Path(book["epub"]).name
        lines.extend([f"[{name}]", f"Mode: {book['mode']}", f"Images found: {book['found_images']}",
                      f"Would extract: {book['found_images']}" if dry_run else f"Extracted: {book['extracted']}",
                      f"Skipped missing: {book['skipped']}", f"Output: {book['output_dir']}"])
        for severity, key in (("WARNING", "warnings"), ("ERROR", "errors")):
            for message in book[key]:
                lines.append(f"  [{severity}] {message}")
                if len(issues) < 20:
                    issues.append(f"{name}: {message}")
        for row in book["files"][:5]:
            lines.append(f"  {row['source']} -> {row['output']}")
        if len(book["files"]) > 5:
            lines.append(f"  … {len(book['files']) - 5} additional planned images")
        lines.append("")
        if len(books) < 100:
            books.append({
                "name": name, "folder": Path(book["output_dir"]).name,
                "found": book["found_images"], "extracted": book["extracted"],
                "skipped": book["skipped"], "errors": len(book["errors"]),
                "warnings": len(book["warnings"]), "mode": book["mode"],
                "examples": [row["output"] for row in book["files"][:3]],
                "report_name": book["report"]["output"] if book["report"] else "",
                "report": str(Path(book["output_dir"]) / book["report"]["output"])
                          if book.get("report_written") else "",
            })
    if dry_run:
        lines.append("Dry run finished: no files were written.")
    lines.append(f"Done. EPUB processed: {len(plans)} | Images extracted: {extracted} | "
                 f"skipped: {skipped} | errors: {errors} | warnings: {warnings} | collision renames: {conflicts}")
    ok = errors == 0
    state = ("preview" if dry_run else "completed") if ok and not warnings else (
        "completed_with_warnings" if ok else "failed" if not extracted else "partial")
    return build_tool_result(
        active_tab, lines, ok=ok, error="" if ok else f"{errors} EPUB extraction error(s).",
        state=state, scope=f"{len(plans)} EPUB files", scanned=found,
        created=extracted, skipped=skipped, conflicts=conflicts, warnings=warnings,
        errors=errors, output_path=str(output_dir), issues=issues,
        next_action="Review warnings and errors before retrying." if warnings or errors else "",
        artifacts={"epub": {"books": books, "book_count": len(plans), "found": found,
                            "failed_images": failed, "replacements": replacements,
                            "token": token if dry_run else "", "dry_run": dry_run,
                            "reports": sum(bool(b.get("report_written")) for b in plans)}},
    )
