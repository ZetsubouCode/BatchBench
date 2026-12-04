import atexit
import os, json, re, sys, shutil, threading
import time
import webbrowser
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from urllib.request import urlopen
from flask import Flask, render_template, request, flash, jsonify, redirect, url_for, session, send_file, abort
from markupsafe import Markup, escape
from dotenv import load_dotenv
from PIL import Image
from werkzeug.serving import make_server

from utils.io import readable_path, readable_path_or_none, windows_drives, default_browse_root
from utils.image_ops import apply_preset
from utils.parse import parse_bool, parse_int, parse_float, parse_exts, parse_tag_list
from utils.tool_result import unpack_tool_result
from utils.tags import normalize_caption_tags, tag_compare_key, to_caption_tag

from services.registry import TOOL_REGISTRY
from services import knowledge_base
from services import normalizer
from services import offline_tagger
from services import dataset_health, duplicate_finder, image_culling, crop_workspace
from services import combine_datasets, group_renamer, merge_groups_tool
from services import clip_token_check
from services import pair_moves
from services import tag_editor
from services import review_quiz
from services import danbooru_client
from services import tag_catalog
from services import tagging_assist
from services import blur_brush
from services import color_brush
from services import trigger_safety
from services import context_suggestions
from services import jio7_tags
from services import tagger_model_manager
from services.discord_presence import (
    ACTIVITY_PAYLOADS,
    DiscordPresenceService,
    NullDiscordPresence,
    normalize_activity_key,
)
from services.paths import resource_path, user_path
from services.pipeline import PIPELINE_MANAGER
from services.pipeline import _scan_dataset_quality

load_dotenv()
APP_NAME = os.getenv("APP_NAME", "BatchBench")
TAG_EDITOR_PROJECT_BASE = (
    os.getenv("TAG_EDITOR_PROJECT_BASE", r"E:\_Training DATA").strip()
    or r"E:\_Training DATA"
)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-dev-dev")
app.config["APP_NAME"] = APP_NAME
app.config["TAG_EDITOR_PROJECT_BASE"] = TAG_EDITOR_PROJECT_BASE

_NATIVE_FOLDER_PICKER_LOCK = threading.Lock()
_RUNTIME_SERVICES_LOCK = threading.Lock()
_RUNTIME_SERVICES_CONFIGURED = False
_RUNTIME_SHUTDOWN_REGISTERED = False


_APP_ROOT = resource_path()
_LIVE_RELOAD_DIRS = ("services", "static", "templates", "utils")
_LIVE_RELOAD_SUFFIXES = {".css", ".html", ".js", ".json", ".py"}


def get_discord_presence():
    return app.extensions.get("discord_presence") or NullDiscordPresence()


def _stop_runtime_services() -> None:
    try:
        get_discord_presence().stop()
    except Exception:
        pass


def configure_runtime_services() -> None:
    global _RUNTIME_SERVICES_CONFIGURED, _RUNTIME_SHUTDOWN_REGISTERED
    with _RUNTIME_SERVICES_LOCK:
        if _RUNTIME_SERVICES_CONFIGURED:
            return
        service = DiscordPresenceService.from_env()
        app.extensions["discord_presence"] = service
        try:
            service.start()
            service.set_activity("home")
        except Exception:
            app.extensions["discord_presence"] = NullDiscordPresence()
        if not _RUNTIME_SHUTDOWN_REGISTERED:
            atexit.register(_stop_runtime_services)
            _RUNTIME_SHUTDOWN_REGISTERED = True
        _RUNTIME_SERVICES_CONFIGURED = True


def _open_browser_when_ready(url: str, *, timeout_seconds: float = 15.0) -> None:
    def worker() -> None:
        deadline = time.monotonic() + timeout_seconds
        opened = False
        while time.monotonic() < deadline and not opened:
            try:
                with urlopen(url, timeout=0.75):
                    webbrowser.open(url)
                    opened = True
                    return
            except Exception:
                time.sleep(0.25)
        if not opened:
            try:
                webbrowser.open(url)
            except Exception:
                pass

    thread = threading.Thread(target=worker, name="BatchBenchBrowserLauncher", daemon=True)
    thread.start()


def batchbench_host_port() -> Tuple[str, int]:
    host = os.getenv("FLASK_RUN_HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.getenv("FLASK_RUN_PORT", "5000"))
    except ValueError:
        port = 5000
    return host, port


def batchbench_local_url() -> str:
    host, port = batchbench_host_port()
    return f"http://{host}:{port}/"


def run_batchbench_server(*, open_browser: bool = False, stop_event: Optional[threading.Event] = None) -> None:
    host, port = batchbench_host_port()
    url = f"http://{host}:{port}/"

    configure_runtime_services()
    server = None
    try:
        server = make_server(host, port, app, threaded=True)
        if stop_event is not None:
            def shutdown_when_requested() -> None:
                stop_event.wait()
                try:
                    server.shutdown()
                except Exception:
                    pass

            threading.Thread(target=shutdown_when_requested, name="BatchBenchShutdownWatcher", daemon=True).start()
        if open_browser:
            _open_browser_when_ready(url)
        server.serve_forever()
    finally:
        if server is not None:
            try:
                server.server_close()
            except Exception:
                pass
        _stop_runtime_services()


def _live_reload_token() -> str:
    newest = 0.0
    for path in [_APP_ROOT / "app.py", *_iter_live_reload_files()]:
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return str(int(newest * 1000))


def _iter_live_reload_files():
    for dirname in _LIVE_RELOAD_DIRS:
        root = _APP_ROOT / dirname
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _LIVE_RELOAD_SUFFIXES:
                yield path


@app.get("/api/dev/live-reload")
def api_dev_live_reload():
    if not app.debug:
        abort(404)
    return jsonify({"token": _live_reload_token()})


@app.template_filter("guide_inline")
def guide_inline(value: Any) -> Markup:
    text = str(value or "")
    parts = re.split(r"(`[^`]+`|\*\*[^*]+\*\*)", text)
    rendered: List[str] = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) >= 2:
            rendered.append(f"<code>{escape(part[1:-1])}</code>")
        elif part.startswith("**") and part.endswith("**") and len(part) >= 4:
            rendered.append(f"<strong>{escape(part[2:-2])}</strong>")
        else:
            rendered.append(str(escape(part)))
    return Markup("".join(rendered))

# Work dir
WORK_DIR = os.getenv("WORK_DIR", "").strip() or str(user_path("_work"))
Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
TAG_EDITOR_GLOSSARY_PATH = user_path("tag_editor_glossary.json")
DEFAULT_TAG_EDITOR_GLOSSARY_PATH = TAG_EDITOR_GLOSSARY_PATH
TAG_EDITOR_GLOSSARY_RESOURCE_PATH = resource_path("tag_editor_glossary.json")
README_PATH = resource_path("README.md")

# Dataset normalization preset root
NORMALIZE_PRESET_ROOT = resource_path("presets")
NORMALIZE_PRESET_ROOT.mkdir(parents=True, exist_ok=True)
SERVER_UPLOAD_IMAGE_EXTS = {ext.lower() for ext in normalizer.DEFAULT_IMAGE_EXTS}
BROWSE_STRICT_MODE = parse_bool(os.getenv("BROWSE_STRICT_MODE"), default=False)
BATCH_ADJUST_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BATCH_ADJUST_PARAM_KEYS = [
    "exposure_ev",
    "brightness",
    "contrast",
    "highlights",
    "shadows",
    "saturation",
    "warmth",
    "tint",
    "sharpness",
    "vignette",
]

WORKFLOW_GUIDE_META = [
    {"readme_title": "Home", "id": "home", "icon": "house", "title": "Home"},
    {"readme_title": "Image -> PNG Converter", "id": "webp", "icon": "images", "title": "Image to PNG Converter"},
    {"readme_title": "Photo Adjust (preset)", "id": "batch", "icon": "sliders2", "title": "Photo Adjust"},
    {"readme_title": "Brush Blur", "id": "blur", "icon": "brush", "title": "Brush Blur"},
    {"readme_title": "Color Brush", "id": "color-brush", "icon": "palette2", "title": "Color Brush"},
    {"readme_title": "Manga Palette Studio", "id": "palette_helper", "icon": "palette", "title": "Manga Palette Studio"},
    {"readme_title": "EPUB Image Extractor", "id": "epub-extractor", "icon": "book", "title": "EPUB Image Extractor"},
    {"readme_title": "Webtoon Panel Splitter", "id": "webtoon", "icon": "scissors", "title": "Webtoon Panel Splitter"},
    {"readme_title": "Stitch Groups", "id": "merge", "icon": "columns-gap", "title": "Image Stitcher"},
    {"readme_title": "Flatten & Renumber", "id": "rename", "icon": "sort-numeric-down", "title": "Flatten & Renumber"},
    {"readme_title": "Combine Dataset", "id": "combine", "icon": "collection", "title": "Combine Datasets"},
    {"readme_title": "Dataset Tag Editor", "id": "tags", "icon": "tags", "title": "Dataset Tag Editor"},
    {"readme_title": "Dataset Health", "id": "health", "icon": "heart-pulse", "title": "Dataset Health"},
    {"readme_title": "Duplicate Finder", "id": "duplicates", "icon": "images", "title": "Duplicate Finder"},
    {"readme_title": "Image Culling", "id": "culling", "icon": "list-check", "title": "Image Culling"},
    {"readme_title": "Crop Workspace", "id": "crop", "icon": "crop", "title": "Crop Workspace"},
    {"readme_title": "Caption Normalizer", "id": "normalize", "icon": "funnel", "title": "Caption Normalizer"},
    {"readme_title": "Auto Tag Assist", "id": "offline", "icon": "cpu", "title": "Auto Tag Assist"},
    {"readme_title": "CLIP Token Check", "id": "clip-tokens", "icon": "body-text", "title": "CLIP Token Check"},
    {"readme_title": "Dataset Workflow", "id": "pipeline", "icon": "diagram-3", "title": "Dataset Workflow"},
    {"readme_title": "Tag Glossary Wiki", "id": "tag-wiki", "icon": "journal-richtext", "title": "Tag Glossary Wiki"},
    {"readme_title": "Settings", "id": "settings", "icon": "gear", "title": "Settings"},
]

WORKFLOW_GUIDE_GROUP_HEADINGS = {"Workspace", "Image Tools", "Dataset Assembly", "Tag Tools", "Workflow", "Reference"}
WORKFLOW_GUIDE_USE_LABELS = {"How to use"}
WORKFLOW_GUIDE_WATCH_LABELS = {"Watch out"}


@lru_cache(maxsize=32)
def _read_guide_resource_cached(path: Path, encoding: str, mtime_ns: int, size: int) -> str:
    # The stat signature invalidates the cache after a documentation edit.
    return path.read_text(encoding=encoding)


def _read_packaged_text_file(path: Path, *, encoding: str = "utf-8") -> str:
    candidates = [path]
    if path.suffix:
        candidates.append(path / path.name)
    for candidate in candidates:
        try:
            if candidate.is_file():
                stat = candidate.stat()
                return _read_guide_resource_cached(candidate, encoding, stat.st_mtime_ns, stat.st_size)
        except Exception:
            continue
    return ""


def _normalize_guide_label(raw: str) -> str:
    return re.sub(r"\s+", " ", str(raw or "").strip().rstrip(":"))


def _readme_heading_title(line: str, level: int) -> str:
    prefix = "#" * level
    if not line.startswith(prefix + " "):
        return ""
    return line[len(prefix):].strip()


def _append_readme_item(items: List[Dict[str, Any]], current: Optional[Dict[str, Any]]) -> None:
    if current and current.get("title"):
        current["raw_lines"] = current.get("raw_lines") or []
        items.append(current)


def _extract_workflow_readme_items(readme_text: str) -> Dict[str, Dict[str, Any]]:
    lines = readme_text.splitlines()
    start = 0
    for idx, line in enumerate(lines):
        if line.startswith("## 5) "):
            start = idx + 1
            break

    items: List[Dict[str, Any]] = []
    current_group = ""
    current: Optional[Dict[str, Any]] = None
    for raw_line in lines[start:]:
        if raw_line.startswith("## ") and not raw_line.startswith("### "):
            break
        h3 = _readme_heading_title(raw_line, 3)
        h4 = _readme_heading_title(raw_line, 4)
        if h3:
            _append_readme_item(items, current)
            current = None
            if h3 in WORKFLOW_GUIDE_GROUP_HEADINGS:
                current_group = h3
            else:
                current_group = ""
                current = {"title": h3, "group": "", "raw_lines": []}
            continue
        if h4:
            _append_readme_item(items, current)
            current = {"title": h4, "group": current_group, "raw_lines": []}
            continue
        if current is not None:
            current["raw_lines"].append(raw_line)

    _append_readme_item(items, current)
    return {str(item["title"]).lower(): item for item in items}


def _parse_readme_item_sections(raw_lines: List[str]) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {}
    active_label = ""
    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.endswith(":") and not line.startswith("- "):
            active_label = _normalize_guide_label(line)
            sections.setdefault(active_label, [])
            continue
        if line.startswith("- "):
            label = active_label or "How to use"
            sections.setdefault(label, []).append(line[2:].strip())
            continue
        sections.setdefault(active_label or "Overview", []).append(line)
    return sections


def _readme_workflow_guide_items() -> List[Dict[str, Any]]:
    readme_text = _read_packaged_text_file(README_PATH)
    readme_items = _extract_workflow_readme_items(readme_text)

    out: List[Dict[str, Any]] = []
    for meta in WORKFLOW_GUIDE_META:
        source = readme_items.get(str(meta["readme_title"]).lower(), {})
        sections = _parse_readme_item_sections(source.get("raw_lines") or [])
        steps: List[str] = []
        watch: List[str] = []
        details: List[Dict[str, Any]] = []
        for label, values in sections.items():
            clean_values = [value for value in values if value]
            if not clean_values:
                continue
            if label in WORKFLOW_GUIDE_USE_LABELS:
                steps.extend(clean_values)
            elif label in WORKFLOW_GUIDE_WATCH_LABELS:
                watch.extend(clean_values)
            else:
                details.append({"label": label, "items": clean_values})

        summary = steps[0] if steps else (watch[0] if watch else "See README for this tool's usage notes.")
        out.append({
            "group": source.get("group", meta.get("group", "")),
            "id": meta["id"],
            "icon": meta["icon"],
            "title": meta["title"],
            "source_title": meta["readme_title"],
            "raw_source": "\n".join(source.get("raw_lines") or []),
            "summary": summary,
            "steps": steps,
            "details": details,
            "watch": watch,
        })
    return out


def _review_quiz_tagging_settings() -> Dict[str, Any]:
    config = review_quiz.load_review_quiz_config()
    steps = config.get("quiz_review", {}).get("steps") or []
    base = tag_editor.load_tagging_quiz_settings()
    base["segments"] = [
        {
            "id": step.get("id") or "",
            "label": step.get("label") or step.get("id") or "",
            "order": index + 1,
            "mode": step.get("mode") or "multi",
            "required": bool(step.get("required", False)),
            "auto_advance": bool(step.get("auto_advance", False)),
            "allow_not_applicable": bool(step.get("allow_not_applicable", False)),
            "queue_mode": step.get("queue_mode") or "all",
            "tags": step.get("tags") or [],
        }
        for index, step in enumerate(steps)
    ]
    return base


def _parse_path_list(raw: str) -> List[Path]:
    if not raw:
        return []
    out: List[Path] = []
    for token in re.split(r"[,\n;]+", raw):
        value = token.strip()
        if not value:
            continue
        path = readable_path(value)
        try:
            out.append(path.resolve())
        except Exception:
            out.append(path)
    return out


_browse_roots = _parse_path_list(os.getenv("BROWSE_ALLOWED_ROOTS", ""))
BROWSE_ALLOWED_ROOTS = _browse_roots


def _is_allowed_path(path: Path) -> bool:
    if not BROWSE_STRICT_MODE:
        return True
    if not BROWSE_ALLOWED_ROOTS:
        return False
    try:
        target = path.resolve()
    except Exception:
        target = path
    for root in BROWSE_ALLOWED_ROOTS:
        try:
            root_resolved = root.resolve()
        except Exception:
            root_resolved = root
        if target == root_resolved or root_resolved in target.parents:
            return True
    return False


def _native_folder_picker(initial_dir: str = "", *, epub_file: bool = False) -> Dict[str, Any]:
    """Open a local Windows folder dialog for BatchBench tools.

    The native dialog opens on the machine running the Flask server. This is
    correct for local BatchBench use and is not intended for remote-hosted
    BatchBench sessions.
    """
    if os.name != "nt":
        return {
            "ok": False,
            "error": "Native Windows folder picker is unavailable in this environment.",
            "fallback_allowed": True,
        }

    if not _NATIVE_FOLDER_PICKER_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "error": "Native Windows folder picker is already open.",
            "fallback_allowed": False,
        }

    root = None
    try:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except Exception:
            return {
                "ok": False,
                "error": "Native Windows folder picker is unavailable in this environment.",
                "fallback_allowed": True,
            }

        picker_initial = None
        raw_initial = str(initial_dir or "").strip()
        if raw_initial:
            candidate = readable_path(raw_initial)
            # A stale saved path can be a deleted folder or disconnected drive.
            # Open at a permitted existing ancestor when possible.
            for parent in (candidate, *candidate.parents):
                if _is_allowed_path(parent) and parent.exists() and parent.is_dir():
                    picker_initial = parent
                    break
        if picker_initial is None:
            candidate = default_browse_root()
            if _is_allowed_path(candidate) and candidate.exists() and candidate.is_dir():
                picker_initial = candidate

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        try:
            root.update()
        except Exception:
            pass

        options: Dict[str, Any] = {"title": "Choose a folder", "parent": root, "mustexist": True}
        if picker_initial is not None:
            options["initialdir"] = str(picker_initial)

        if epub_file:
            options.pop("mustexist", None)
            options.update(title="Choose an EPUB file", filetypes=[("EPUB books", "*.epub")])
            selected = filedialog.askopenfilename(**options)
        else:
            selected = filedialog.askdirectory(**options)
        if not selected:
            return {"ok": True, "cancelled": True, "path": ""}

        selected_path = readable_path(selected)
        if epub_file:
            if not selected_path.is_file() or selected_path.suffix.lower() != ".epub":
                return {"ok": False, "error": "Select an existing .epub file.", "fallback_allowed": False}
        elif not selected_path.exists() or not selected_path.is_dir():
            return {"ok": False, "error": "Selected folder does not exist.", "fallback_allowed": True}
        if not _is_allowed_path(selected_path):
            return {"ok": False, "error": f"Path is outside allowed roots: {selected_path}", "fallback_allowed": False}

        return {"ok": True, "cancelled": False, "path": str(selected_path)}
    except Exception as exc:
        return {"ok": False, "error": f"Native Windows folder picker failed: {exc}", "fallback_allowed": True}
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
        _NATIVE_FOLDER_PICKER_LOCK.release()

# Load presets if present
PRESET_FILES = {}
for name in ["preset_keep_warm_balanced.json", "preset_neutral_daylight.json", "preset_greyscale.json", "custom.json"]:
    p = resource_path(name)
    if p.exists():
        try:
            PRESET_FILES[name] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass

def list_presets() -> List[str]:
    return list(PRESET_FILES.keys())


# -------- Normalization helpers --------
def _parse_exts(raw: Any) -> List[str]:
    return parse_exts(raw, default=normalizer.DEFAULT_IMAGE_EXTS)


def _parse_bool(val: Any, default: bool = False) -> bool:
    return parse_bool(val, default=default)


def _parse_float(val: Any) -> Optional[float]:
    return parse_float(val)


def _parse_int(val: Any, default: int) -> int:
    return parse_int(val, default=default)


def _parse_batch_adjust_cfg(payload: Dict[str, Any]) -> Dict[str, float]:
    src = payload.get("cfg") if isinstance(payload.get("cfg"), dict) else payload
    if not isinstance(src, dict):
        src = {}
    cfg: Dict[str, float] = {}
    for key in BATCH_ADJUST_PARAM_KEYS:
        val = _parse_float(src.get(key))
        if val is None:
            continue
        cfg[key] = val
    return cfg


def _safe_child(root: Path, rel: str) -> Optional[Path]:
    if not rel:
        return None
    rel_norm = str(rel).replace("\\", "/")
    rel_path = Path(rel_norm)
    if rel_path.is_absolute() or rel_path.drive:
        return None
    try:
        candidate = (root / rel_path).resolve()
        root_res = root.resolve()
    except Exception:
        return None
    if candidate == root_res or root_res in candidate.parents:
        return candidate
    return None


def _safe_child_or_root(root: Path, rel: str) -> Optional[Path]:
    if not rel or str(rel).strip() in {".", "./", ".\\"}:
        try:
            return root.resolve()
        except Exception:
            return None
    return _safe_child(root, rel)


def _rel_to_root(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except Exception:
        try:
            return path.relative_to(root).as_posix()
        except Exception:
            return str(path)


def _project_paths(folder_raw: str) -> Dict[str, Any]:
    return tag_editor.resolve_project_paths(readable_path(folder_raw))


def _json_error(message: str, code: int = 400, **extra):
    payload = {"ok": False, "error": message, "warnings": [], "info": [], **extra}
    return jsonify(payload), code


def _resolve_project_root_from_payload(payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Any]]:
    folder = (payload.get("folder") or "").strip()
    if not folder:
        return None, _json_error("folder is required", 400)
    paths = _project_paths(folder)
    root = paths["project_root"]
    if not root.exists() or not root.is_dir():
        return None, _json_error(
            f"Project root not found: {root}",
            400,
            normalized_root=str(root),
            needs_init=True,
        )
    return paths, None


def _resolve_quiz_project_from_payload(payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Any]]:
    folder = (payload.get("project_root") or payload.get("folder") or "").strip()
    if not folder:
        return None, _json_error("project_root is required", 400)
    paths = _project_paths(folder)
    root = paths["project_root"]
    if not root.exists() or not root.is_dir():
        return None, _json_error(
            f"Project root not found: {root}",
            400,
            normalized_root=str(root),
            needs_init=True,
        )
    return paths, None


def _resolve_rel_under(root: Path, rel: str) -> Optional[Path]:
    rel_path = Path(str(rel or "").replace("\\", "/").lstrip("/"))
    if not str(rel_path) or any(part == ".." for part in rel_path.parts):
        return None
    target = root / rel_path
    try:
        target_res = target.resolve()
        root_res = root.resolve()
    except Exception:
        return None
    if target_res != root_res and root_res not in target_res.parents:
        return None
    return target


def _parse_cheatsheet_content(content: str) -> Dict[str, Any]:
    raw_lines = str(content or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = [line.strip() for line in raw_lines]
    trigger = ""
    sections: List[Dict[str, Any]] = []
    all_tags: List[str] = []

    def _extend_unique(items: List[str]):
        for item in items:
            if item and item not in all_tags:
                all_tags.append(item)

    idx = 0
    while idx < len(lines) and not lines[idx]:
        idx += 1
    if idx < len(lines) and ":" not in lines[idx]:
        trigger = lines[idx]
        idx += 1

    current: Optional[Dict[str, Any]] = None
    while idx < len(lines):
        line = lines[idx]
        idx += 1
        if not line:
            continue
        if ":" in line:
            left, right = line.split(":", 1)
            category = left.strip()
            if category:
                base_tags = normalize_caption_tags(parse_tag_list(right or "", dedupe=False))
                current = {
                    "category": category,
                    "tags": base_tags,
                    "conditionals": [],
                }
                sections.append(current)
                _extend_unique(base_tags)
                continue
        conditional_tags = normalize_caption_tags(parse_tag_list(line, dedupe=False))
        if current and conditional_tags:
            current["conditionals"].append(conditional_tags)
            _extend_unique(conditional_tags)
        elif conditional_tags:
            _extend_unique(conditional_tags)

    return {
        "trigger": trigger,
        "sections": sections,
        "tags": all_tags,
    }


def _move_file_with_sidecars(root: Path, src_rel: str, dst_rel: str) -> Tuple[Dict[str, Any], int]:
    return pair_moves.move(root, src_rel, dst_rel)


def _remove_empty_dirs(root: Path, keep: Optional[Path] = None) -> None:
    if not root.exists() or not root.is_dir():
        return
    try:
        keep_res = keep.resolve() if keep else None
    except Exception:
        keep_res = None
    for path in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        try:
            if keep_res and path.resolve() == keep_res:
                continue
        except Exception:
            pass
        try:
            path.rmdir()
        except OSError:
            continue


def _next_unique_dir(parent: Path, base_name: str) -> Tuple[Path, bool]:
    candidate = parent / base_name
    if not candidate.exists():
        return candidate, False
    bump = 1
    while True:
        next_candidate = parent / f"{base_name}_{bump}"
        if not next_candidate.exists():
            return next_candidate, True
        bump += 1


def _next_available_file(dst_parent: Path, file_name: str) -> Tuple[Path, bool]:
    target = dst_parent / file_name
    if not target.exists():
        return target, False
    stem = Path(file_name).stem
    suffix = Path(file_name).suffix
    bump = 1
    while True:
        candidate = dst_parent / f"{stem}_{bump}{suffix}"
        if not candidate.exists():
            return candidate, True
        bump += 1


def _bad_rel(rel: str) -> bool:
    rel_norm = str(rel).replace("\\", "/")
    parts = [p for p in Path(rel_norm).parts if p not in ("", ".", "./", ".\\")]
    return any(p == ".." for p in parts)


def _parse_tag_list(raw: Any) -> List[str]:
    # Used for pinned/trigger literals; preserve exact spelling here.
    return parse_tag_list(raw, dedupe=True)


def _default_glossary_payload() -> Dict[str, Any]:
    return {"version": 2, "categories": {"Unsorted": []}, "tag_meta": {}, "updated_at": 0}


def _normalize_glossary_payload(payload: Any) -> Dict[str, Any]:
    src = payload if isinstance(payload, dict) else {}
    categories = src.get("categories") if isinstance(src.get("categories"), dict) else {}
    normalized_categories: Dict[str, List[str]] = {}
    seen_tags = set()
    for raw_name, raw_tags in categories.items():
        name = re.sub(r"\s+", " ", str(raw_name).strip())[:40] or "Unsorted"
        tags = normalized_categories.setdefault(name, [])
        if isinstance(raw_tags, list):
            for raw_tag in raw_tags:
                tag = to_caption_tag(raw_tag).lower()
                key = tag_compare_key(tag)
                if not tag or key in seen_tags:
                    continue
                seen_tags.add(key)
                tags.append(tag)
    if "Unsorted" not in normalized_categories:
        normalized_categories["Unsorted"] = []
    updated_at = src.get("updated_at", 0)
    try:
        updated_at = int(updated_at)
    except Exception:
        updated_at = 0
    raw_tag_meta = src.get("tag_meta") if isinstance(src.get("tag_meta"), dict) else {}
    normalized_tag_meta: Dict[str, Dict[str, Any]] = {}
    raw_meta_by_key = {tag_compare_key(key): value for key, value in raw_tag_meta.items()}
    for category_tags in normalized_categories.values():
        for tag in category_tags:
            raw_meta = raw_meta_by_key.get(tag_compare_key(tag))
            if not isinstance(raw_meta, dict):
                continue
            post_count = raw_meta.get("post_count")
            try:
                post_count = max(0, int(post_count))
            except Exception:
                post_count = None
            category = raw_meta.get("category")
            try:
                category = int(category)
            except Exception:
                category = None
            fetched_at = raw_meta.get("fetched_at", 0)
            try:
                fetched_at = max(0, int(fetched_at))
            except Exception:
                fetched_at = 0
            meta: Dict[str, Any] = {
                "found": bool(raw_meta.get("found", post_count is not None)),
                "post_count": post_count,
                "category": category,
                "category_name": str(raw_meta.get("category_name") or "unknown")[:40],
                "fetched_at": fetched_at,
            }
            normalized_tag_meta[tag] = meta
    return {
        "version": 2,
        "categories": normalized_categories,
        "tag_meta": normalized_tag_meta,
        "updated_at": max(0, updated_at),
    }


def _load_tag_editor_glossary() -> Dict[str, Any]:
    use_resource_fallback = TAG_EDITOR_GLOSSARY_PATH == DEFAULT_TAG_EDITOR_GLOSSARY_PATH
    path = (
        TAG_EDITOR_GLOSSARY_PATH
        if TAG_EDITOR_GLOSSARY_PATH.exists() or not use_resource_fallback
        else TAG_EDITOR_GLOSSARY_RESOURCE_PATH
    )
    if not path.exists():
        return _default_glossary_payload()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _default_glossary_payload()
    return _normalize_glossary_payload(payload)


def _save_tag_editor_glossary(payload: Any) -> Dict[str, Any]:
    normalized = _normalize_glossary_payload(payload)
    current = _load_tag_editor_glossary()
    if current.get("updated_at", 0) > normalized.get("updated_at", 0):
        return current
    TAG_EDITOR_GLOSSARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TAG_EDITOR_GLOSSARY_PATH.write_text(json.dumps(normalized, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return normalized


def build_normalize_options(payload: Dict[str, Any]) -> Tuple[Optional[normalizer.NormalizeOptions], Optional[str]]:
    dataset_path = (payload.get("dataset_path") or "").strip()
    if not dataset_path:
        return None, "dataset_path is required"

    preset_type = (payload.get("preset_type") or "anime").strip()
    preset_file = (payload.get("preset_file") or "").strip()
    if not preset_file:
        return None, "preset_file is required"

    opts = normalizer.NormalizeOptions(
        dataset_path=readable_path(dataset_path),
        recursive=_parse_bool(payload.get("recursive")),
        include_missing_txt=_parse_bool(payload.get("include_missing_txt")),
        preset_type=preset_type or "default",
        preset_file=preset_file,
        extra_remove=normalizer.clean_input_list(payload.get("extra_remove") or ""),
        extra_keep=normalizer.clean_input_list(payload.get("extra_keep") or ""),
        move_unknown_background_to_optional=_parse_bool(payload.get("move_unknown_background_to_optional")),
        background_threshold=_parse_float(payload.get("background_threshold")),
        normalize_order=_parse_bool(payload.get("normalize_order", True), True),
        preview_limit=_parse_int(payload.get("preview_limit"), 30),
        backup_enabled=_parse_bool(payload.get("backup_enabled", True), True),
        image_exts=_parse_exts(payload.get("image_exts")),
        identity_tags=normalizer.clean_input_list(payload.get("identity_tags") or ""),
        pinned_tags=_parse_tag_list(payload.get("pinned_tags") or payload.get("trigger_tag") or ""),
    )
    opts.preview_limit = max(1, min(500, opts.preview_limit))
    return opts, None


def _serialize_scan_result(data: Dict[str, Any]) -> Dict[str, Any]:
    if not data.get("ok"):
        return data
    out = dict(data)
    counts = out.get("tag_counts")
    if counts:
        out["tag_counts"] = {k: int(v) for k, v in dict(counts).items()}
    out["top_tags"] = [{"tag": tag, "count": int(cnt)} for tag, cnt in (out.get("top_tags") or [])]
    return out
# -------- Folder picker APIs --------
@app.get("/api/drives")
def api_drives():
    if BROWSE_STRICT_MODE:
        allowed = [str(root) for root in BROWSE_ALLOWED_ROOTS]
        return jsonify({"drives": allowed or [str(default_browse_root())]})
    if os.name == "nt":
        drives = windows_drives()
        return jsonify({"drives": drives or [str(default_browse_root())]})
    return jsonify({"drives": [str(default_browse_root())]})


@app.post("/api/project-hub/<action>")
def api_project_hub(action):
    from services import project_manager as pm, project_summary as ps
    p=request.get_json(silent=True)
    if not isinstance(p,dict): return _json_error("Invalid workspace request",400)
    try:
        id=p.get("id")
        if action=="list":value=pm.library()
        elif action=="blockers":value=pm.blockers()
        elif action=="summary":value=ps.summarize(id,_is_allowed_path)
        elif action=="record":value=pm.record(id,p.get("tool"),p.get("event"),p.get("path"))
        elif action=="recognize":value=pm.recognize(p.get("root"),_is_allowed_path)
        elif action=="deactivate":
            busy=pm.blockers()
            if busy:raise ValueError("Finish active operation: "+", ".join(busy))
            value=None
        elif action in {"open","activate","edit","forget"}:
            if action in {"open","activate","forget"} or action=="edit" and "root" in p.get("changes",{}):
                busy=pm.blockers()
                if busy:raise ValueError("Finish active operation: "+", ".join(busy))
            if action=="open":value=pm.open_project(p.get("root"),_is_allowed_path)
            elif action=="activate":value=pm.activate(id,_is_allowed_path)
            elif action=="edit":value=pm.edit(id,p.get("changes",{}),_is_allowed_path)
            else:value=pm.forget(id)
        else:return _json_error("Unknown workspace action",404)
        return jsonify(ok=True,value=value)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
        return _json_error(str(exc),409)


@app.get("/api/list-dir")
def api_list_dir():
    path = request.args.get("path", "")
    if path:
        p = readable_path(path)
    elif BROWSE_STRICT_MODE and BROWSE_ALLOWED_ROOTS:
        p = BROWSE_ALLOWED_ROOTS[0]
    else:
        p = default_browse_root()
    if not _is_allowed_path(p):
        return jsonify({"ok": False, "error": f"Path is outside allowed roots: {p}"}), 403
    if not p.exists() or not p.is_dir():
        return jsonify({"ok": False, "error": f"Path not found: {p}"}), 404

    out = {"ok": True, "path": str(p), "parent": str(p.parent) if p != p.parent else str(p)}
    dirs = []
    try:
        for d in sorted([x for x in p.iterdir() if x.is_dir()], key=lambda x: x.name.lower()):
            if not _is_allowed_path(d):
                continue
            dirs.append(str(d))
    except Exception as exc:
        return jsonify({**out, "ok": False, "error": str(exc)}), 500
    out["dirs"] = dirs
    return jsonify(out)


@app.post("/api/native-folder-picker")
def api_native_folder_picker():
    # A desktop dialog belongs to the machine running BatchBench, not a
    # remote browser. Keep remote clients on the existing server folder UI.
    if request.remote_addr not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        return jsonify({"ok": False, "error": "Native folder selection is local only.", "fallback_allowed": True})
    payload = request.get_json(silent=True) or {}
    initial_dir = str(payload.get("initial_dir") or "").strip()
    result = (_native_folder_picker(initial_dir, epub_file=True)
              if payload.get("kind") == "epub" else _native_folder_picker(initial_dir))
    status = 200 if result.get("ok") or result.get("fallback_allowed") else 403
    return jsonify(result), status


@app.post("/api/danbooru/taginfo")
def api_danbooru_taginfo():
    payload = request.get_json(silent=True) or {}
    include_related = _parse_bool(payload.get("include_related", True), True)
    include_preview = _parse_bool(payload.get("include_preview", True), True)
    preview_limit = _parse_int(payload.get("preview_limit"), 8)
    preview_limit = max(1, min(20, preview_limit))
    result = danbooru_client.lookup_tag_info(
        payload.get("tag"),
        include_related=include_related,
        include_preview=include_preview,
        preview_limit=preview_limit,
    )
    error_code = result.get("error_code")
    if error_code:
        result = {k: v for k, v in result.items() if k != "error_code"}
    if result.get("ok"):
        return jsonify(result)
    code = 400 if error_code == "invalid_input" else 502
    return jsonify(result), code


@app.post("/api/danbooru/tag-summaries")
def api_danbooru_tag_summaries():
    payload = request.get_json(silent=True) or {}
    return jsonify(danbooru_client.lookup_tag_summaries(payload.get("tags")))


@app.post("/api/danbooru/tag-wiki")
def api_danbooru_tag_wiki():
    payload = request.get_json(silent=True) or {}
    preview_limit = _parse_int(payload.get("preview_limit"), 12)
    preview_limit = max(1, min(20, preview_limit))
    options = {"preview_limit": preview_limit}
    if _parse_bool(payload.get("force_refresh"), False):
        options["force_refresh"] = True
    result = danbooru_client.lookup_tag_wiki(payload.get("tag"), **options)
    error_code = result.get("error_code")
    if error_code:
        result = {k: v for k, v in result.items() if k != "error_code"}
    if result.get("ok"):
        return jsonify(result)
    code = 400 if error_code == "invalid_input" else 502
    return jsonify(result), code


def _tag_suggestion_section_defs() -> List[Dict[str, str]]:
    sections: List[Dict[str, str]] = []
    try:
        config = review_quiz.load_review_quiz_config()
        for step in (config.get("quiz_review") or {}).get("steps") or []:
            step_id = str(step.get("id") or "").strip()
            if step_id:
                sections.append({"id": step_id, "label": str(step.get("label") or step_id)})
    except Exception:
        pass
    return sections


def _danbooru_step_suggestions_enabled(section: str) -> Optional[bool]:
    section_key = tag_catalog.normalize_tag_name(section)
    if not section_key or section_key == "manual_tags":
        return None
    try:
        config = review_quiz.load_review_quiz_config()
        for step in (config.get("quiz_review") or {}).get("steps") or []:
            step_id = tag_catalog.normalize_tag_name(step.get("id") or "")
            if step_id == section_key:
                return bool(step.get("danbooru_autosuggest", False))
    except Exception:
        return False
    return None


@app.get("/api/tag-catalog/status")
def api_tag_catalog_status():
    return jsonify(tag_catalog.get_catalog_status())


@app.post("/api/tag-catalog/sync")
def api_tag_catalog_sync():
    result = tag_catalog.start_full_sync()
    return jsonify(result), 200 if result.get("ok") else 400


@app.post("/api/tag-catalog/cancel")
def api_tag_catalog_cancel():
    result = tag_catalog.cancel_sync()
    return jsonify(result), 200 if result.get("ok") else 400


@app.post("/api/tag-catalog/import")
def api_tag_catalog_import():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        return _json_error("CSV file is required.", 400)
    name = Path(upload.filename).name
    if not name.lower().endswith(".csv"):
        return _json_error("Import file must be a CSV.", 400)
    temp_dir = Path(WORK_DIR) / "uploads" / "tag_catalog"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{name}"
    upload.save(str(temp_path))
    try:
        result = tag_catalog.import_csv(temp_path)
    finally:
        try:
            temp_path.unlink()
        except Exception:
            pass
    return jsonify(result), 200 if result.get("ok") else 400


@app.get("/api/tag-catalog/export")
def api_tag_catalog_export():
    try:
        path = tag_catalog.export_csv()
    except FileNotFoundError as exc:
        return _json_error(str(exc), 404)
    return send_file(path, as_attachment=True, download_name="danbooru_tags.csv", mimetype="text/csv")


@app.post("/api/tag-catalog/rebuild-index")
def api_tag_catalog_rebuild_index():
    result = tag_catalog.rebuild_sqlite_from_csv()
    return jsonify(result), 200 if result.get("ok") else 400


@app.post("/api/tag-catalog/suggest")
def api_tag_catalog_suggest():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query") or "")
    if len(query) > 120:
        return _json_error("query is too long", 400)
    section = tag_catalog.normalize_tag_name(payload.get("section") or "manual_tags")
    settings = tag_catalog.settings_with_sections(_tag_suggestion_section_defs())
    catalog_status = tag_catalog.get_catalog_status()
    step_enabled = _danbooru_step_suggestions_enabled(section)
    section_enabled = bool((settings.get("sections") or {}).get(section, {}).get("enabled", False))
    if step_enabled is not None:
        section_enabled = step_enabled
    master_enabled = bool(settings.get("enabled") or step_enabled is True)
    enabled = bool(master_enabled and section_enabled and catalog_status.get("ready"))
    if not enabled:
        return jsonify({"ok": True, "enabled": False, "suggestions": [], "warnings": [], "info": []})
    try:
        limit = int(payload.get("limit", settings.get("max_suggestions", 12)))
    except Exception:
        limit = int(settings.get("max_suggestions", 12))
    limit = max(1, min(30, limit))
    include_categories = [
        name for name, include in (settings.get("include_categories") or {}).items()
        if include
    ]
    step_cfg = None
    try:
        for cfg_step in (review_quiz.load_review_quiz_config().get("quiz_review") or {}).get("steps") or []:
            if tag_catalog.normalize_tag_name(cfg_step.get("id") or "") == section:
                step_cfg = cfg_step
                break
    except Exception:
        step_cfg = None
    if step_cfg and not _parse_bool(payload.get("show_all")):
        preferred_categories = [
            tag_catalog.normalize_tag_name(name)
            for name in (step_cfg.get("preferred_danbooru_categories") or [])
            if tag_catalog.normalize_tag_name(name)
        ]
        if preferred_categories:
            include_categories = [name for name in include_categories if name in preferred_categories] or include_categories
        project_tags = list(payload.get("project_tags") if isinstance(payload.get("project_tags"), list) else [])
        project_tags.extend(step_cfg.get("preferred_tags") or [])
    else:
        project_tags = payload.get("project_tags") if isinstance(payload.get("project_tags"), list) else []
    suggestions = tag_catalog.search_suggestions(
        query=query,
        limit=limit,
        min_post_count=int(settings.get("min_post_count", 0) or 0),
        include_categories=include_categories,
        include_deprecated=bool(settings.get("include_deprecated")),
        existing_tags=payload.get("existing_tags") if isinstance(payload.get("existing_tags"), list) else [],
        project_tags=project_tags,
        glossary_tags=payload.get("glossary_tags") if isinstance(payload.get("glossary_tags"), list) else [],
    )
    return jsonify({"ok": True, "enabled": True, "suggestions": suggestions, "warnings": [], "info": []})


@app.get("/api/tag-suggestion-settings")
def api_tag_suggestion_settings_get():
    return jsonify({"ok": True, "settings": tag_catalog.settings_with_sections(_tag_suggestion_section_defs()), "warnings": [], "info": []})


@app.post("/api/tag-suggestion-settings")
def api_tag_suggestion_settings_post():
    payload = request.get_json(silent=True) or {}
    settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else payload
    saved = tag_catalog.save_settings(settings)
    saved = tag_catalog.settings_with_sections(_tag_suggestion_section_defs())
    return jsonify({"ok": True, "settings": saved, "warnings": [], "info": ["Tag suggestion settings saved"]})


@app.get("/api/settings/review-quiz")
def api_settings_review_quiz_get():
    return jsonify({"ok": True, "config": review_quiz.load_review_quiz_config(), "warnings": [], "info": []})


@app.post("/api/settings/review-quiz")
def api_settings_review_quiz_save():
    payload = request.get_json(silent=True) or {}
    config = payload.get("config") if isinstance(payload.get("config"), dict) else payload
    try:
        saved = review_quiz.save_review_quiz_config(config)
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except Exception as exc:
        return _json_error(f"Could not save Guided Tagging Flow settings: {exc}", 500)
    return jsonify({"ok": True, "config": saved, "warnings": [], "info": []})


@app.post("/api/settings/review-quiz/reset")
def api_settings_review_quiz_reset():
    try:
        saved = review_quiz.reset_review_quiz_config()
    except Exception as exc:
        return _json_error(f"Could not reset Guided Tagging Flow settings: {exc}", 500)
    return jsonify({"ok": True, "config": saved, "warnings": [], "info": []})


@app.post("/api/settings/review-quiz/from-cheatsheet")
def api_settings_review_quiz_from_cheatsheet():
    payload = request.get_json(silent=True) or {}
    rel = (payload.get("rel") or "prompt.txt").strip()
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    target = _resolve_rel_under(paths["project_root"], rel)
    if not target or not target.exists() or not target.is_file() or target.suffix.lower() != ".txt":
        return _json_error("Cheat sheet .txt file not found", 404, normalized_root=str(paths["project_root"]))
    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = target.read_text(encoding="utf-8-sig")
    except Exception as exc:
        return _json_error(str(exc), 500, normalized_root=str(paths["project_root"]))
    parsed = _parse_cheatsheet_content(content)
    return jsonify(
        {
            "ok": True,
            "steps": review_quiz.steps_from_cheatsheet_sections(parsed.get("sections")),
            "trigger": parsed.get("trigger") or "",
            "rel": rel,
            "normalized_root": str(paths["project_root"]),
            "warnings": [],
            "info": [],
        }
    )


@app.post("/api/tags/quiz/list")
def api_tags_quiz_list():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = review_quiz.list_quiz_items(
            paths["project_root"],
            area=(payload.get("area") or "temp"),
            step_id=(payload.get("step_id") or ""),
            queue=(payload.get("queue") or ""),
            exts=_parse_exts(payload.get("exts")),
        )
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    except Exception as exc:
        return _json_error(f"Quiz Review scan failed: {exc}", 500, normalized_root=str(paths["project_root"]))
    for item in result.get("items") or []:
        item["image_url"] = url_for(
            "api_tags_image",
            folder=str(paths["project_root"]),
            area=result.get("area") or "temp",
            path=item.get("rel") or "",
        )
    result.update({"normalized_root": str(paths["project_root"]), "needs_init": False, "warnings": [], "info": []})
    return jsonify(result)


@app.post("/api/tags/quiz/save")
def api_tags_quiz_save():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = review_quiz.save_quiz_item(
            paths["project_root"],
            area=(payload.get("area") or "temp"),
            rel=(payload.get("rel") or ""),
            step_id=(payload.get("step_id") or ""),
            selected_tags=payload.get("selected_tags") or [],
            manual_tags=payload.get("manual_tags") if "manual_tags" in payload else None,
            not_applicable=_parse_bool(payload.get("not_applicable")),
            uncertain=_parse_bool(payload.get("uncertain")),
            uncertain_note=payload.get("uncertain_note") or "",
            mark_reviewed=_parse_bool(payload.get("mark_reviewed"), True),
            backup=_parse_bool(payload.get("backup"), True),
        )
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    except Exception as exc:
        return _json_error(f"Quiz Review save failed: {exc}", 500, normalized_root=str(paths["project_root"]))
    result.update({"normalized_root": str(paths["project_root"]), "needs_init": False, "info": []})
    return jsonify(result)


@app.post("/api/tags/quiz/restore")
def api_tags_quiz_restore():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = review_quiz.restore_quiz_item(
            paths["project_root"],
            area=(payload.get("area") or "temp"),
            rel=(payload.get("rel") or ""),
            tags=payload.get("tags") or [],
            metadata_item=payload.get("metadata") or {},
            had_txt=_parse_bool(payload.get("had_txt"), True),
        )
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    except Exception as exc:
        return _json_error(f"Quiz Review restore failed: {exc}", 500, normalized_root=str(paths["project_root"]))
    result.update({"normalized_root": str(paths["project_root"]), "needs_init": False, "info": []})
    return jsonify(result)


@app.post("/api/tags/assist/state")
def api_tags_assist_state():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    state = tagging_assist.load_state(paths["project_root"])
    return jsonify({"ok": True, "assist": state, "normalized_root": str(paths["project_root"]), "warnings": [], "info": []})


@app.post("/api/tags/assist/custom-tags")
def api_tags_assist_custom_tags():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    state = tagging_assist.set_custom_tags(paths["project_root"], payload.get("tags") or [])
    return jsonify({"ok": True, "assist": state, "normalized_root": str(paths["project_root"]), "warnings": [], "info": []})


@app.post("/api/tags/packs/list")
def api_tags_packs_list():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    result = tagging_assist.list_packs(
        paths["project_root"],
        segment_id=payload.get("segment_id") or "",
        show_all=_parse_bool(payload.get("show_all")),
    )
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/packs/save")
def api_tags_packs_save():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.upsert_pack(paths["project_root"], payload.get("pack") if isinstance(payload.get("pack"), dict) else payload)
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/packs/delete")
def api_tags_packs_delete():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.delete_pack(paths["project_root"], payload.get("id") or "")
    except ValueError as exc:
        return _json_error(str(exc), 404, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/packs/apply")
def api_tags_packs_apply():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.apply_pack(paths["project_root"], payload.get("id") or "", payload.get("current_tags") or [])
    except ValueError as exc:
        return _json_error(str(exc), 404, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/siblings/group")
def api_tags_siblings_group():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.upsert_sibling_group(paths["project_root"], payload.get("group") if isinstance(payload.get("group"), dict) else payload)
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/siblings/preview")
def api_tags_siblings_preview():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.sibling_preview(
            paths["project_root"],
            payload.get("area") or "temp",
            payload.get("source_rel") or "",
            payload.get("dest_rels") or [],
            payload.get("tags") or [],
            payload.get("mode") or "append",
        )
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/siblings/apply")
def api_tags_siblings_apply():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.sibling_apply(
            paths["project_root"],
            payload.get("area") or "temp",
            payload.get("source_rel") or "",
            payload.get("dest_rels") or [],
            payload.get("tags") or [],
            payload.get("mode") or "append",
        )
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/machine-suggestions")
def api_tags_machine_suggestions():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    if request.method == "POST":
        try:
            result = tagging_assist.list_machine_suggestions(paths["project_root"], payload.get("rel") or "")
        except ValueError as exc:
            return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
        result["normalized_root"] = str(paths["project_root"])
        return jsonify(result)


@app.post("/api/tags/machine-suggestions/store")
def api_tags_machine_suggestions_store():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.store_machine_suggestions(paths["project_root"], payload.get("rel") or "", payload.get("suggestions") or [], payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {})
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/machine-suggestions/ignore")
def api_tags_machine_suggestions_ignore():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.ignore_machine_suggestion(paths["project_root"], payload.get("rel") or "", payload.get("tag") or "")
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/lint")
def api_tags_lint():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    try:
        result = tagging_assist.lint_captions(
            paths["project_root"],
            area=payload.get("area") or "temp",
            severity=str(payload.get("severity") or ""),
            issue_type=str(payload.get("issue_type") or ""),
        )
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    result["normalized_root"] = str(paths["project_root"])
    return jsonify(result)


@app.post("/api/tags/lint/export")
def api_tags_lint_export():
    payload = request.get_json(silent=True) or {}
    report = payload.get("report") if isinstance(payload.get("report"), dict) else {"ok": True, "rows": []}
    fmt = str(payload.get("format") or "json").lower()
    text, mimetype = tagging_assist.export_lint(report, fmt)
    download_name = "caption_lint.csv" if fmt == "csv" else "caption_lint.json"
    return send_file(BytesIO(text.encode("utf-8")), as_attachment=True, download_name=download_name, mimetype=mimetype)


@app.get("/api/tagging-quiz/settings")
def api_tagging_quiz_settings_get():
    return jsonify({"ok": True, "settings": _review_quiz_tagging_settings(), "warnings": [], "info": []})


@app.post("/api/tagging-quiz/settings")
def api_tagging_quiz_settings_post():
    payload = request.get_json(silent=True) or {}
    try:
        saved = tag_editor.save_tagging_quiz_settings(payload.get("settings") if "settings" in payload else payload)
    except Exception as exc:
        return _json_error(f"Could not save Guided Tagging Flow settings: {exc}", 500)
    return jsonify({"ok": True, "settings": saved, "warnings": [], "info": ["Guided Tagging Flow settings saved"]})


@app.post("/api/tagging-quiz/cheatsheet/parse")
def api_tagging_quiz_cheatsheet_parse():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    result = tag_editor.parse_cheatsheet_file(paths["project_root"], payload.get("prompt_file") or "prompt.txt")
    code = 200 if result.get("ok") else 404
    result.setdefault("normalized_root", str(paths["project_root"]))
    result.setdefault("warnings", [])
    result.setdefault("info", [])
    return jsonify(result), code


@app.post("/api/tagging-quiz/cheatsheet/validate-danbooru")
def api_tagging_quiz_cheatsheet_validate_danbooru():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    parsed = tag_editor.parse_cheatsheet_file(paths["project_root"], payload.get("prompt_file") or "prompt.txt")
    if not parsed.get("ok"):
        parsed.setdefault("normalized_root", str(paths["project_root"]))
        parsed.setdefault("warnings", [])
        parsed.setdefault("info", [])
        return jsonify(parsed), 404

    try:
        max_tags = int(payload.get("max_tags") or 300)
    except Exception:
        max_tags = 300
    max_tags = max(1, min(500, max_tags))

    tag_sources: Dict[str, Dict[str, Any]] = {}

    def remember(raw_tag: Any, section_name: str) -> None:
        raw = str(raw_tag or "").strip()
        tag = danbooru_client.normalize_tag(raw)
        if not tag or len(tag) > 120:
            return
        item = tag_sources.setdefault(tag, {"raw": raw, "sections": []})
        if raw and raw not in item.setdefault("raw_variants", []):
            item["raw_variants"].append(raw)
        if section_name and section_name not in item["sections"]:
            item["sections"].append(section_name)

    for section in parsed.get("sections") or []:
        if not isinstance(section, dict):
            continue
        section_name = str(section.get("name") or section.get("category") or "Unsorted").strip() or "Unsorted"
        for raw_tag in section.get("tags") or []:
            remember(raw_tag, section_name)
        for group in section.get("conditionals") or []:
            for raw_tag in group or []:
                remember(raw_tag, section_name)

    tags = list(tag_sources.keys())[:max_tags]
    summaries: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}
    for idx in range(0, len(tags), 20):
        batch = tags[idx : idx + 20]
        batch_result = danbooru_client.lookup_tag_summaries(batch)
        if isinstance(batch_result.get("summaries"), dict):
            summaries.update(batch_result["summaries"])
        if isinstance(batch_result.get("errors"), dict):
            errors.update(batch_result["errors"])

    rows: List[Dict[str, Any]] = []
    counts = {"found": 0, "missing": 0, "deprecated": 0, "errors": len(errors), "checked": len(tags)}
    for tag in tags:
        source = tag_sources.get(tag) or {}
        summary = summaries.get(tag) or {
            "name": tag,
            "category": None,
            "category_name": "unknown",
            "post_count": 0,
            "found": False,
        }
        found = bool(summary.get("found"))
        deprecated = found and (
            summary.get("category") == 2 or str(summary.get("category_name") or "").lower() == "deprecated"
        )
        if found:
            counts["found"] += 1
        else:
            counts["missing"] += 1
        if deprecated:
            counts["deprecated"] += 1
        rows.append(
            {
                "tag": tag,
                "raw": source.get("raw") or tag,
                "raw_variants": source.get("raw_variants") or [],
                "sections": source.get("sections") or [],
                "found": found,
                "deprecated": deprecated,
                "category": summary.get("category"),
                "category_name": summary.get("category_name") or "unknown",
                "post_count": summary.get("post_count") or 0,
                "error": errors.get(tag) or "",
            }
        )

    truncated = len(tag_sources) > len(tags)
    warnings = []
    if truncated:
        warnings.append(f"Checked the first {len(tags)} unique tags out of {len(tag_sources)}.")
    if errors:
        warnings.append("Some Danbooru lookups failed; retry the check if the network is unstable.")
    return jsonify(
        {
            "ok": True,
            "rel": parsed.get("rel") or payload.get("prompt_file") or "prompt.txt",
            "trigger": parsed.get("trigger") or "",
            "total_tags": len(tag_sources),
            "checked_tags": len(tags),
            "truncated": truncated,
            "counts": counts,
            "tags": {row["tag"]: row for row in rows},
            "rows": rows,
            "errors": errors,
            "warnings": warnings,
            "info": [],
            "normalized_root": str(paths["project_root"]),
        }
    )


@app.get("/api/tagger-models")
def api_tagger_models():
    return jsonify({"ok": True, "models": tagger_model_manager.list_status(), "classifier": jio7_tags.status()})


@app.post("/api/tagger-models/install-local")
def api_tagger_models_install_local():
    payload = request.get_json(silent=True) or {}
    profile = str(payload.get("model_profile") or "").strip()
    source = str(payload.get("source_folder") or "").strip()
    if not profile or not source:
        return _json_error("model_profile and source_folder are required", 400)
    try:
        result = tagger_model_manager.install_from_local(profile, readable_path(source))
    except ValueError as exc:
        return _json_error(str(exc), 400)
    return jsonify(result), (200 if result.get("ok") else 400)


@app.post("/api/tagger-models/download")
def api_tagger_models_download():
    payload = request.get_json(silent=True) or {}
    try:
        result = tagger_model_manager.start_download(str(payload.get("model_profile") or ""))
    except ValueError as exc:
        return _json_error(str(exc), 400)
    return jsonify(result)


@app.get("/api/tagger-models/download/<job_id>")
def api_tagger_models_download_status(job_id: str):
    result = tagger_model_manager.download_status(job_id)
    return jsonify({"ok": bool(result), "job": result, "error": "Download job not found" if not result else ""}), (200 if result else 404)


@app.post("/api/tagging-quiz/suggestions/inspect")
def api_tagging_quiz_suggestions_inspect():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    try:
        result = context_suggestions.start_inspection(
            paths["project_root"],
            str(payload.get("model_profile") or context_suggestions.CAFORMER_PROFILE),
            str(payload.get("sensitivity") or "normal"),
            payload.get("segments") if isinstance(payload.get("segments"), list) else [],
        )
    except ValueError as exc:
        return _json_error(str(exc), 400, normalized_root=str(paths["project_root"]))
    return jsonify(result), (200 if result.get("ok") else 400)


@app.post("/api/tagging-quiz/suggestions/status")
def api_tagging_quiz_suggestions_status():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    result = context_suggestions.inspection_status(str(payload.get("job_id") or ""), paths["project_root"])
    return jsonify({"ok": True, "job": result})


@app.post("/api/tagging-quiz/suggestions/cancel")
def api_tagging_quiz_suggestions_cancel():
    payload = request.get_json(silent=True) or {}
    cancelled = context_suggestions.cancel_inspection(str(payload.get("job_id") or ""))
    return jsonify({"ok": cancelled, "error": "Active inspection job not found" if not cancelled else ""}), (200 if cancelled else 404)


@app.post("/api/tagging-quiz/suggestions/image")
def api_tagging_quiz_suggestions_image():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    result = context_suggestions.suggestions_for_image(
        paths["project_root"],
        str(payload.get("image_rel") or ""),
        expected_profile=str(payload.get("model_profile") or ""),
        expected_sensitivity=str(payload.get("sensitivity") or ""),
    )
    return jsonify(result), (200 if result.get("ok") else 400)


@app.post("/api/tagging-quiz/recommendations/build")
def api_tagging_quiz_recommendations_build():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    try:
        result = tag_editor.build_tagging_quiz_recommendations(
            paths["project_root"],
            payload.get("mapping_rows") or [],
            prompt_file=payload.get("prompt_file") or "prompt.txt",
            settings=_review_quiz_tagging_settings(),
        )
    except Exception as exc:
        return _json_error(f"Could not build recommendations: {exc}", 500, normalized_root=str(paths["project_root"]))
    return jsonify(result)


@app.post("/api/tagging-quiz/session/start")
def api_tagging_quiz_session_start():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    try:
        result = tag_editor.start_tagging_session(
            paths["project_root"],
            _parse_exts(payload.get("image_exts") or payload.get("exts")),
            mapping_rows=payload.get("mapping_rows") or [],
            session_defaults=payload.get("session_defaults") or {},
            recommendations=payload.get("recommendations") if isinstance(payload.get("recommendations"), dict) else None,
            recommendation_sources=payload.get("recommendation_sources") if isinstance(payload.get("recommendation_sources"), dict) else None,
            settings=_review_quiz_tagging_settings(),
            replace=True,
        )
    except Exception as exc:
        return _json_error(f"Could not start tagging session: {exc}", 500, normalized_root=str(paths["project_root"]))
    return jsonify(result)


@app.post("/api/tagging-quiz/session/load")
def api_tagging_quiz_session_load():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    result = tag_editor.load_tagging_session(paths["project_root"])
    code = 200 if result.get("ok") else 400
    return jsonify(result), code


@app.post("/api/tagging-quiz/session/save")
def api_tagging_quiz_session_save():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    result = tag_editor.save_tagging_session(paths["project_root"], payload.get("session") or {})
    code = 200 if result.get("ok") else 400
    return jsonify(result), code


@app.post("/api/tagging-quiz/image/save")
def api_tagging_quiz_image_save():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    result = tag_editor.save_tagging_quiz_image(
        paths["project_root"],
        payload.get("image_rel") or "",
        payload.get("segments") or {},
        session_payload=payload.get("session") if isinstance(payload.get("session"), dict) else None,
        backup=_parse_bool(payload.get("backup"), True),
    )
    code = 200 if result.get("ok") else 400
    return jsonify(result), code


@app.post("/api/tagging-quiz/session/delete")
def api_tagging_quiz_session_delete():
    payload = request.get_json(silent=True) or {}
    if not _parse_bool(payload.get("confirm")):
        return _json_error("confirm is required", 400)
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    return jsonify(tag_editor.delete_tagging_session(paths["project_root"]))


@app.post("/api/tagging-quiz/session/archive")
def api_tagging_quiz_session_archive():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_quiz_project_from_payload(payload)
    if error:
        return error
    result = tag_editor.archive_tagging_session(paths["project_root"])
    code = 200 if result.get("ok") else 400
    return jsonify(result), code


@app.post("/api/tags/project-state")
def api_tags_project_state():
    payload = request.get_json(silent=True) or {}
    folder = (payload.get("folder") or "").strip()
    if not folder:
        return _json_error("folder is required", 400)
    exts = _parse_exts(payload.get("exts"))
    multi_trigger_mode = _parse_bool(payload.get("multi_trigger_mode"), False)
    result = tag_editor.inspect_project_layout(readable_path(folder), exts, multi_trigger_mode=multi_trigger_mode)
    code = 200 if result.get("ok") else 400
    result.setdefault("normalized_root", result.get("project_root", ""))
    result.setdefault("warnings", [])
    result.setdefault("info", [])
    result.setdefault("needs_init", not bool(result.get("ready")))
    return jsonify(result), code


@app.post("/api/tags/project-init")
def api_tags_project_init():
    payload = request.get_json(silent=True) or {}
    folder = (payload.get("folder") or "").strip()
    if not folder:
        return _json_error("folder is required", 400)
    exts = _parse_exts(payload.get("exts"))
    multi_trigger_mode = _parse_bool(payload.get("multi_trigger_mode"), False)
    apply_changes = _parse_bool(payload.get("apply"))
    if not apply_changes:
        result = tag_editor.inspect_project_layout(readable_path(folder), exts, multi_trigger_mode=multi_trigger_mode)
        code = 200 if result.get("ok") else 400
        result.setdefault("normalized_root", result.get("project_root", ""))
        result.setdefault("warnings", [])
        result.setdefault("info", [])
        result["apply"] = False
        return jsonify(result), code
    result = tag_editor.initialize_project_layout(
        readable_path(folder),
        exts,
        create_prompt=True,
        tagging_quiz_settings=tag_editor.load_tagging_quiz_settings(),
        multi_trigger_mode=multi_trigger_mode,
    )
    code = 200 if result.get("ok") else 400
    result.setdefault("normalized_root", result.get("project_root", ""))
    result.setdefault("warnings", [])
    result.setdefault("info", [])
    result["apply"] = True
    return jsonify(result), code


@app.post("/api/trigger-safety/check")
def api_trigger_safety_check():
    payload = request.get_json(silent=True) or {}
    try:
        result = trigger_safety.scan_trigger_payload(
            payload,
            online_poi=_parse_bool(payload.get("online_poi"), True),
        )
    except Exception as exc:
        return _json_error(f"Trigger safety check failed: {exc}", 500)
    result.setdefault("warnings", [])
    result.setdefault("info", [])
    return jsonify(result), 200


@app.post("/api/trigger-safety/blacklist/add")
def api_trigger_safety_blacklist_add():
    payload = request.get_json(silent=True) or {}
    term = str(payload.get("term") or "").strip()
    if not term:
        return _json_error("term is required", 400)
    try:
        result = trigger_safety.add_blacklist_entry(
            term=term,
            reason=str(payload.get("reason") or "").strip() or "Flagged by CivitAI",
            category=str(payload.get("category") or "poi").strip() or "poi",
            severity=str(payload.get("severity") or "block").strip() or "block",
            match_mode=str(payload.get("match_mode") or "compact_contains").strip() or "compact_contains",
        )
    except Exception as exc:
        return _json_error(f"Blacklist update failed: {exc}", 500)
    code = 200 if result.get("ok") else 400
    result.setdefault("warnings", [])
    result.setdefault("info", [])
    return jsonify(result), code


@app.get("/api/trigger-safety/blacklist/meta")
def api_trigger_safety_blacklist_meta():
    try:
        payload = trigger_safety.load_blacklist()
    except Exception as exc:
        return _json_error(f"Blacklist metadata failed: {exc}", 500)
    entries = payload.get("entries") or []
    return jsonify({
        "ok": True,
        "entry_count": len(entries),
        "updated_at": payload.get("updated_at") or 0,
        "recent_entries": entries[-5:],
        "warnings": payload.get("_warnings") or [],
        "info": payload.get("_info") or [],
    })


@app.post("/api/tags/database-to-temp")
def api_tags_database_to_temp():
    payload = request.get_json(silent=True) or {}
    folder = (payload.get("folder") or "").strip()
    srcs = payload.get("srcs")
    if not folder:
        return _json_error("folder is required", 400)
    if not isinstance(srcs, list) or not srcs:
        return _json_error("srcs must be a non-empty list", 400)
    result = tag_editor.move_database_files_to_temp(readable_path(folder), [str(item or "") for item in srcs])
    code = 200 if result.get("ok") or result.get("moved") else 400
    result.setdefault("normalized_root", result.get("project_root", ""))
    return jsonify(result), code


@app.post("/api/tags/dataset-zip")
def api_tags_dataset_zip():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    result = tag_editor.export_dataset_zip(paths["project_root"])
    code = 200 if result.get("ok") else 400
    result.setdefault("normalized_root", str(paths["project_root"]))
    result.setdefault("needs_init", False)
    result.setdefault("warnings", [])
    result.setdefault("info", [])
    if result.get("ok") and result.get("zip_name"):
        result["download_url"] = url_for(
            "api_tags_dataset_zip_download",
            folder=str(paths["project_root"]),
            name=result["zip_name"],
        )
    return jsonify(result), code


@app.get("/api/tags/dataset-zip/download")
def api_tags_dataset_zip_download():
    paths, error = _resolve_project_root_from_payload({"folder": request.args.get("folder", "")})
    if error:
        return error
    result = tag_editor.resolve_dataset_zip_download(
        paths["project_root"],
        request.args.get("name", ""),
    )
    if not result.get("ok"):
        return _json_error(result.get("error") or "Dataset ZIP not found", int(result.get("status") or 400))
    return send_file(
        result["path"],
        as_attachment=True,
        download_name=result["name"],
        mimetype="application/zip",
    )


@app.post("/api/tags/temp-move-all")
def api_tags_temp_move_all():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    root = paths["dataset_root"]
    temp_dir = paths["temp_root"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)
    if not temp_dir.exists() or not temp_dir.is_dir():
        return _json_error("_temp folder not found", 404, normalized_root=str(paths["project_root"]), needs_init=True)

    exts = _parse_exts(payload.get("exts"))
    extset = {ext.lower() for ext in exts or []}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst_dir, dst_renamed = _next_unique_dir(root, f"_moved_{stamp}")
    try:
        dst_dir.mkdir(parents=True, exist_ok=False)
    except Exception as exc:
        return _json_error(f"Failed to create destination folder: {exc}", 500, normalized_root=str(paths["project_root"]))

    image_files = []
    for path in temp_dir.rglob("*"):
        if not path.is_file():
            continue
        if extset and path.suffix.lower() in extset:
            image_files.append(path)
    image_files.sort(key=lambda p: _rel_to_root(root, p).lower())

    moved: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    collisions: List[str] = []
    logs: List[str] = [
        f"[move-all] source _temp: {temp_dir}",
        f"[move-all] destination: {dst_dir}",
    ]
    if dst_renamed:
        logs.append(f"[move-all] destination renamed to avoid collision: {dst_dir.name}")

    moved_images = 0
    moved_txt = 0
    moved_other = 0

    for src_path in image_files:
        src_rel = _rel_to_root(root, src_path)
        had_txt = src_path.with_suffix(".txt").exists()
        rel_parent = src_path.parent.relative_to(temp_dir)
        dst_parent = dst_dir if rel_parent == Path(".") else dst_dir / rel_parent
        try:
            dst_parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            errors.append({"src": src_rel, "error": f"Cannot create destination folder: {exc}"})
            continue
        dst_rel = _rel_to_root(root, dst_parent)
        result, code = _move_file_with_sidecars(root, src_rel, dst_rel)
        if code == 200 and result.get("ok"):
            moved_images += 1
            if had_txt:
                moved_txt += 1
            dst_rel_file = result.get("rel") or src_rel
            if Path(dst_rel_file).name != Path(src_rel).name:
                collisions.append(f"{src_rel} -> {dst_rel_file}")
            moved.append(
                {
                    "src": src_rel,
                    "rel": dst_rel_file,
                    "moved": bool(result.get("moved", True)),
                    "warnings": result.get("warnings") or [],
                }
            )
            logs.append(f"[move-all] moved image: {src_rel} -> {dst_rel_file}")
            for warn in result.get("warnings") or []:
                logs.append(f"[move-all][warn] {warn}")
        else:
            error_msg = result.get("error") or f"HTTP {code}"
            errors.append({"src": src_rel, "error": error_msg})
            logs.append(f"[move-all][error] {src_rel}: {error_msg}")

    # Move remaining non-image files so _temp contents are fully moved out.
    remaining_files = [p for p in temp_dir.rglob("*") if p.is_file()]
    remaining_files.sort(key=lambda p: _rel_to_root(root, p).lower())
    for src_path in remaining_files:
        src_rel = _rel_to_root(root, src_path)
        rel_parent = src_path.parent.relative_to(temp_dir)
        dst_parent = dst_dir if rel_parent == Path(".") else dst_dir / rel_parent
        try:
            dst_parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            errors.append({"src": src_rel, "error": f"Cannot create destination folder: {exc}"})
            logs.append(f"[move-all][error] {src_rel}: cannot create destination folder: {exc}")
            continue
        dst_path, renamed = _next_available_file(dst_parent, src_path.name)
        try:
            shutil.move(str(src_path), str(dst_path))
        except Exception as exc:
            errors.append({"src": src_rel, "error": str(exc)})
            logs.append(f"[move-all][error] {src_rel}: {exc}")
            continue
        moved_other += 1
        if src_path.suffix.lower() == ".txt":
            moved_txt += 1
        dst_rel_file = _rel_to_root(root, dst_path)
        moved.append({"src": src_rel, "rel": dst_rel_file, "moved": True, "warnings": []})
        logs.append(f"[move-all] moved file: {src_rel} -> {dst_rel_file}")
        if renamed:
            collisions.append(f"{src_rel} -> {dst_rel_file}")

    _remove_empty_dirs(temp_dir, keep=temp_dir)
    skipped = [_rel_to_root(root, p) for p in temp_dir.rglob("*") if p.is_file()]
    logs.append(f"[move-all] images moved: {moved_images}")
    logs.append(f"[move-all] txt moved: {moved_txt}")
    logs.append(f"[move-all] other files moved: {moved_other}")
    logs.append(f"[move-all] collisions/renamed: {len(collisions)}")
    logs.append(f"[move-all] skipped files: {len(skipped)}")
    logs.append(f"[move-all] errors: {len(errors)}")

    return jsonify(
        {
            "ok": len(errors) == 0,
            "moved": moved,
            "errors": errors,
            "collisions": collisions,
            "skipped": skipped,
            "destination": _rel_to_root(root, dst_dir),
            "source_temp": str(temp_dir),
            "moved_images": moved_images,
            "moved_txt": moved_txt,
            "moved_other": moved_other,
            "logs": logs,
            "normalized_root": str(paths["project_root"]),
            "needs_init": False,
            "warnings": [],
            "info": [],
        }
    )


@app.post("/api/tags/scan")
def api_tags_scan():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    exts = _parse_exts(payload.get("exts"))
    recursive = _parse_bool(payload.get("recursive"))
    area = (payload.get("area") or "temp").strip().lower()
    if area == "database":
        folder = paths["database_root"]
    elif area == "dataset":
        folder = paths["dataset_root"]
    else:
        folder = paths["temp_root"]
    result = tag_editor.scan_tags(folder, exts, recursive=recursive)
    result.update(
        {
            "area": area,
            "normalized_root": str(paths["project_root"]),
            "needs_init": False,
            "warnings": [],
            "info": [],
        }
    )
    code = 200 if result.get("ok") else 400
    return jsonify(result), code


@app.post("/api/tags/images")
def api_tags_images():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    exts = _parse_exts(payload.get("exts"))
    recursive = _parse_bool(payload.get("recursive"))
    area = (payload.get("area") or "database").strip().lower()
    include_temp = _parse_bool(payload.get("include_temp"), True)
    limit = _parse_int(payload.get("limit"), 80)
    if limit <= 0:
        limit = 80
    limit = max(1, min(500, limit))
    tag_limit = _parse_int(payload.get("tag_limit"), 200)
    tag_limit = max(10, min(2000, tag_limit))
    if area == "dataset":
        result = tag_editor.list_dataset_images(
            paths["project_root"],
            exts,
            recursive=recursive,
            limit=limit,
            tag_limit=tag_limit,
            include_temp=include_temp,
        )
    elif area == "temp":
        result = tag_editor.list_temp_images(paths["project_root"], exts, recursive=recursive, limit=limit, tag_limit=tag_limit)
    else:
        result = tag_editor.list_database_images(paths["project_root"], exts, recursive=recursive, limit=limit, tag_limit=tag_limit)
    result.setdefault("normalized_root", str(paths["project_root"]))
    result.setdefault("needs_init", False)
    result.setdefault("warnings", [])
    result.setdefault("info", [])
    code = 200 if result.get("ok") else 400
    return jsonify(result), code


@app.post("/api/tags/tag-remove")
def api_tags_tag_remove():
    payload = request.get_json(silent=True) or {}
    rel = (payload.get("rel") or "").strip()
    tag = (payload.get("tag") or "").strip()
    backup = _parse_bool(payload.get("backup"), True)
    area = (payload.get("area") or "temp").strip().lower()
    if not rel or not tag:
        return _json_error("folder, rel, and tag are required", 400)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    if area != "dataset":
        rel_norm = rel.replace("\\", "/").lstrip("/")
        if rel_norm.lower().startswith("_temp/"):
            rel = rel_norm[6:]
    base_root = paths["temp_root"] if area != "dataset" else paths["dataset_root"]
    target = _resolve_rel_under(base_root, rel)
    if not target or not target.exists() or not target.is_file():
        return _json_error("File not found", 404, normalized_root=str(paths["project_root"]))
    txt_path = target if target.suffix.lower() == ".txt" else target.with_suffix(".txt")
    if not txt_path.exists():
        return _json_error("Missing .txt", 400, normalized_root=str(paths["project_root"]))
    trigger = tag_editor.extract_trigger_word(paths["prompt_path"])
    result = tag_editor.remove_tag(
        txt_path,
        tag,
        backup=backup,
        protected_literals=[trigger] if trigger else [],
    )
    if not result.get("ok"):
        return _json_error(result.get("error") or "Remove failed", 400, normalized_root=str(paths["project_root"]))
    return jsonify(
        {
            "ok": True,
            "rel": _rel_to_root(base_root, target),
            "tag": tag,
            "removed": bool(result.get("removed")),
            "tags": result.get("tags") or [],
            "normalized_root": str(paths["project_root"]),
            "needs_init": False,
            "warnings": [],
            "info": [],
        }
    )


@app.post("/api/tags/tag-add")
def api_tags_tag_add():
    payload = request.get_json(silent=True) or {}
    rel = (payload.get("rel") or "").strip()
    raw_tags = payload.get("tags")
    backup = _parse_bool(payload.get("backup"), True)
    create_missing_txt = _parse_bool(payload.get("create_missing_txt"), True)
    area = (payload.get("area") or "temp").strip().lower()
    if not rel:
        return _json_error("folder and rel are required", 400)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    if area != "dataset":
        rel_norm = rel.replace("\\", "/").lstrip("/")
        if rel_norm.lower().startswith("_temp/"):
            rel = rel_norm[6:]
    base_root = paths["temp_root"] if area != "dataset" else paths["dataset_root"]
    target = _resolve_rel_under(base_root, rel)
    if not target or not target.exists() or not target.is_file():
        return _json_error("File not found", 404, normalized_root=str(paths["project_root"]))
    txt_path = target if target.suffix.lower() == ".txt" else target.with_suffix(".txt")

    tags = parse_tag_list(raw_tags) if raw_tags is not None else []
    trigger = tag_editor.extract_trigger_word(paths["prompt_path"])
    result = tag_editor.add_tags(
        txt_path,
        tags,
        backup=backup,
        create_missing_txt=create_missing_txt,
        protected_literals=[trigger] if trigger else [],
    )
    if not result.get("ok"):
        return _json_error(result.get("error") or "Add failed", 400, normalized_root=str(paths["project_root"]))
    return jsonify(
        {
            "ok": True,
            "rel": _rel_to_root(base_root, target),
            "tags": result.get("tags") or [],
            "added": result.get("added") or [],
            "created": bool(result.get("created")),
            "changed": bool(result.get("changed")),
            "normalized_root": str(paths["project_root"]),
            "needs_init": False,
            "warnings": [],
            "info": [],
        }
    )


@app.post("/api/tags/cheatsheet")
def api_tags_cheatsheet():
    payload = request.get_json(silent=True) or {}
    rel = (payload.get("rel") or "").strip()
    if not rel:
        return _json_error("folder and rel are required", 400)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    root = paths["project_root"]
    target = _resolve_rel_under(root, rel)
    if (not target or not target.exists() or not target.is_file()) and paths["dataset_root"].exists():
        target = _resolve_rel_under(paths["dataset_root"], rel)
    if not target or not target.exists() or not target.is_file():
        return _json_error("Cheat sheet file not found", 404, normalized_root=str(root))
    if target.suffix.lower() != ".txt":
        return _json_error("Cheat sheet must be a .txt file", 400, normalized_root=str(root))
    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            content = target.read_text(encoding="utf-8-sig")
        except Exception as exc:
            return _json_error(str(exc), 500, normalized_root=str(root))
    except Exception as exc:
        return _json_error(str(exc), 500, normalized_root=str(root))
    parsed = _parse_cheatsheet_content(content)
    rel_out = rel.replace("\\", "/").lstrip("/")
    return jsonify(
        {
            "ok": True,
            "rel": rel_out or _rel_to_root(root, target),
            "content": content,
            "trigger": parsed.get("trigger") or "",
            "sections": parsed.get("sections") or [],
            "tags": parsed.get("tags") or [],
            "normalized_root": str(root),
            "needs_init": False,
            "warnings": [],
            "info": [],
        }
    )


@app.get("/api/tags/image")
def api_tags_image():
    folder = (request.args.get("folder") or "").strip()
    rel = (request.args.get("path") or "").strip()
    area = (request.args.get("area") or "database").strip().lower()
    if not folder or not rel:
        return _json_error("folder and path are required", 400)
    resolved = tag_editor.resolve_image_path(readable_path(folder), rel, area=area)
    if not resolved.get("ok"):
        return _json_error(resolved.get("error") or "Invalid path", 400, normalized_root=resolved.get("project_root", ""))
    root = resolved["root"]
    target = resolved["target"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Folder not found: {root}", 400, normalized_root=resolved.get("project_root", ""))
    if not target or not target.exists() or not target.is_file():
        return _json_error("File not found", 404, normalized_root=resolved.get("project_root", ""))
    return send_file(target, conditional=True)


from services.photo_studio import register_photo_studio
register_photo_studio(app, _is_allowed_path, WORK_DIR, PRESET_FILES)


@app.get("/api/batch-adjust/list-images")
def api_batch_adjust_list_images():
    folder = (request.args.get("folder") or "").strip()
    recursive = _parse_bool(request.args.get("recursive"), True)
    limit = _parse_int(request.args.get("limit"), 400)
    limit = max(1, min(2000, limit))
    root = readable_path(folder) if folder else readable_path(WORK_DIR)

    if not _is_allowed_path(root):
        return jsonify({"ok": False, "error": f"Path is outside allowed roots: {root}"}), 403
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400

    images = blur_brush.list_images(root, recursive=recursive, exts=sorted(BATCH_ADJUST_IMAGE_EXTS))
    return jsonify(
        {
            "ok": True,
            "folder": str(root),
            "recursive": recursive,
            "total": len(images),
            "returned": min(len(images), limit),
            "images": images[:limit],
        }
    )


@app.post("/api/batch-adjust/preview")
def api_batch_adjust_preview():
    payload = request.get_json(silent=True) or {}
    folder = (payload.get("folder") or "").strip()
    rel = (payload.get("rel") or payload.get("path") or "").strip()
    preview_max_side = _parse_int(payload.get("preview_max_side"), 960)
    preview_max_side = max(128, min(2048, preview_max_side))

    if not rel:
        return jsonify({"ok": False, "error": "rel is required"}), 400
    if _bad_rel(rel):
        return jsonify({"ok": False, "error": "Invalid path"}), 400

    root = readable_path(folder) if folder else readable_path(WORK_DIR)
    if not _is_allowed_path(root):
        return jsonify({"ok": False, "error": f"Path is outside allowed roots: {root}"}), 403
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400

    target = _safe_child(root, rel)
    if not target or not target.exists() or not target.is_file():
        return jsonify({"ok": False, "error": "File not found"}), 404
    if target.suffix.lower() not in BATCH_ADJUST_IMAGE_EXTS:
        return jsonify({"ok": False, "error": "Unsupported image format"}), 400

    cfg = _parse_batch_adjust_cfg(payload)
    try:
        with Image.open(target) as src:
            out = apply_preset(src.convert("RGB"), cfg)
            w, h = out.size
            long_side = max(w, h)
            if long_side > preview_max_side:
                scale = float(preview_max_side) / float(long_side)
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                try:
                    resample = Image.Resampling.LANCZOS
                except Exception:
                    resample = Image.LANCZOS
                out = out.resize((nw, nh), resample=resample)

            buf = BytesIO()
            out.save(buf, "JPEG", quality=92, optimize=True)
            payload_bytes = buf.getvalue()
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    resp = send_file(
        BytesIO(payload_bytes),
        mimetype="image/jpeg",
        conditional=False,
        download_name="batch_adjust_preview.jpg",
    )
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/blur_brush/list-images")
def api_blur_brush_list_images():
    folder = (request.args.get("folder") or "").strip()
    recursive = _parse_bool(request.args.get("recursive"), True)
    exts = _parse_exts(request.args.get("exts"))
    if not folder:
        return jsonify({"ok": False, "error": "folder is required"}), 400
    root = readable_path(folder)
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400
    images = blur_brush.list_images(root, recursive=recursive, exts=exts)
    return jsonify({"ok": True, "folder": str(root), "total": len(images), "images": images})


@app.get("/api/blur_brush/image")
def api_blur_brush_image():
    folder = (request.args.get("folder") or "").strip()
    rel = (request.args.get("path") or request.args.get("rel") or "").strip()
    if not folder or not rel:
        return jsonify({"ok": False, "error": "folder and path are required"}), 400
    if _bad_rel(rel):
        return jsonify({"ok": False, "error": "Invalid path"}), 400

    root = readable_path(folder)
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400
    target = _safe_child(root, rel)
    if not target or not target.exists() or not target.is_file():
        return jsonify({"ok": False, "error": "File not found"}), 404
    return send_file(target, conditional=True)


@app.post("/api/blur_brush/apply")
def api_blur_brush_apply():
    payload = request.get_json(silent=True) or {}
    folder = (payload.get("folder") or "").strip()
    rel = (payload.get("rel") or payload.get("rel_image_path") or "").strip()
    mask_png_base64 = (payload.get("mask_png_base64") or "").strip()
    mode = (payload.get("mode") or "blur").strip().lower()
    strength = _parse_int(payload.get("strength"), 12)
    feather = _parse_int(payload.get("feather"), 0)
    backup = _parse_bool(payload.get("backup"), True)
    output_mode = (payload.get("output_mode") or "overwrite").strip().lower()

    if not folder or not rel:
        return jsonify({"ok": False, "error": "folder and rel are required"}), 400
    if not mask_png_base64:
        return jsonify({"ok": False, "error": "mask_png_base64 is required"}), 400
    if _bad_rel(rel):
        return jsonify({"ok": False, "error": "Invalid path"}), 400

    root = readable_path(folder)
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400
    target = _safe_child(root, rel)
    if not target or not target.exists() or not target.is_file():
        return jsonify({"ok": False, "error": "File not found"}), 404

    result = blur_brush.apply_brush_effect(
        image_path=target,
        mask_png_base64=mask_png_base64,
        mode=mode,
        strength=strength,
        feather=feather,
        backup=backup,
        output_mode=output_mode,
    )
    if not result.get("ok"):
        return jsonify({"ok": False, "error": result.get("error") or "Apply failed", "log": result.get("log") or []}), 400

    saved_path = result.get("saved_path")
    backup_path = result.get("backup_path")
    saved_rel = ""
    backup_rel = ""
    if isinstance(saved_path, Path):
        try:
            saved_rel = _rel_to_root(root, saved_path)
        except Exception:
            saved_rel = str(saved_path)
    if isinstance(backup_path, Path):
        try:
            backup_rel = _rel_to_root(root, backup_path)
        except Exception:
            backup_rel = str(backup_path)

    return jsonify(
        {
            "ok": True,
            "saved": saved_rel,
            "backup": backup_rel,
            "mode": result.get("mode"),
            "strength": result.get("strength"),
            "feather": result.get("feather"),
            "output_mode": result.get("output_mode"),
            "log": result.get("log") or [],
        }
    )


@app.get("/api/tags/glossary")
def api_tags_glossary_get():
    return jsonify({"ok": True, "glossary": _load_tag_editor_glossary()})


@app.post("/api/tags/glossary")
def api_tags_glossary_save():
    payload = request.get_json(silent=True) or {}
    try:
        saved = _save_tag_editor_glossary(payload.get("glossary"))
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify({"ok": True, "glossary": saved})


@app.post("/api/blur_brush/preview")
def api_blur_brush_preview():
    payload = request.get_json(silent=True) or {}
    folder = (payload.get("folder") or "").strip()
    rel = (payload.get("rel") or payload.get("rel_image_path") or "").strip()
    mask_png_base64 = (payload.get("mask_png_base64") or "").strip()
    mode = (payload.get("mode") or "blur").strip().lower()
    strength = _parse_int(payload.get("strength"), 12)
    feather = _parse_int(payload.get("feather"), 0)
    preview_width = _parse_int(payload.get("preview_width"), 0)
    preview_height = _parse_int(payload.get("preview_height"), 0)

    if not folder or not rel:
        return jsonify({"ok": False, "error": "folder and rel are required"}), 400
    if not mask_png_base64:
        return jsonify({"ok": False, "error": "mask_png_base64 is required"}), 400
    if _bad_rel(rel):
        return jsonify({"ok": False, "error": "Invalid path"}), 400

    root = readable_path(folder)
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400
    target = _safe_child(root, rel)
    if not target or not target.exists() or not target.is_file():
        return jsonify({"ok": False, "error": "File not found"}), 404

    preview_size = None
    if preview_width > 0 and preview_height > 0:
        preview_size = (preview_width, preview_height)

    result = blur_brush.preview_brush_effect(
        image_path=target,
        mask_png_base64=mask_png_base64,
        mode=mode,
        strength=strength,
        feather=feather,
        preview_size=preview_size,
    )
    if not result.get("ok"):
        return jsonify({"ok": False, "error": result.get("error") or "Preview failed", "log": result.get("log") or []}), 400

    preview_bytes = result.get("preview_bytes")
    if not isinstance(preview_bytes, (bytes, bytearray)) or not preview_bytes:
        return jsonify({"ok": False, "error": "Invalid preview bytes"}), 500

    preview_mime = str(result.get("preview_mime") or "image/png")
    resp = send_file(BytesIO(preview_bytes), mimetype=preview_mime, conditional=False, download_name="brush_preview.png")
    resp.headers["Cache-Control"] = "no-store"
    return resp




@app.get("/api/color_brush/list-images")
def api_color_brush_list_images():
    folder = (request.args.get("folder") or "").strip()
    recursive = _parse_bool(request.args.get("recursive"), True)
    exts = _parse_exts(request.args.get("exts"))
    if not folder:
        return jsonify({"ok": False, "error": "folder is required"}), 400

    root = readable_path(folder)
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400

    images = color_brush.list_images(root, recursive=recursive, exts=exts)
    return jsonify({"ok": True, "folder": str(root), "total": len(images), "images": images})


@app.get("/api/color_brush/image")
def api_color_brush_image():
    folder = (request.args.get("folder") or "").strip()
    rel = (request.args.get("path") or "").strip()
    if not folder or not rel:
        return jsonify({"ok": False, "error": "folder and path are required"}), 400
    if _bad_rel(rel):
        return jsonify({"ok": False, "error": "Invalid path"}), 400

    root = readable_path(folder)
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400
    target = _safe_child(root, rel)
    if not target or not target.exists() or not target.is_file():
        return jsonify({"ok": False, "error": "File not found"}), 404
    if target.suffix.lower() not in color_brush.IMG_EXTS:
        return jsonify({"ok": False, "error": "Unsupported image extension"}), 400

    return send_file(target, conditional=True)


@app.post("/api/color_brush/apply")
def api_color_brush_apply():
    payload = request.get_json(silent=True) or {}
    folder = (payload.get("folder") or "").strip()
    rel = (payload.get("rel") or payload.get("rel_image_path") or "").strip()
    paint_png_base64 = (payload.get("paint_png_base64") or "").strip()
    backup = _parse_bool(payload.get("backup"), True)
    output_mode = (payload.get("output_mode") or "copy").strip().lower()
    action_count = max(0, _parse_int(payload.get("action_count"), 0))

    if not folder or not rel:
        return jsonify({"ok": False, "error": "folder and rel are required"}), 400
    if not paint_png_base64:
        return jsonify({"ok": False, "error": "paint_png_base64 is required"}), 400
    if _bad_rel(rel):
        return jsonify({"ok": False, "error": "Invalid path"}), 400

    root = readable_path(folder)
    if not root.exists() or not root.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {root}"}), 400
    target = _safe_child(root, rel)
    if not target or not target.exists() or not target.is_file():
        return jsonify({"ok": False, "error": "File not found"}), 404
    if target.suffix.lower() not in color_brush.IMG_EXTS:
        return jsonify({"ok": False, "error": "Unsupported image extension"}), 400

    result = color_brush.apply_color_paint(
        image_path=target,
        paint_png_base64=paint_png_base64,
        backup=backup,
        output_mode=output_mode,
        action_count=action_count,
    )
    if not result.get("ok"):
        return jsonify({"ok": False, "error": result.get("error") or "Apply failed", "log": result.get("log") or []}), 400

    saved_path = result.get("saved_path")
    backup_path = result.get("backup_path")
    saved_rel = _rel_to_root(root, saved_path) if isinstance(saved_path, Path) else ""
    backup_rel = _rel_to_root(root, backup_path) if isinstance(backup_path, Path) else ""
    return jsonify({
        "ok": True,
        "saved": saved_rel,
        "backup": backup_rel,
        "output_mode": result.get("output_mode"),
        "log": result.get("log") or [],
    })


@app.post("/api/tags/upload")
def api_tags_upload():
    folder = (request.form.get("folder") or "").strip()
    if not folder:
        return _json_error("folder is required", 400)
    paths = _project_paths(folder)
    root = paths["dataset_root"]
    if not paths["project_root"].exists() or not paths["project_root"].is_dir():
        return _json_error(f"Project root not found: {paths['project_root']}", 400, normalized_root=str(paths["project_root"]), needs_init=True)
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)

    requested_exts = _parse_exts(request.form.get("exts"))
    allowed = {e.lower() for e in requested_exts if e.lower() in SERVER_UPLOAD_IMAGE_EXTS}
    if not allowed:
        allowed = set(SERVER_UPLOAD_IMAGE_EXTS)
    allowed.add(".txt")

    saved = []
    skipped = []
    errors = []

    def _unique_dest(name: str) -> Path:
        base = Path(name).stem
        suffix = Path(name).suffix
        candidate = root / name
        bump = 1
        while candidate.exists():
            candidate = root / f"{base}_{bump}{suffix}"
            bump += 1
        return candidate

    for f in request.files.getlist("files"):
        filename = Path(f.filename or "").name
        if not filename:
            continue
        suffix = Path(filename).suffix.lower()
        if suffix not in allowed:
            skipped.append(filename)
            continue
        try:
            dest = _unique_dest(filename)
            f.save(str(dest))
            saved.append(dest.name)
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    return jsonify({"ok": True, "saved": saved, "skipped": skipped, "errors": errors, "normalized_root": str(paths["project_root"]), "needs_init": False})


@app.post("/api/tags/dirs")
def api_tags_dirs():
    payload = request.get_json(silent=True) or {}
    rel = (payload.get("rel") or "").strip()
    hide_temp = _parse_bool(payload.get("hide_temp"), True)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    root = paths["dataset_root"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)
    if _bad_rel(rel):
        return _json_error("Invalid path", 400, normalized_root=str(paths["project_root"]))
    target = _safe_child_or_root(root, rel)
    if not target or not target.exists() or not target.is_dir():
        return _json_error("Path not found", 404, normalized_root=str(paths["project_root"]))

    dirs = []
    try:
        for d in sorted([x for x in target.iterdir() if x.is_dir()], key=lambda x: x.name.lower()):
            if hide_temp and d.name.lower() == "_temp":
                continue
            try:
                has_children = any(p.is_dir() for p in d.iterdir())
            except Exception:
                has_children = False
            dirs.append({"name": d.name, "rel": _rel_to_root(root, d), "has_children": has_children})
    except Exception as exc:
        return _json_error(str(exc), 500, normalized_root=str(paths["project_root"]))
    return jsonify({"ok": True, "root": str(root), "rel": rel, "dirs": dirs, "normalized_root": str(paths["project_root"]), "needs_init": False, "warnings": [], "info": []})


@app.post("/api/tags/mkdir")
def api_tags_mkdir():
    payload = request.get_json(silent=True) or {}
    rel = (payload.get("rel") or "").strip()
    if not rel:
        return _json_error("folder and rel are required", 400)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    if _bad_rel(rel):
        return _json_error("Invalid path", 400, normalized_root=str(paths["project_root"]))
    root = paths["dataset_root"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)
    target = _safe_child(root, rel)
    if not target:
        return _json_error("Invalid path", 400, normalized_root=str(paths["project_root"]))
    if target.exists():
        return _json_error("Folder already exists", 400, normalized_root=str(paths["project_root"]))
    try:
        target.mkdir(parents=True, exist_ok=False)
    except Exception as exc:
        return _json_error(str(exc), 500, normalized_root=str(paths["project_root"]))
    return jsonify({"ok": True, "rel": _rel_to_root(root, target), "normalized_root": str(paths["project_root"]), "needs_init": False, "warnings": [], "info": []})


@app.post("/api/tags/rmdir")
def api_tags_rmdir():
    payload = request.get_json(silent=True) or {}
    rel = (payload.get("rel") or "").strip()
    force = _parse_bool(payload.get("force"))
    if not rel:
        return _json_error("folder and rel are required", 400)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    if _bad_rel(rel):
        return _json_error("Invalid path", 400, normalized_root=str(paths["project_root"]))
    root = paths["dataset_root"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)
    target = _safe_child(root, rel)
    if not target or not target.exists() or not target.is_dir():
        return _json_error("Folder not found", 404, normalized_root=str(paths["project_root"]))
    if target == root:
        return _json_error("Cannot delete root folder", 400, normalized_root=str(paths["project_root"]))

    try:
        if not force:
            if any(target.iterdir()):
                return _json_error("Folder not empty", 400, normalized_root=str(paths["project_root"]), needs_force=True)
            target.rmdir()
        else:
            shutil.rmtree(target)
    except Exception as exc:
        return _json_error(str(exc), 500, normalized_root=str(paths["project_root"]))
    return jsonify({"ok": True, "normalized_root": str(paths["project_root"]), "needs_init": False, "warnings": [], "info": []})


@app.post("/api/tags/cleanup-subdirs")
def api_tags_cleanup_subdirs():
    payload = request.get_json(silent=True) or {}
    keep_temp = _parse_bool(payload.get("keep_temp"), True)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    root = paths["dataset_root"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)

    top_dirs: List[Path] = []
    try:
        for entry in sorted([x for x in root.iterdir() if x.is_dir()], key=lambda x: x.name.lower()):
            if keep_temp and entry.name.lower() == "_temp":
                continue
            top_dirs.append(entry)
    except Exception as exc:
        return _json_error(str(exc), 500, normalized_root=str(paths["project_root"]))

    blocked: List[str] = []
    removable: List[Path] = []
    for folder in top_dirs:
        rel = _rel_to_root(root, folder)
        try:
            has_files = any(p.is_file() for p in folder.rglob("*"))
        except Exception as exc:
            return _json_error(str(exc), 500, normalized_root=str(paths["project_root"]))
        if has_files:
            blocked.append(rel)
        else:
            removable.append(folder)

    if blocked:
        return jsonify(
            {
                "ok": True,
                "cleaned": False,
                "removed": [],
                "blocked": blocked,
                "warning": "Some folders contain files. Cleanup was not applied.",
                "normalized_root": str(paths["project_root"]),
                "needs_init": False,
                "warnings": [],
                "info": [],
            }
        )

    removed: List[str] = []
    for folder in removable:
        rel = _rel_to_root(root, folder)
        try:
            shutil.rmtree(folder)
            removed.append(rel)
        except Exception as exc:
            return _json_error(str(exc), 500, normalized_root=str(paths["project_root"]))

    return jsonify(
        {
            "ok": True,
            "cleaned": True,
            "removed": removed,
            "blocked": [],
            "normalized_root": str(paths["project_root"]),
            "needs_init": False,
            "warnings": [],
            "info": [],
        }
    )


@app.post("/api/tags/move")
def api_tags_move():
    payload = request.get_json(silent=True) or {}
    src_rel = (payload.get("src") or "").strip()
    dst_rel = (payload.get("dst") or "").strip()
    if not src_rel:
        return _json_error("folder and src are required", 400)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    if _bad_rel(src_rel) or _bad_rel(dst_rel):
        return _json_error("Invalid path", 400, normalized_root=str(paths["project_root"]))
    root = paths["dataset_root"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)

    src = _safe_child(root, src_rel)
    dst_parent = _safe_child_or_root(root, dst_rel)
    if not src or not src.exists() or not src.is_dir():
        return _json_error("Source folder not found", 404, normalized_root=str(paths["project_root"]))
    if not dst_parent or not dst_parent.exists() or not dst_parent.is_dir():
        return _json_error("Target folder not found", 404, normalized_root=str(paths["project_root"]))

    try:
        src_res = src.resolve()
        dst_res = dst_parent.resolve()
    except Exception:
        return _json_error("Path resolution failed", 400, normalized_root=str(paths["project_root"]))

    if dst_res == src_res or src_res in dst_res.parents:
        return _json_error("Cannot move a folder into itself", 400, normalized_root=str(paths["project_root"]))

    if dst_res == src_res.parent:
        return jsonify({"ok": True, "moved": False, "rel": src_rel, "normalized_root": str(paths["project_root"]), "needs_init": False, "warnings": [], "info": []})

    target = dst_parent / src.name
    if target.exists():
        bump = 1
        while True:
            candidate = dst_parent / f"{src.name}_{bump}"
            if not candidate.exists():
                target = candidate
                break
            bump += 1
    try:
        shutil.move(str(src), str(target))
    except Exception as exc:
        return _json_error(str(exc), 500, normalized_root=str(paths["project_root"]))
    return jsonify({"ok": True, "moved": True, "rel": _rel_to_root(root, target), "normalized_root": str(paths["project_root"]), "needs_init": False, "warnings": [], "info": []})


@app.post("/api/tags/move-file")
def api_tags_move_file():
    payload = request.get_json(silent=True) or {}
    src_rel = (payload.get("src") or "").strip()
    dst_rel = (payload.get("dst") or "").strip()
    if not src_rel:
        return _json_error("folder and src are required", 400)
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    if _bad_rel(src_rel) or _bad_rel(dst_rel):
        return _json_error("Invalid path", 400, normalized_root=str(paths["project_root"]))
    root = paths["dataset_root"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)
    result, code = _move_file_with_sidecars(root, src_rel, dst_rel)
    result.setdefault("normalized_root", str(paths["project_root"]))
    result.setdefault("needs_init", False)
    result.setdefault("warnings", [])
    result.setdefault("info", [])
    return jsonify(result), code

@app.post("/api/tags/move-files")
def api_tags_move_files():
    payload = request.get_json(silent=True) or {}
    dst_rel = (payload.get("dst") or "").strip()
    srcs_raw = payload.get("srcs")
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    if _bad_rel(dst_rel):
        return _json_error("Invalid path", 400, normalized_root=str(paths["project_root"]))
    if not isinstance(srcs_raw, list) or not srcs_raw:
        return _json_error("srcs must be a non-empty list", 400, normalized_root=str(paths["project_root"]))
    srcs = []
    seen = set()
    for raw in srcs_raw:
        src_rel = (str(raw or "")).strip()
        if not src_rel or src_rel in seen:
            continue
        if _bad_rel(src_rel):
            return _json_error(f"Invalid path: {src_rel}", 400, normalized_root=str(paths["project_root"]))
        seen.add(src_rel)
        srcs.append(src_rel)
    if not srcs:
        return _json_error("No valid source files provided", 400, normalized_root=str(paths["project_root"]))
    root = paths["dataset_root"]
    if not root.exists() or not root.is_dir():
        return _json_error(f"Dataset folder not found: {root}", 400, normalized_root=str(paths["project_root"]), needs_init=True)

    preview_token = str(payload.get('preview_token') or '').strip()
    if preview_token:
        target = _safe_child_or_root(root, dst_rel)
        images = [_safe_child(root, rel) for rel in srcs]
        if not target or any(image is None for image in images) or not pair_moves.consume(root, images, target, preview_token):
            return _json_error('Move preview is outdated. Preview the selected pairs again.', 409)

    moved = []
    errors = []
    for src_rel in srcs:
        result, code = _move_file_with_sidecars(root, src_rel, dst_rel)
        if code == 200 and result.get("ok"):
            moved.append(
                {
                    "src": src_rel,
                    "rel": result.get("rel") or src_rel,
                    "moved": bool(result.get("moved")),
                    "warnings": result.get("warnings") or [],
                }
            )
        else:
            errors.append({"src": src_rel, "error": result.get("error") or f"HTTP {code}"})

    return jsonify(
        {
            "ok": len(errors) == 0,
            "moved": moved,
            "errors": errors,
            "normalized_root": str(paths["project_root"]),
            "needs_init": False,
            "warnings": [],
            "info": [],
        }
    )


@app.post("/api/tags/return-temp")
def api_tags_return_temp():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    root = paths["dataset_root"]
    temp_dir = paths["temp_root"]
    source_scope = str(payload.get("source") or "temp").strip().lower()
    if source_scope not in {"temp", "all"}:
        source_scope = "temp"
    if source_scope == "temp" and (not temp_dir.exists() or not temp_dir.is_dir()):
        return _json_error("_temp folder not found", 404, normalized_root=str(paths["project_root"]), needs_init=True)

    exts = _parse_exts(payload.get("exts"))
    extset = {ext.lower() for ext in exts or []}
    source_images: List[Path] = []
    image_iter = root.rglob("*") if source_scope == "all" else temp_dir.rglob("*")
    for path in image_iter:
        if not path.is_file():
            continue
        if extset and path.suffix.lower() not in extset:
            continue
        if source_scope == "all" and path.parent == root:
            # Root-level files are already in the destination folder.
            continue
        source_images.append(path)
    source_images.sort(key=lambda p: _rel_to_root(root, p).lower())

    moved = []
    errors = []
    for path in source_images:
        src_rel = _rel_to_root(root, path)
        result, code = pair_moves.move(root, src_rel, "", preserve_structure=source_scope != "all")
        if code == 200 and result.get("ok"):
            moved.append(
                {
                    "src": src_rel,
                    "rel": result.get("rel") or src_rel,
                    "moved": bool(result.get("moved", True)),
                    "warnings": result.get("warnings") or [],
                }
            )
        else:
            errors.append({"src": src_rel, "error": result.get("error") or f"HTTP {code}"})

    if temp_dir.exists() and temp_dir.is_dir():
        _remove_empty_dirs(temp_dir, keep=temp_dir)
    return jsonify(
        {
            "ok": len(errors) == 0,
            "moved": moved,
            "errors": errors,
            "total": len(source_images),
            "source": source_scope,
            "normalized_root": str(paths["project_root"]),
            "needs_init": False,
            "warnings": [],
            "info": [],
        }
    )


# -------- Normalization APIs --------
@app.get("/api/presets")
def api_preset_list():
    ptype = request.args.get("type", "anime")
    files = normalizer.list_preset_files(NORMALIZE_PRESET_ROOT, ptype)
    return jsonify({"ok": True, "presets": files})


@app.get("/api/preset")
def api_preset_get():
    ptype = request.args.get("type", "anime")
    fname = request.args.get("file", "")
    try:
        data = normalizer.load_preset(NORMALIZE_PRESET_ROOT, ptype, fname)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "preset": data})


@app.get("/api/preset-types")
def api_preset_types():
    types = []
    try:
        for p in NORMALIZE_PRESET_ROOT.iterdir():
            if p.is_dir():
                types.append(p.name)
    except Exception:
        pass
    return jsonify({"ok": True, "types": sorted(types)})


@app.post("/api/normalize/scan")
def api_normalize_scan():
    payload = request.get_json(silent=True) or {}
    opts, err = build_normalize_options(payload)
    if err:
        return jsonify({"ok": False, "error": err}), 400
    result = normalizer.scan_dataset(opts, NORMALIZE_PRESET_ROOT)
    return jsonify(_serialize_scan_result(result))



# BB-01 interactive inspection endpoints. The synchronous scan route remains
# available for existing clients and the Workflow audit contract.

def _duplicate_root(raw, writable=True):
    if not isinstance(raw,str) or not raw.strip():
        raise ValueError("Dataset folder is required")
    root = duplicate_finder.root_path(readable_path(raw), writable)
    if not _is_allowed_path(root):
        raise ValueError("Folder outside allowed roots")
    if writable and not _is_allowed_path(duplicate_finder.q.quarantine_base(root)):
        raise ValueError("Quarantine destination outside allowed roots")
    return root


@app.route("/api/duplicate-finder/jobs", methods=["GET","POST"])
def api_duplicate_jobs():
    try:
        if request.method=="GET":
            return jsonify(duplicate_finder.status())
        p=request.get_json(silent=True) or {}
        root=_duplicate_root(p.get("root"))
        reference=_duplicate_root(p["reference"],False) if p.get("reference") else None
        return jsonify(ok=True,job_id=duplicate_finder.start(root,reference,duplicate_finder.config(p.get("options"))))
    except (ValueError,OSError,TypeError) as exc:
        return _json_error(str(exc),400)


@app.route("/api/duplicate-finder/jobs/<job_id>/<action>",methods=["GET","POST"])
def api_duplicate_action(job_id,action):
    try:
        d=duplicate_finder
        if request.method=="GET":
            if action=="status":
                return jsonify(d.status(job_id))
            if action=="groups":
                return jsonify(d.list_groups(job_id,request.args.get("kind",""),max(1,int(request.args.get("page",1))),request.args.get("review","")))
            if action=="group":
                return jsonify(d.group(job_id,request.args.get("id","")))
            if action=="caption":
                return jsonify(d.caption(job_id,request.args.get("id","")))
            if action=="image":
                obj,mime=d.preview_image(job_id,request.args.get("id",""),request.args.get("size","compare"))
                return send_file(obj,mimetype=mime,max_age=60)
            if action in {"json","txt"}:
                return send_file(BytesIO(d.report(job_id,action).encode("utf-8")),as_attachment=True,download_name="duplicate_finder_report."+action,mimetype="application/json" if action=="json" else "text/plain")
        else:
            p=request.get_json(silent=True) or {}
            if action=="cancel":
                return jsonify(d.cancel(job_id))
            if action=="decision":
                return jsonify(d.decide(job_id,p.get("id"),p.get("changes"),p.get("reviewed") is True))
            if action=="batch":
                return jsonify(d.batch_mark(job_id))
            if action=="plan":
                return jsonify(d.plan(job_id))
            if action=="apply":
                return jsonify(d.apply(job_id,p.get("token")))
            if action=="copy-preview":
                return jsonify(d.copy_preview(job_id,p.get("source"),p.get("target")))
            if action=="copy-apply":
                return jsonify(d.copy_apply(job_id,p.get("token")))
        return _json_error("Unknown action",404)
    except (ValueError,OSError,TypeError,KeyError,RuntimeError,MemoryError,Image.DecompressionBombWarning,Image.DecompressionBombError) as exc:
        return _json_error(str(exc) or "Operation failed",409)


@app.post("/api/duplicate-finder/history")
def api_duplicate_history():
    try:
        p=request.get_json(silent=True) or {}
        return jsonify(duplicate_finder.history(_duplicate_root(p.get("root"))))
    except (ValueError,OSError,TypeError,KeyError) as exc:
        return _json_error(str(exc),400)


@app.post("/api/duplicate-finder/restore")
def api_duplicate_restore():
    try:
        p=request.get_json(silent=True) or {}
        images=p.get("images")
        if images is not None and (not isinstance(images,list) or not all(isinstance(i,str) for i in images)):
            raise ValueError("Invalid restore selection")
        return jsonify(duplicate_finder.restore(_duplicate_root(p.get("root")),str(p.get("operation") or ""),images))
    except (ValueError,OSError,TypeError,KeyError) as exc:
        return _json_error(str(exc),409)



def _culling_root(raw):
    if not isinstance(raw,str) or not raw.strip():
        raise ValueError("Dataset folder is required")
    root=duplicate_finder.root_path(readable_path(raw))
    if not _is_allowed_path(root) or not _is_allowed_path(image_culling.q.quarantine_base(root,"culling")):
        raise ValueError("Dataset or quarantine destination outside allowed roots")
    return root


@app.route("/api/image-culling/session",methods=["GET","POST"])
def api_culling_session():
    try:
        if request.method=="GET":
            return jsonify(image_culling.current())
        p=request.get_json(silent=True) or {}
        root=_culling_root(p.get("root"))
        return jsonify(image_culling.start(root,image_culling.config(p.get("options",{})),p.get("reset") is True))
    except (ValueError,OSError,TypeError,KeyError,RuntimeError) as exc:
        return _json_error(str(exc),400)


@app.post("/api/image-culling/saved")
def api_culling_saved():
    try:
        return jsonify(image_culling.saved(_culling_root((request.get_json(silent=True) or {}).get("root"))))
    except (ValueError,OSError,TypeError) as exc:
        return _json_error(str(exc),400)


@app.route("/api/image-culling/session/<job_id>/<action>",methods=["GET","POST"])
def api_culling_action(job_id,action):
    try:
        d=image_culling
        if request.method=="GET":
            if action=="status":
                since=request.args.get("since")
                return jsonify(d.current(job_id,max(0,int(since)) if since is not None else None))
            if action=="details":
                return jsonify(d.details(job_id,request.args.get("path","")))
            if action=="image":
                obj,mime=d.preview(job_id,request.args.get("path",""),request.args.get("size","main"))
                return send_file(obj,mimetype=mime,max_age=60)
            if action in {"json","txt"}:
                return send_file(BytesIO(d.report(job_id,action).encode("utf-8")),as_attachment=True,download_name="image_culling_report."+action,mimetype="application/json" if action=="json" else "text/plain")
        else:
            p=request.get_json(silent=True) or {}
            if action=="decision":
                return jsonify(d.decide(job_id,p.get("paths"),p.get("changes"),p.get("cursor")))
            if action=="cursor":
                return jsonify(d.cursor(job_id,p.get("path")))
            if action=="undo":
                return jsonify(d.undo(job_id))
            if action=="cancel-analysis":
                return jsonify(d.cancel_analysis(job_id))
            if action=="plan":
                return jsonify(d.plan(job_id,p.get("paths")))
            if action=="apply":
                return jsonify(d.apply(job_id,p.get("token")))
        return _json_error("Unknown action",404)
    except (ValueError,OSError,TypeError,KeyError,RuntimeError,MemoryError,Image.DecompressionBombWarning,Image.DecompressionBombError) as exc:
        return _json_error(str(exc) or "Operation failed",409)


@app.post("/api/image-culling/history")
def api_culling_history():
    try:
        return jsonify(image_culling.history(_culling_root((request.get_json(silent=True) or {}).get("root"))))
    except (ValueError,OSError,TypeError,KeyError) as exc:
        return _json_error(str(exc),400)


@app.post("/api/image-culling/restore")
def api_culling_restore():
    try:
        p=request.get_json(silent=True) or {}
        paths=p.get("paths")
        if paths is not None and (not isinstance(paths,list) or not all(isinstance(x,str) for x in paths)):
            raise ValueError("Invalid restore selection")
        return jsonify(image_culling.restore(_culling_root(p.get("root")),str(p.get("operation") or ""),paths))
    except (ValueError,OSError,TypeError,KeyError,RuntimeError) as exc:
        return _json_error(str(exc),409)



def _crop_root(raw):
    if not isinstance(raw,str) or not raw.strip():
        raise ValueError("Working dataset required")
    root=duplicate_finder.root_path(readable_path(raw))
    if not _is_allowed_path(root) or not _is_allowed_path(crop_workspace.recovery.recovery_base(root)):
        raise ValueError("Source or recovery destination outside allowed roots")
    return root


@app.route("/api/crop-workspace/session",methods=["GET","POST"])
def api_crop_session():
    try:
        if request.method=="GET":
            return jsonify(crop_workspace.current())
        p=request.get_json(silent=True) or {}
        root=_crop_root(p.get("root"))
        opt=crop_workspace.config(root,p.get("options",{}))
        if not _is_allowed_path(Path(opt["output"])):
            raise ValueError("Output outside allowed roots")
        return jsonify(crop_workspace.start(root,opt,p.get("reset") is True))
    except (ValueError,OSError,TypeError,KeyError,RuntimeError) as exc:
        return _json_error(str(exc),400)


@app.post("/api/crop-workspace/saved")
def api_crop_saved():
    try:
        root=_crop_root((request.get_json(silent=True) or {}).get("root"))
        result=crop_workspace.saved(root)
        try:
            result["candidates"]=len(crop_workspace.candidates(root))
        except (OSError,ValueError,TypeError,KeyError) as exc:
            result["candidate_error"]=str(exc)
        return jsonify(result)
    except (ValueError,OSError,TypeError,KeyError) as exc:
        return _json_error(str(exc),400)


@app.route("/api/crop-workspace/session/<job_id>/<action>",methods=["GET","POST"])
def api_crop_action(job_id,action):
    try:
        d=crop_workspace
        if request.method=="GET":
            path=request.args.get("path","")
            if action=="meta":
                return jsonify(d.meta(job_id,path))
            if action=="image":
                return send_file(d.preview(job_id,path,request.args.get("size","main")),mimetype="image/png",max_age=60)
            if action in {"json","txt"}:
                return send_file(BytesIO(d.report(job_id,action).encode()),as_attachment=True,download_name="crop_workspace_report."+action,mimetype="application/json" if action=="json" else "text/plain")
        else:
            p=request.get_json(silent=True) or {}
            path=p.get("path")
            if action=="draft":
                return jsonify(d.draft(job_id,path,p.get("draft")))
            if action=="navigate":
                return jsonify(d.navigate(job_id,path))
            if action=="suggest":
                return jsonify(d.suggest(job_id,path,p.get("rotation")))
            if action=="save":
                return jsonify(d.action(job_id,path,p.get("action"),p.get("draft")))
            if action=="include":
                return jsonify(d.include_remaining(job_id))
        return _json_error("Unknown crop action",404)
    except (ValueError,OSError,TypeError,KeyError,RuntimeError,MemoryError,Image.DecompressionBombWarning,Image.DecompressionBombError) as exc:
        return _json_error(str(exc) or "Crop operation failed",409)


@app.post("/api/crop-workspace/history")
def api_crop_history():
    try:
        return jsonify(crop_workspace.history(_crop_root((request.get_json(silent=True) or {}).get("root"))))
    except (ValueError,OSError,TypeError,KeyError) as exc:
        return _json_error(str(exc),400)


@app.post("/api/crop-workspace/restore")
def api_crop_restore():
    try:
        p=request.get_json(silent=True) or {}
        root=_crop_root(p.get("root"))
        op=str(p.get("operation") or "")
        manifest=crop_workspace.q.read_json(crop_workspace.fs.safe_path(crop_workspace.recovery.operation_folder(root,op),"manifest.json"))
        if not _is_allowed_path(Path(manifest["output"])):
            raise ValueError("Recovery output outside allowed roots")
        return jsonify(crop_workspace.restore(root,op))
    except (ValueError,OSError,TypeError,KeyError,RuntimeError) as exc:
        return _json_error(str(exc),409)


@app.post("/api/dataset-health/target")
def api_health_target():
    try:
        raw = str((request.get_json(silent=True) or {}).get("dataset_path") or "").strip()
        if not raw:
            raise ValueError("Dataset folder is required.")
        return jsonify(dataset_health.target_info(readable_path(raw)))
    except (ValueError, OSError) as exc:
        return _json_error(str(exc), 400)


@app.route("/api/dataset-health/jobs", methods=["GET", "POST"])
def api_health_jobs():
    try:
        if request.method == "GET":
            return jsonify(dataset_health.status())
        payload = request.get_json(silent=True) or {}
        raw = str(payload.get("dataset_path") or "").strip()
        if not raw:
            raise ValueError("Dataset folder is required.")
        from services.dataset_inspection import options
        return jsonify(ok=True, job_id=dataset_health.start(readable_path(raw), options(payload.get("options"))))
    except (ValueError, OSError, TypeError) as exc:
        return _json_error(str(exc), 400)


@app.route("/api/dataset-health/jobs/<job_id>/<action>", methods=["GET", "POST"])
def api_health_job_action(job_id, action):
    try:
        if request.method == "GET":
            if action == "status":
                return jsonify(dataset_health.status(job_id))
            if action == "files":
                return jsonify(dataset_health.page(job_id, request.args.get("code",""), request.args.get("q",""),
                                                    request.args.get("severity",""), max(1, int(request.args.get("page",1))),
                                                    request.args.get("issues") == "1", request.args.get("sort","path")))
            if action in {"json", "txt"}:
                content = dataset_health.export_report(job_id, action, request.args.get("stale") == "1").encode("utf-8")
                return send_file(BytesIO(content), as_attachment=True, download_name="dataset_health_report."+action,
                                 mimetype="application/json" if action == "json" else "text/plain")
        else:
            payload = request.get_json(silent=True) or {}
            if action == "cancel":
                return jsonify(dataset_health.cancel(job_id))
            if action == "fresh":
                return jsonify(dataset_health.fresh(job_id))
            if action == "preview":
                paths = payload.get("paths", [])
                if not isinstance(paths, list) or not all(isinstance(p,str) for p in paths):
                    raise ValueError("Invalid caption selection.")
                return jsonify(dataset_health.preview(job_id, payload.get("code"), paths, payload.get("all_affected") is True))
            if action == "recover":
                return jsonify(dataset_health.recover(job_id))
        return _json_error("Unknown action.", 404)
    except (ValueError, OSError, TypeError, KeyError, UnicodeError) as exc:
        return _json_error(str(exc), 409)


@app.route("/api/dataset-health/plans/<plan_id>", methods=["GET", "POST"])
def api_health_plan(plan_id):
    try:
        if request.method == "GET":
            return jsonify(dataset_health.preview_item(plan_id, int(request.args.get("index",0))))
        return jsonify(dataset_health.apply(plan_id))
    except (ValueError, OSError, TypeError, KeyError, UnicodeError) as exc:
        return _json_error(str(exc), 409)


@app.get("/api/dataset-health/thumbnail")
def api_health_thumbnail():
    try:
        raw = str(request.args.get("dataset_path") or "").strip()
        if not raw:
            raise ValueError("Dataset folder is required.")
        return send_file(dataset_health.thumbnail(readable_path(raw), request.args.get("relative_path","")), mimetype="image/png", max_age=60)
    except (ValueError, OSError, Image.DecompressionBombError, MemoryError) as exc:
        return _json_error(str(exc) or "Preview unavailable.", 400)


@app.post("/api/dataset-health/cache/clear")
def api_health_cache_clear():
    try:
        raw = str((request.get_json(silent=True) or {}).get("dataset_path") or "").strip()
        if not raw:
            raise ValueError("Dataset folder is required.")
        dataset_health.clear_cache(readable_path(raw))
        return jsonify(ok=True)
    except (ValueError, OSError) as exc:
        return _json_error(str(exc), 400)


@app.post("/api/dataset-health/scan")
def api_dataset_health_scan():
    payload = request.get_json(silent=True) or {}
    raw_path = str(payload.get("dataset_path") or "").strip()
    if not raw_path:
        return jsonify({"ok": False, "error": "Dataset folder is required."}), 400
    root = readable_path(raw_path)
    if not root.is_dir():
        return jsonify({"ok": False, "error": f"Dataset folder not found: {root}"}), 400
    report = _scan_dataset_quality(
        root, list(normalizer.DEFAULT_IMAGE_EXTS), parse_bool(payload.get("recursive"), True),
        True, parse_bool(payload.get("include_token_check"), True), max(1, parse_int(payload.get("token_warning_limit"), default=77) or 77),
    )
    return jsonify({"ok": True, "dataset_path": str(root), "report": report})


@app.post('/api/tags/move-files/preview')
def api_tags_move_files_preview():
    payload = request.get_json(silent=True) or {}
    paths, error = _resolve_project_root_from_payload(payload)
    if error:
        return error
    root = paths['dataset_root']
    dst_rel = str(payload.get('dst') or '').strip()
    srcs_raw = payload.get('srcs')
    if not isinstance(srcs_raw, list) or not srcs_raw or _bad_rel(dst_rel):
        return _json_error('Choose files and a valid destination.', 400)
    srcs = list(dict.fromkeys(str(value or '').strip() for value in srcs_raw))
    if any(not rel or _bad_rel(rel) for rel in srcs):
        return _json_error('Invalid source path.', 400)
    target = _safe_child_or_root(root, dst_rel)
    if not target or not target.is_dir():
        return _json_error('Target folder not found.', 404)
    images = []
    for rel in srcs:
        image = _safe_child(root, rel)
        if not image or not image.is_file():
            return _json_error(f'Source file not found: {rel}', 404)
        images.append(image)
    try:
        return jsonify(pair_moves.preview(root, images, target))
    except (ValueError, OSError) as exc:
        return _json_error(str(exc), 400)


@app.post("/api/assembly/<tool>/preview")
def api_assembly_preview(tool):
    service = {"rename": group_renamer, "merge": merge_groups_tool}.get(tool)
    if service is None:
        return _json_error("Unknown assembly tool.", 404)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _json_error("Invalid preview request.", 400)
    try:
        return jsonify(service.preview(payload, _is_allowed_path))
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        return _json_error(str(exc), 400)


@app.post("/api/combine/preview")
def api_combine_preview():
    return _combine_preview_response(False)


@app.post("/api/combine/preview-move")
def api_combine_preview_move():
    return _combine_preview_response(True)


def _combine_preview_response(force_move):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({'ok': False, 'error': 'Invalid preview request.'}), 400
    result = combine_datasets.preview_move(payload) if force_move else combine_datasets.preview(payload)
    return jsonify(result), (200 if result.get('ok') else 400)


@app.post('/api/clip-tokens/scan')
def api_clip_tokens_scan():
    payload = request.get_json(silent=True) or {}
    raw = str(payload.get('folder_clip_tokens') or '').strip()
    if not raw:
        return _json_error('Dataset folder is required.', 400)
    result = clip_token_check.scan_caption_files(
        readable_path(raw), parse_exts(payload.get('exts_clip_tokens'), default=['.jpg','.jpeg','.png','.webp']),
        bool(payload.get('recursive_clip_tokens', True)),
        max(1, parse_int(payload.get('limit_clip_tokens'), default=77) or 77),
        str(payload.get('mode_clip_tokens') or 'estimate'), bool(payload.get('include_temp_clip_tokens', False)),
    )
    return jsonify(result), (200 if result.get('ok') else 400)


@app.post("/api/dataset-health/caption")
def api_dataset_health_caption():
    payload = request.get_json(silent=True) or {}
    root = readable_path(str(payload.get("dataset_path") or ""))
    if not str(payload.get("dataset_path") or "").strip():
        return jsonify({"ok": False, "error": "Dataset folder is required."}), 400
    try:
        result = dataset_health.inspect_caption(root, str(payload.get("relative_path") or ""))
    except (ValueError, OSError, UnicodeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify(result)


@app.get("/api/dataset-health/image")
def api_dataset_health_image():
    raw_root = str(request.args.get("dataset_path") or "").strip()
    if not raw_root:
        return _json_error("Dataset folder is required.", 400)
    try:
        image = dataset_health.inspect_pair_image(readable_path(raw_root), str(request.args.get("relative_path") or ""))
    except (ValueError, OSError) as exc:
        return _json_error(str(exc), 400)
    if image is None:
        return _json_error("Paired image not found.", 404)
    return send_file(image, conditional=True)


@app.post("/api/dataset-health/caption/save")
def api_dataset_health_caption_save():
    payload = request.get_json(silent=True) or {}
    root = readable_path(str(payload.get("dataset_path") or ""))
    if not str(payload.get("dataset_path") or "").strip():
        return jsonify({"ok": False, "error": "Dataset folder is required."}), 400
    if not isinstance(payload.get("content"), str):
        return jsonify({"ok": False, "error": "Caption text is required."}), 400
    try:
        args = (root, str(payload.get("relative_path") or ""), payload["content"], payload.get("fingerprint"))
        result = dataset_health.save_and_revalidate(*args, str(payload["job_id"])) if payload.get("job_id") else dataset_health.save_caption(*args)
    except (ValueError, OSError, UnicodeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 409
    return jsonify(result)


@app.post("/api/normalize/dryrun")
def api_normalize_dryrun():
    payload = request.get_json(silent=True) or {}
    opts, err = build_normalize_options(payload)
    if err:
        return jsonify({"ok": False, "error": err}), 400
    result = normalizer.preview_plan(opts, NORMALIZE_PRESET_ROOT)
    return jsonify(result)


@app.post("/api/normalize/apply")
def api_normalize_apply():
    payload = request.get_json(silent=True) or {}
    opts, err = build_normalize_options(payload)
    if err:
        return jsonify({"ok": False, "error": err}), 400
    result = normalizer.apply_preview_plan(opts, NORMALIZE_PRESET_ROOT, str(payload.get("plan_token") or ""))
    return jsonify(result), (200 if result.get("ok") else 409)


@app.post("/api/offline-tagger/apply-proposals")
def api_offline_tagger_apply_proposals():
    payload = request.get_json(silent=True) or {}
    result = offline_tagger.apply_reviewed_proposals(
        str(payload.get("proposal_token") or ""), payload.get("selected") or []
    )
    return jsonify(result), (200 if result.get("ok") else 409)


# -------- Pipeline APIs --------
@app.get("/api/pipeline/presets")
def api_pipeline_presets():
    types = []
    files = {}
    try:
        for p in NORMALIZE_PRESET_ROOT.iterdir():
            if p.is_dir():
                types.append(p.name)
                files[p.name] = normalizer.list_preset_files(NORMALIZE_PRESET_ROOT, p.name)
    except Exception:
        pass
    return jsonify({"ok": True, "types": sorted(types), "files": files})


@app.post("/api/pipeline/start")
def api_pipeline_start():
    payload = request.get_json(silent=True) or {}
    payload["preset_root"] = str(NORMALIZE_PRESET_ROOT)
    payload["preset_library"] = PRESET_FILES
    payload["dataset_path"] = (payload.get("dataset_path") or "").strip()
    payload["working_dir"] = (payload.get("working_dir") or "").strip()
    payload["output_dir"] = (payload.get("output_dir") or "").strip()
    payload["preset_type"] = (payload.get("preset_type") or "anime").strip()
    payload["preset_file"] = (payload.get("preset_file") or "").strip()
    payload["image_exts"] = _parse_exts(payload.get("image_exts"))
    payload["recursive"] = _parse_bool(payload.get("recursive"))
    payload["copy_mode"] = (payload.get("copy_mode") or "copy")
    payload["incremental_copy"] = _parse_bool(payload.get("incremental_copy"))
    payload["clean_working"] = _parse_bool(payload.get("clean_working", True), True)
    payload["run_autotag"] = _parse_bool(payload.get("run_autotag", True), True)
    payload["move_unknown_background_to_optional"] = _parse_bool(
        payload.get("move_unknown_background_to_optional")
    )
    payload["extra_remove"] = payload.get("extra_remove") or ""
    payload["extra_keep"] = payload.get("extra_keep") or ""
    payload["identity_tags"] = payload.get("identity_tags") or ""
    ok, job_id, err = PIPELINE_MANAGER.start_job(payload)
    if not ok:
        return jsonify({"ok": False, "error": err or "start failed"}), 400
    return jsonify({"ok": True, "job_id": job_id})


@app.post("/api/pipeline/plan")
def api_pipeline_plan():
    payload = request.get_json(silent=True) or {}
    payload["preset_root"] = str(NORMALIZE_PRESET_ROOT)
    payload["preset_library"] = PRESET_FILES
    payload["dataset_path"] = (payload.get("dataset_path") or "").strip()
    payload["working_dir"] = (payload.get("working_dir") or str(WORK_DIR)).strip()
    payload["output_dir"] = (payload.get("output_dir") or "").strip()
    payload["image_exts"] = _parse_exts(payload.get("image_exts"))
    payload["recursive"] = _parse_bool(payload.get("recursive"))
    payload["copy_mode"] = (payload.get("copy_mode") or "copy")
    ok, data, err = PIPELINE_MANAGER.plan_workflow(payload)
    if not ok:
        return jsonify({"ok": False, "error": err or "plan failed"}), 400
    return jsonify(data)


@app.post("/api/pipeline/pause")
def api_pipeline_pause():
    payload = request.get_json(silent=True) or {}
    job_id = payload.get("job_id", "")
    ok, msg = PIPELINE_MANAGER.pause_job(job_id)
    code = 200 if ok else 400
    return jsonify({"ok": ok, "message": msg}), code


@app.post("/api/pipeline/resume")
def api_pipeline_resume():
    payload = request.get_json(silent=True) or {}
    job_id = payload.get("job_id", "")
    ok, msg = PIPELINE_MANAGER.resume_job(job_id)
    code = 200 if ok else 400
    return jsonify({"ok": ok, "message": msg}), code


@app.post("/api/pipeline/stop")
def api_pipeline_stop():
    payload = request.get_json(silent=True) or {}
    job_id = payload.get("job_id", "")
    ok, msg = PIPELINE_MANAGER.stop_job(job_id)
    code = 200 if ok else 400
    return jsonify({"ok": ok, "message": msg}), code


@app.get("/api/pipeline/status")
def api_pipeline_status():
    job_id = request.args.get("job_id")
    since_log_id_raw = request.args.get("since_log_id")
    since_log_id: Optional[int] = None
    if since_log_id_raw not in (None, ""):
        try:
            since_log_id = int(since_log_id_raw)
        except Exception:
            since_log_id = None
    ok, data, err = PIPELINE_MANAGER.get_status(job_id, since_log_id=since_log_id)
    code = 200 if ok or err == "job not found" else 404
    return jsonify({"ok": ok, "job": data, "error": err if not ok else ""}), code


@app.get("/api/pipeline/review-context")
def api_pipeline_review_context():
    job_id = request.args.get("job_id", "")
    ok, data, err = PIPELINE_MANAGER.get_review_context(job_id)
    code = 200 if ok else 404
    return jsonify({"ok": ok, **data, "error": err if not ok else ""}), code


@app.post("/api/pipeline/open-path")
def api_pipeline_open_path():
    payload = request.get_json(silent=True) or {}
    target = readable_path_or_none(payload.get("path", ""))
    if not target:
        return jsonify({"ok": False, "error": "path is required"}), 400
    if not _is_allowed_path(target):
        return jsonify({"ok": False, "error": f"Path is outside allowed roots: {target}"}), 403
    if not target.exists():
        return jsonify({"ok": False, "error": f"Path not found: {target}"}), 400
    try:
        if os.name == "nt":
            os.startfile(str(target))  # type: ignore
        else:
            import subprocess

            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(target)])
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify({"ok": True})


@app.post("/api/discord-presence/activity")
def api_discord_presence_activity():
    payload = request.get_json(silent=True) or {}
    try:
        service = get_discord_presence()
        requested_tool = str(payload.get("tool") or "").strip()
        if requested_tool:
            tool_key = requested_tool if requested_tool in ACTIVITY_PAYLOADS else "home"
            context = {
                "phase": payload.get("phase"),
                "current": payload.get("current"),
                "total": payload.get("total"),
                "step_key": payload.get("step_key"),
            }
            if hasattr(service, "report_activity"):
                service.report_activity(tool_key, **context)
            else:
                service.set_activity(tool_key)
        else:
            requested_activity = str(payload.get("activity") or "").strip()
            activity_key = requested_activity if requested_activity in ACTIVITY_PAYLOADS else normalize_activity_key(requested_activity)
            service.set_activity(activity_key)
    except Exception:
        pass
    return jsonify({"ok": True})


# -------- Main page (dispatch via registry) --------
_LAZY_TOOL_TEMPLATES = {
    "tags": "dataset_labeling.html",
    "pipeline": "pipeline.html",
    "settings": "settings.html",
    "tag_wiki": "tag_glossary_wiki.html",
}


@app.get("/tool-pane/<tool>")
def tool_pane(tool: str):
    template = _LAZY_TOOL_TEMPLATES.get(tool)
    if not template:
        abort(404)
    return render_template(template, presets=PRESET_FILES, work_dir=str(WORK_DIR),
                           tag_editor_project_base=TAG_EDITOR_PROJECT_BASE)



@app.post("/api/webtoon-refine/<action>")
def api_webtoon_refine(action):
    from services import webtoon_refinement as r
    p=request.get_json(silent=True)
    if not isinstance(p,dict): return _json_error("Invalid refinement request",400)
    try:
        id=p.get("id"); cid=p.get("chapter"); allowed=_is_allowed_path
        if action=="open": value=r.open_session(p.get("form",{}),allowed,p.get("reset") is True)
        elif action=="saved": value=r.saved(p.get("form",{}),allowed)
        elif action=="status": value=r.status(id)
        elif action=="navigate": value=r.navigate(id,cid)
        elif action=="select": value=r.select_panel(id,cid,p.get("selected"))
        elif action=="analyze": value=r.analyze(id,cid,allowed,p.get("replace") is True,p.get("overrides"))
        elif action=="save": value=r.save(id,cid,p.get("panels"),p.get("selected"),p.get("approve") is True)
        elif action=="suggest": value=r.suggest(id,cid,p.get("box"),allowed)
        elif action=="plan": value=r.plan(id,p.get("chapters"),allowed)
        elif action=="export": value=r.export(id,p.get("chapters"),p.get("token"),allowed)
        elif action=="cancel": value=r.cancel(id)
        else: return _json_error("Unknown refinement action",404)
        return jsonify(ok=True,value=value)
    except (ValueError,OSError,RuntimeError,TypeError,KeyError,MemoryError) as exc:
        return _json_error(str(exc) or "Refinement failed",409)


@app.get("/api/webtoon-refine/image")
def api_webtoon_refine_image():
    from services import webtoon_refinement as r
    try:
        box=[int(x) for x in request.args.get("box","").split(",")]
        return send_file(r.image(request.args.get("id"),request.args.get("chapter"),box,int(request.args.get("limit","768")),_is_allowed_path),mimetype="image/png",max_age=60)
    except (ValueError,OSError,RuntimeError,TypeError,KeyError,MemoryError) as exc:
        return _json_error(str(exc),409)


@app.get("/api/webtoon-refine/report/<fmt>")
def api_webtoon_refine_report(fmt):
    from services import webtoon_refinement as r
    if fmt not in {"json","txt"}: return _json_error("Invalid report format",400)
    try:
        return send_file(BytesIO(r.report(request.args.get("id"),fmt).encode("utf-8")),as_attachment=True,download_name="webtoon_refinement."+fmt,mimetype="application/json" if fmt=="json" else "text/plain")
    except (ValueError,OSError,RuntimeError) as exc:
        return _json_error(str(exc),409)


@app.post("/api/webtoon/<action>")
def api_webtoon(action):
    from services import webtoon_splitter

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid Webtoon Splitter request."}), 400
    try:
        if action == "inspect":
            result = webtoon_splitter.inspect_source(payload, _is_allowed_path)
        elif action == "preview":
            result = webtoon_splitter.preview_chapter(payload, _is_allowed_path)
        elif action == "split":
            _, log, meta = webtoon_splitter.handle(payload, {"webtoon_allowed_path": _is_allowed_path})
            return jsonify({"ok": meta["ok"], "error": meta["error"], "log": log, "result": meta}), 200 if meta["ok"] else 400
        else:
            return jsonify({"ok": False, "error": "Unknown Webtoon Splitter action."}), 404
        response = jsonify({"ok": True, **result})
        response.headers["Cache-Control"] = "no-store"
        return response
    except (ValueError, OSError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        app.logger.exception("Webtoon Splitter request failed")
        return jsonify({"ok": False, "error": "Could not analyze these pages. Check that the images are readable and there is enough memory."}), 500


@app.route("/", methods=["GET", "POST"])
def index():
    active_tab = request.values.get("tab", "home")
    log = ""

    is_ajax = request.headers.get("X-Requested-With", "").lower() in ("xmlhttprequest", "fetch")

    if request.method == "POST":
        tool = request.form.get("tool", "")
        handler = TOOL_REGISTRY.get(tool)
        request_ok = True
        request_error = ""
        meta = {}
        if not handler:
            request_ok = False
            request_error = f"Unknown tool: {tool}"
        else:
            ctx = {
                "presets": PRESET_FILES,
                "normalize_preset_root": str(NORMALIZE_PRESET_ROOT),
                "work_dir": str(WORK_DIR),
                "discord_presence": get_discord_presence(),
            }
            if tool == "epub_extractor":
                ctx["epub_allowed_path"] = _is_allowed_path
            if tool == "webtoon":
                ctx["webtoon_allowed_path"] = _is_allowed_path
            if tool in ("rename", "merge_groups"):
                ctx["assembly_allowed_path"] = _is_allowed_path
            try:
                raw_result = handler(request.form, ctx)
                active_tab, log, meta = unpack_tool_result(raw_result)
                if not meta.get("ok", True):
                    request_ok = False
                    request_error = str(meta.get("error") or "Tool failed")
            except Exception as e:
                request_ok = False
                request_error = f"Error running tool '{tool}': {e}"
        if (not is_ajax) and (not request_ok) and request_error:
            flash(request_error)

        if is_ajax:
            code = 200 if request_ok else 400
            return jsonify({"ok": request_ok, "active_tab": active_tab, "log": log, "error": request_error, "result": meta if handler else {}}), code
        session["last_log"] = log
        session["last_tab"] = active_tab
        session["last_result"] = {key: value for key, value in (meta or {"ok": request_ok, "error": request_error, "state": "failed" if not request_ok else "completed"}).items() if key != "artifacts"}
        return redirect(url_for("index", tab=active_tab))

    if "last_log" in session:
        log = session.pop("last_log", "")
        tool_result = session.pop("last_result", {})
        last_tab = session.pop("last_tab", None)
        if "tab" not in request.values and last_tab:
            active_tab = last_tab

    else:
        tool_result = {}

    return render_template(
        "index.html",
        preset_names=list_presets(),
        active_tab=active_tab,
        log=log,
        tool_result=tool_result,
        presets=PRESET_FILES,
        work_dir=str(WORK_DIR),
        tag_editor_project_base=TAG_EDITOR_PROJECT_BASE,
        workflow_guide_items=knowledge_base.build_articles(
            _readme_workflow_guide_items(), _read_packaged_text_file,
            resource_path,
        ),
    )


if __name__ == "__main__":
    run_batchbench_server(open_browser=False)
