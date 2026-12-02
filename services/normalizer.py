import json
import hashlib
import re
import shutil
import time
import secrets
import threading
from dataclasses import asdict
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from utils.io import readable_path
from utils.text_io import read_text_best_effort
from utils.tags import normalize_caption_tags, tag_compare_key, to_caption_tag

# Default image extensions we consider when pairing txt files
DEFAULT_IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


@dataclass
class TagFile:
    path: Path
    main: List[str] = field(default_factory=list)
    optional: List[str] = field(default_factory=list)
    warning: Optional[str] = None
    original_text: Optional[str] = None
    protected_literals: List[str] = field(default_factory=list)

    def clone(self) -> "TagFile":
        return TagFile(
            path=self.path,
            main=list(self.main),
            optional=list(self.optional),
            warning=self.warning,
            original_text=self.original_text,
            protected_literals=list(self.protected_literals),
        )


@dataclass
class NormalizeOptions:
    dataset_path: Path
    recursive: bool = False
    include_missing_txt: bool = False
    preset_type: str = ""
    preset_file: str = ""
    extra_remove: Set[str] = field(default_factory=set)
    extra_keep: Set[str] = field(default_factory=set)
    move_unknown_background_to_optional: bool = False
    background_threshold: Optional[float] = None
    normalize_order: bool = True
    preview_limit: int = 30
    backup_enabled: bool = True
    image_exts: List[str] = field(default_factory=lambda: list(DEFAULT_IMAGE_EXTS))
    identity_tags: Set[str] = field(default_factory=set)
    pinned_tags: List[str] = field(default_factory=list)


@dataclass
class ScanContext:
    root: Path
    preset: Dict
    tag_files: List[Path]
    parsed: List[TagFile]
    tag_counts: Counter
    total_files: int
    block_specific: Set[str]
    rare_tags: List[str]
    top_tags: List[Tuple[str, int]]


@dataclass
class _ScanCacheEntry:
    root: str
    signature: Tuple[int, int, int, int]
    context: ScanContext


_SCAN_CONTEXT_CACHE: "OrderedDict[str, _ScanCacheEntry]" = OrderedDict()
_SCAN_CONTEXT_CACHE_MAX = 8

_PREVIEW_PLANS: "OrderedDict[str, Tuple[float, str]]" = OrderedDict()
_PREVIEW_PLAN_LOCK = threading.Lock()
_PREVIEW_PLAN_TTL = 30 * 60


def _plan_fingerprint(opts: NormalizeOptions, preset_root: Path) -> str:
    """Bind a reviewed plan to options, preset bytes, and the relevant folder state."""
    root = readable_path(str(opts.dataset_path)).resolve()
    options = asdict(opts)
    options["dataset_path"] = str(root)
    for key in ("extra_remove", "extra_keep", "identity_tags"):
        options[key] = sorted(options[key])
    digest = hashlib.sha256(json.dumps(options, sort_keys=True, default=str).encode("utf-8"))
    preset = load_preset(preset_root, opts.preset_type, opts.preset_file)
    digest.update(json.dumps(preset, sort_keys=True).encode("utf-8"))
    if not root.is_dir():
        raise ValueError(f"Dataset folder not found: {root}")
    walker = root.rglob("*") if opts.recursive else root.iterdir()
    relevant = sorted(
        (path for path in walker if path.is_file() and
         path.suffix.lower() in set(opts.image_exts) | {".txt"}),
        key=lambda path: str(path.relative_to(root)).lower(),
    )
    for path in relevant:
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        if path.suffix.lower() == ".txt":
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        else:
            stat = path.stat()
            digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()


def preview_plan(opts: NormalizeOptions, preset_root: Path) -> Dict:
    _invalidate_scan_cache_for_root(readable_path(str(opts.dataset_path)))
    result = dry_run(opts, preset_root)
    if not result.get("ok"):
        return result
    try:
        fingerprint = _plan_fingerprint(opts, preset_root)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    token = secrets.token_urlsafe(32)
    with _PREVIEW_PLAN_LOCK:
        now = time.monotonic()
        for old, (created, _) in list(_PREVIEW_PLANS.items()):
            if now - created > _PREVIEW_PLAN_TTL:
                _PREVIEW_PLANS.pop(old, None)
        _PREVIEW_PLANS[token] = (now, fingerprint)
        while len(_PREVIEW_PLANS) > 64:
            _PREVIEW_PLANS.popitem(last=False)
    result["plan_token"] = token
    return result


def apply_preview_plan(opts: NormalizeOptions, preset_root: Path, token: str) -> Dict:
    with _PREVIEW_PLAN_LOCK:
        saved = _PREVIEW_PLANS.pop(token, None)
    if not saved or time.monotonic() - saved[0] > _PREVIEW_PLAN_TTL:
        return {"ok": False, "error": "Preview expired or already applied. Generate a new preview."}
    try:
        current = _plan_fingerprint(opts, preset_root)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"Preview outdated: {exc}"}
    if current != saved[1]:
        return {"ok": False, "error": "Preview outdated: options or dataset changed. Generate a new preview."}
    return apply_normalization(opts, preset_root)


def clean_input_list(raw: str) -> Set[str]:
    """
    Accepts comma/newline separated strings and returns a clean set of tags.
    """
    if not raw:
        return set()
    parts = []
    for line in raw.replace("\r", "\n").split("\n"):
        for token in line.split(","):
            val = token.strip()
            if val:
                parts.append(val)
    return {tag_compare_key(tag) for tag in parts if tag_compare_key(tag)}


def _resolve_preset_target(preset_root: Path, preset_type: str, preset_file: str) -> Path:
    ptype = (preset_type or "").strip() or "default"
    fname = (preset_file or "").strip()
    if not fname:
        raise ValueError("preset_file is required")
    if Path(fname).is_absolute():
        raise ValueError("Invalid preset file path")
    if Path(ptype).is_absolute():
        raise ValueError("Invalid preset type path")

    base = (preset_root / ptype).resolve()
    target = (base / fname).resolve()
    if base != target and base not in target.parents:
        raise ValueError("Invalid preset path")
    return target


def load_preset(preset_root: Path, preset_type: str, preset_file: str) -> Dict:
    target = _resolve_preset_target(preset_root, preset_type, preset_file)
    if not target.exists():
        raise FileNotFoundError(f"Preset not found: {target}")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(f"Failed to parse preset: {target} ({exc})")


def list_preset_files(preset_root: Path, preset_type: str) -> List[str]:
    base = (preset_root / (preset_type.strip() or "default")).resolve()
    root = preset_root.resolve()
    if root != base and root not in base.parents:
        return []
    if not base.exists() or not base.is_dir():
        return []
    return sorted([p.name for p in base.glob("*.json") if p.is_file()])


def parse_tag_file(path: Path) -> TagFile:
    """
    Parse a Danbooru-style tag txt into TagFile object.
    Supports optional '#optional:' and '#warning:' blocks.
    """
    try:
        text, used_encoding, had_replacement = read_text_best_effort(path)
    except Exception as exc:
        return TagFile(path=path, main=[], optional=[], warning=f"Failed reading file: {exc}")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() or ln.startswith("#warning:")]
    main_line = ""
    optional: List[str] = []
    warning: Optional[str] = None

    for line in lines:
        lower = line.lower()
        if lower.startswith("#optional:"):
            optional = normalize_caption_tags(line.split(":", 1)[1].split(","))
        elif lower.startswith("#warning:"):
            warning = line.split(":", 1)[1].strip()
        elif not main_line:
            main_line = line
        else:
            # Additional non-block lines are appended to main tags
            main_line = f"{main_line}, {line}"

    main_tags = normalize_caption_tags(main_line.split(",")) if main_line else []
    if had_replacement:
        decode_warning = f"Decoded with fallback ({used_encoding})"
        warning = f"{warning} | {decode_warning}" if warning else decode_warning
    return TagFile(path=path, main=main_tags, optional=optional, warning=warning, original_text=text)


def format_tag_file(tag_file: TagFile) -> str:
    lines = []
    if tag_file.main:
        lines.append(", ".join(normalize_caption_tags(tag_file.main, protected_literals=tag_file.protected_literals)))
    else:
        lines.append("")
    if tag_file.optional:
        lines.append("#optional: " + ", ".join(normalize_caption_tags(tag_file.optional, protected_literals=tag_file.protected_literals)))
    if tag_file.warning:
        lines.append("#warning: " + tag_file.warning)
    return "\n".join(lines).strip() + "\n"


def _dedup(seq: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in seq:
        value = to_caption_tag(item)
        key = tag_compare_key(value)
        if key and key not in seen:
            out.append(value)
            seen.add(key)
    return out


def _sort_tags(tags: List[str], priority_groups: List[List[str]]) -> List[str]:
    ordered: List[str] = []
    remaining = list(tags)
    priority_keys = [tag_compare_key(tag) for group in priority_groups or [] for tag in group]
    for wanted in priority_keys:
        for tag in list(remaining):
            if tag_compare_key(tag) == wanted:
                ordered.append(tag)
                remaining.remove(tag)
                break
    ordered.extend(sorted(remaining))
    return ordered


def _compile_regex(patterns: List[str]) -> List[re.Pattern]:
    out = []
    for pat in patterns or []:
        try:
            out.append(re.compile(pat, flags=re.IGNORECASE))
        except re.error:
            continue
    return out


def _matches_any(tag: str, patterns: List[re.Pattern]) -> bool:
    return any(pat.search(tag_compare_key(tag)) for pat in patterns)


def collect_tag_files(root: Path, recursive: bool, image_exts: List[str], create_missing_txt: bool) -> List[Path]:
    """
    Collect .txt files that have a matching image (by stem). Optionally create
    missing .txt paths without writing files.
    """
    exts = set([e.lower() if e.startswith(".") else f".{e.lower()}" for e in image_exts or DEFAULT_IMAGE_EXTS])
    tag_paths: Set[Path] = set()
    iterator = root.rglob("*") if recursive else root.iterdir()
    for p in iterator:
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in exts:
            txt = p.with_suffix(".txt")
            if txt.exists():
                tag_paths.add(txt)
            elif create_missing_txt:
                tag_paths.add(txt)
        elif suffix == ".txt":
            # Only include .txt that pairs with an image
            has_match = any((p.with_suffix(ext)).exists() for ext in exts)
            if has_match:
                tag_paths.add(p)
    return sorted(tag_paths, key=lambda x: x.as_posix().lower())


def _root_key(path: Path) -> str:
    try:
        return str(path.resolve())
    except Exception:
        return str(path)


def _preset_key(preset: Dict) -> str:
    try:
        return json.dumps(preset or {}, sort_keys=True)
    except Exception:
        return str(preset or {})


def _scan_cache_key(root: Path, opts: NormalizeOptions, preset: Dict) -> str:
    payload = {
        "root": _root_key(root),
        "recursive": bool(opts.recursive),
        "include_missing_txt": bool(opts.include_missing_txt),
        "image_exts": [str(x).lower() for x in (opts.image_exts or [])],
        "preset_type": str(opts.preset_type or ""),
        "preset_file": str(opts.preset_file or ""),
        "background_threshold": opts.background_threshold,
        "preset": _preset_key(preset),
    }
    return json.dumps(payload, sort_keys=True)


def _scan_signature(tag_files: List[Path]) -> Tuple[int, int, int, int]:
    count = len(tag_files)
    size_sum = 0
    mtime_sum = 0
    latest_mtime = 0
    for path in tag_files:
        try:
            stat = path.stat()
            size = int(stat.st_size)
            mtime = int(stat.st_mtime_ns)
        except Exception:
            size = 0
            mtime = 0
        size_sum += size
        mtime_sum += mtime
        if mtime > latest_mtime:
            latest_mtime = mtime
    return count, size_sum, mtime_sum, latest_mtime


def _cache_get_scan_context(cache_key: str, signature: Tuple[int, int, int, int]) -> Optional[ScanContext]:
    entry = _SCAN_CONTEXT_CACHE.get(cache_key)
    if not entry:
        return None
    if entry.signature != signature:
        _SCAN_CONTEXT_CACHE.pop(cache_key, None)
        return None
    _SCAN_CONTEXT_CACHE.move_to_end(cache_key)
    return entry.context


def _cache_put_scan_context(
    cache_key: str,
    root: Path,
    signature: Tuple[int, int, int, int],
    context: ScanContext,
):
    _SCAN_CONTEXT_CACHE[cache_key] = _ScanCacheEntry(
        root=_root_key(root),
        signature=signature,
        context=context,
    )
    _SCAN_CONTEXT_CACHE.move_to_end(cache_key)
    while len(_SCAN_CONTEXT_CACHE) > _SCAN_CONTEXT_CACHE_MAX:
        _SCAN_CONTEXT_CACHE.popitem(last=False)


def _invalidate_scan_cache_for_root(root: Path):
    root_key = _root_key(root)
    for key, entry in list(_SCAN_CONTEXT_CACHE.items()):
        if entry.root == root_key:
            _SCAN_CONTEXT_CACHE.pop(key, None)


def _build_scan_context(
    opts: NormalizeOptions, preset_root: Path, preset_payload: Optional[Dict] = None
) -> Tuple[Optional[ScanContext], Optional[str]]:
    root = readable_path(str(opts.dataset_path))
    if not root.exists() or not root.is_dir():
        return None, f"Dataset folder not found: {root}"

    try:
        preset = preset_payload or load_preset(preset_root, opts.preset_type, opts.preset_file)
    except Exception as exc:
        return None, str(exc)

    tag_files = collect_tag_files(root, opts.recursive, opts.image_exts, opts.include_missing_txt)
    cache_key = _scan_cache_key(root, opts, preset)
    signature = _scan_signature(tag_files)
    cached = _cache_get_scan_context(cache_key, signature)
    if cached is not None:
        return cached, None

    parsed: List[TagFile] = []
    counts: Counter = Counter()
    for path in tag_files:
        tf = parse_tag_file(path) if path.exists() else TagFile(path=path, original_text="")
        parsed.append(tf)
        counts.update(tf.main)
        counts.update(tf.optional)

    total_files = len(parsed)
    rules = preset.get("rules", {})
    block_specific = {
        tag_compare_key(tag)
        for tag in (rules.get("background_policy") or {}).get("block_specific") or []
    }
    threshold = opts.background_threshold
    if threshold is None:
        threshold = (rules.get("background_policy") or {}).get("frequency_threshold")

    rare_tags: List[str] = []
    if threshold and total_files:
        for tag, cnt in counts.items():
            if (cnt / total_files) < float(threshold):
                rare_tags.append(tag)

    context = ScanContext(
        root=root,
        preset=preset,
        tag_files=tag_files,
        parsed=parsed,
        tag_counts=counts,
        total_files=total_files,
        block_specific=block_specific,
        rare_tags=sorted(rare_tags),
        top_tags=counts.most_common(50),
    )
    _cache_put_scan_context(cache_key, root, signature, context)
    return context, None


def scan_dataset(opts: NormalizeOptions, preset_root: Path, preset_payload: Optional[Dict] = None) -> Dict:
    context, err = _build_scan_context(opts, preset_root, preset_payload=preset_payload)
    if err or context is None:
        return {"ok": False, "error": err or "Failed building scan context"}

    sample = [
        {"file": str(tf.path), "main": tf.main, "optional": tf.optional, "warning": tf.warning}
        for tf in context.parsed[: min(10, len(context.parsed))]
    ]

    return {
        "ok": True,
        "total_files": context.total_files,
        "tag_files": len(context.tag_files),
        "tag_counts": context.tag_counts,
        "top_tags": context.top_tags,
        "rare_tags": context.rare_tags,
        "block_specific_hits": [
            tag.replace("_", " ")
            for tag in context.block_specific
            if any(tag_compare_key(counted) == tag for counted in context.tag_counts)
        ],
        "sample": sample,
    }


def _apply_background_policy(
    main: List[str],
    optional: List[str],
    policy: Dict,
    stats: Dict,
    keep: Set[str],
    move_unknown_to_optional: bool,
    threshold_override: Optional[float],
) -> Tuple[List[str], List[str], List[str]]:
    moved: List[str] = []
    main_out: List[str] = []
    optional_out: List[str] = list(optional)
    if not policy:
        return main, optional, moved

    allow_general = {tag_compare_key(tag) for tag in policy.get("allow_general") or []}
    block_specific = {tag_compare_key(tag) for tag in policy.get("block_specific") or []}
    move_specific = bool(policy.get("move_specific_to_optional"))
    threshold = threshold_override if threshold_override is not None else policy.get("frequency_threshold")
    total_files = stats.get("total_files") or 0
    counts: Counter = stats.get("tag_counts") or Counter()

    for tag in main:
        key = tag_compare_key(tag)
        if key in keep:
            main_out.append(tag)
            continue

        if key in block_specific:
            if move_specific:
                optional_out.append(tag)
                moved.append(tag)
            # else drop
            continue

        # Frequency-based optional move
        freq = (counts.get(tag, 0) / total_files) if total_files else 1.0
        if threshold and freq < float(threshold) and key not in allow_general:
            optional_out.append(tag)
            moved.append(tag)
            continue

        # Unknown background tag handling
        if move_unknown_to_optional and key not in allow_general:
            optional_out.append(tag)
            moved.append(tag)
            continue

        main_out.append(tag)

    return main_out, optional_out, moved


def normalize_record(
    record: TagFile,
    preset: Dict,
    opts: NormalizeOptions,
    stats: Dict,
) -> Tuple[TagFile, Dict]:
    rules = preset.get("rules", {})
    keep_tags = {tag_compare_key(tag) for tag in rules.get("keep_tags") or []}
    keep_tags.update(tag_compare_key(tag) for tag in opts.extra_keep)
    keep_tags.update(tag_compare_key(tag) for tag in opts.identity_tags)

    remove_tags = {tag_compare_key(tag) for tag in rules.get("remove_tags") or []}
    remove_tags.update(tag_compare_key(tag) for tag in opts.extra_remove)
    remove_regex = _compile_regex(rules.get("remove_regex") or [])

    replace_map: Dict[str, str] = {
        tag_compare_key(old): to_caption_tag(new)
        for old, new in (rules.get("replace_map") or {}).items()
        if tag_compare_key(old)
    }
    optional_handling = rules.get("optional_handling") or {}
    move_opt_tags = {tag_compare_key(tag) for tag in optional_handling.get("move_to_optional_tags") or []}
    move_opt_regex = _compile_regex(optional_handling.get("move_to_optional_regex") or [])

    sort_cfg = rules.get("sort") or {}
    sort_enabled = bool(sort_cfg.get("enabled")) and opts.normalize_order
    priority_groups = sort_cfg.get("priority_groups") or []

    policy = rules.get("background_policy") or {}
    background_enabled = bool(policy.get("enabled"))

    actions: Dict[str, int] = {"removed": 0, "replaced": 0, "dedup": 0, "moved_optional": 0, "sorted": 0}

    before_text = record.original_text if record.original_text is not None else format_tag_file(record)
    main = list(record.main)
    optional = list(record.optional)
    pinned_raw = [t for t in (opts.pinned_tags or []) if t]
    pinned_order = list(dict.fromkeys(pinned_raw))
    pinned_by_key = {tag_compare_key(tag): tag for tag in pinned_order}
    present_keys = {tag_compare_key(tag) for tag in main + optional}
    pinned_present = [tag for tag in pinned_order if tag_compare_key(tag) in present_keys]
    if pinned_present:
        main = [t for t in main if tag_compare_key(t) not in pinned_by_key]
        optional = [t for t in optional if tag_compare_key(t) not in pinned_by_key]
        keep_tags.update(pinned_by_key)

    # 1) trim
    if rules.get("trim"):
        main = [t.strip() for t in main if t.strip()]
        optional = [t.strip() for t in optional if t.strip()]

    # 2) replace map
    if replace_map:
        new_main = [replace_map.get(tag_compare_key(t), t) for t in main]
        new_optional = [replace_map.get(tag_compare_key(t), t) for t in optional]
        actions["replaced"] = sum(1 for a, b in zip(main, new_main) if a != b) + sum(
            1 for a, b in zip(optional, new_optional) if a != b
        )
        main, optional = new_main, new_optional

    # 3) remove rules (keep wins)
    filtered_main: List[str] = []
    filtered_optional: List[str] = []
    for tag in main:
        key = tag_compare_key(tag)
        if key in keep_tags:
            filtered_main.append(tag)
            continue
        if key in remove_tags or _matches_any(tag, remove_regex):
            actions["removed"] += 1
            continue
        filtered_main.append(tag)
    for tag in optional:
        key = tag_compare_key(tag)
        if key in keep_tags:
            filtered_optional.append(tag)
            continue
        if key in remove_tags or _matches_any(tag, remove_regex):
            actions["removed"] += 1
            continue
        filtered_optional.append(tag)
    main = filtered_main
    optional = filtered_optional

    # 4) dedup main/optional
    if rules.get("dedup"):
        dedup_main = _dedup(main)
        dedup_optional = _dedup(optional)
        actions["dedup"] = (len(main) - len(dedup_main)) + (len(optional) - len(dedup_optional))
        main, optional = dedup_main, dedup_optional

    # 5) optional handling specific tags
    moved_now: List[str] = []
    new_main: List[str] = []
    for tag in main:
        key = tag_compare_key(tag)
        if key in keep_tags:
            new_main.append(tag)
        elif key in move_opt_tags or _matches_any(tag, move_opt_regex):
            optional.append(tag)
            moved_now.append(tag)
        else:
            new_main.append(tag)
    if moved_now:
        actions["moved_optional"] += len(moved_now)
    main = new_main

    # 5b) background policy
    if background_enabled:
        main, optional, moved_bg = _apply_background_policy(
            main,
            optional,
            policy,
            stats,
            keep_tags,
            opts.move_unknown_background_to_optional,
            opts.background_threshold,
        )
        actions["moved_optional"] += len(moved_bg)

    # 6) sort
    if sort_enabled:
        main = _sort_tags(main, priority_groups)
        optional = _sort_tags(optional, priority_groups)
        actions["sorted"] = 1

    # Final dedup to catch duplicates introduced during moves
    main = _dedup(main)
    optional = _dedup(optional)

    if pinned_present:
        main = _dedup(pinned_present + main)

    after = TagFile(
        path=record.path,
        main=main,
        optional=optional,
        warning=record.warning,
        protected_literals=pinned_present,
    )
    after_text = format_tag_file(after)

    changed = before_text.strip() != after_text.strip()
    return after, {"before": before_text, "after": after_text, "actions": actions, "changed": changed}


def dry_run(opts: NormalizeOptions, preset_root: Path, preset_payload: Optional[Dict] = None) -> Dict:
    context, err = _build_scan_context(opts, preset_root, preset_payload=preset_payload)
    if err or context is None:
        return {"ok": False, "error": err or "Failed building scan context"}
    stats = {
        "total_files": context.total_files,
        "tag_counts": context.tag_counts,
    }

    previews = []
    changed_count = 0
    action_totals = Counter()
    for tf in context.parsed:
        after, meta = normalize_record(tf, context.preset, opts, stats)
        if not tf.path.exists():
            meta["changed"] = True
            meta["actions"]["create_missing"] = 1
        if meta["changed"]:
            changed_count += 1
            action_totals.update(meta["actions"])
        if meta["changed"] and len(previews) < opts.preview_limit:
            previews.append(
                {
                    "file": str(tf.path),
                    "before": meta["before"],
                    "after": meta["after"],
                    "changed": meta["changed"],
                    "actions": meta["actions"],
                }
            )

    return {
        "ok": True,
        "stats": {"total_files": stats["total_files"], "tag_files": len(context.tag_files)},
        "changed_files": changed_count,
        "unchanged_files": len(context.parsed) - changed_count,
        "actions": dict(action_totals),
        "previews": previews,
    }


def _make_backup(path: Path) -> Tuple[bool, str]:
    try:
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        bak = path.with_suffix(path.suffix + ".bak")
        if bak.exists():
            bak = path.with_suffix(path.suffix + f".{stamp}.bak")
        shutil.copy2(path, bak)
        return True, str(bak)
    except Exception as exc:
        return False, str(exc)


def apply_normalization(opts: NormalizeOptions, preset_root: Path, preset_payload: Optional[Dict] = None) -> Dict:
    context, err = _build_scan_context(opts, preset_root, preset_payload=preset_payload)
    if err or context is None:
        return {"ok": False, "error": err or "Failed building scan context"}
    stats = {
        "total_files": context.total_files,
        "tag_counts": context.tag_counts,
    }

    changed_files = 0
    actions_total = Counter()
    backups_made = 0

    for tf in context.parsed:
        after, meta = normalize_record(tf, context.preset, opts, stats)
        missing = not tf.path.exists()
        if missing:
            meta["changed"] = True
            meta["actions"]["create_missing"] = 1
        if not meta["changed"]:
            continue
        if opts.backup_enabled and not missing:
            backup_ok, backup_info = _make_backup(tf.path)
            if not backup_ok:
                _invalidate_scan_cache_for_root(context.root)
                return {
                    "ok": False,
                    "error": f"Backup failed for {tf.path}: {backup_info}; {changed_files} captions already written.",
                    "changed_files": changed_files, "backups_made": backups_made,
                }
            backups_made += 1
        try:
            if missing:
                with tf.path.open("x", encoding="utf-8") as stream:
                    stream.write(meta["after"])
            else:
                tf.path.write_text(meta["after"], encoding="utf-8")
        except Exception as exc:
            _invalidate_scan_cache_for_root(context.root)
            return {"ok": False, "error": f"Failed writing {tf.path}: {exc}; {changed_files} captions already written.", "changed_files": changed_files, "backups_made": backups_made}
        changed_files += 1
        actions_total.update(meta["actions"])

    _invalidate_scan_cache_for_root(context.root)
    summary = {
        "ok": True,
        "total_files": len(context.parsed),
        "changed_files": changed_files,
        "backups_made": backups_made,
        "actions": dict(actions_total),
    }
    return summary
