from typing import List
import os
import re
import shutil
import string
import hashlib
import json
import secrets
import threading
import time
from collections import OrderedDict

from utils.io import readable_path, ensure_out_dir
from utils.parse import parse_bool, parse_exts
from utils.tool_result import build_tool_result

_MOVE_PREVIEWS = OrderedDict()
_MOVE_PREVIEW_LOCK = threading.Lock()
_COMBINE_LOCK = threading.Lock()
_MOVE_PREVIEW_TTL = 15 * 60


class _SourceValidationError(ValueError):
    def __init__(self, message, source_errors):
        super().__init__(message)
        self.source_errors = source_errors


def _source_paths(form):
    raw = [(form.get('folder_a') or '').strip(), (form.get('folder_b') or '').strip()]
    for block in (form.get('source_folders') or '', form.get('extra_folders') or ''):
        raw.extend(line.strip() for line in str(block).splitlines())
    folders = []
    seen = {}
    modern_form = not any((form.get(key) or '').strip() for key in ('folder_a', 'folder_b', 'extra_folders'))
    for value in filter(None, raw):
        if not value.strip().strip('"').strip("'").strip():
            raise _SourceValidationError('Empty source folder path.', {value: 'Enter a folder path.'})
        folder = readable_path(value)
        key = os.path.normcase(str(folder.resolve()))
        if key not in seen:
            seen[key] = value
            folders.append(folder)
        elif modern_form:
            raise _SourceValidationError('Duplicate source folder: ' + value,
                                         {seen[key]: 'Folder already added.', value: 'Folder already added.'})
    return folders


def _move_fingerprint(form):
    folders = _source_paths(form)
    out = readable_path((form.get('out_dir') or '').strip())
    snapshot = {
        'folders': [str(folder.resolve()) for folder in folders],
        'output': str(out.resolve()),
        'suffix': form.get('suffix_combine', '_B'),
        'exts': parse_exts(form.get('exts_combine'), default=['.jpg', '.jpeg', '.png', '.webp']),
        'move': parse_bool(form.get('move_instead'), default=False),
        'files': [],
    }
    for folder in folders + [out]:
        entries = []
        if folder.is_dir():
            for path in sorted(folder.iterdir(), key=lambda item: item.name.lower()):
                if path.is_file():
                    stat = path.stat()
                    entries.append((path.name, stat.st_size, stat.st_mtime_ns))
        snapshot['files'].append(entries)
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode('utf-8')).hexdigest()


def _inspect(form):
    """Build the same read-only plan for preview and execution."""
    folders = _source_paths(form)
    out_raw = (form.get('out_dir') or '').strip()
    if not out_raw:
        raise ValueError('Output folder is required.')
    if len(folders) < 2:
        raise ValueError('Please provide at least 2 distinct source dataset folders.')
    invalid = [str(folder) for folder in folders if not folder.is_dir()]
    if invalid:
        raise _SourceValidationError('Source folder(s) not found: ' + '; '.join(invalid),
                                     {path: 'Folder not found or is not a directory.' for path in invalid})
    out = readable_path(out_raw)
    if out.exists() and not out.is_dir():
        raise ValueError('Output path is not a folder.')
    if any(out.resolve() == folder.resolve() for folder in folders):
        raise ValueError('Output must not be the same as a source folder.')
    move = parse_bool(form.get('move_instead'), default=False)
    if move and any(_path_within(str(out), str(folder)) for folder in folders):
        raise ValueError('Move output must be outside every source folder.')
    suffix = (str(form.get('suffix_combine') or '').strip() or '_B')
    if any(char in suffix for char in '/\\<>:"|?*') or any(ord(char) < 32 for char in suffix):
        raise ValueError('Starting suffix contains invalid filename characters.')
    exts = parse_exts(form.get('exts_combine'), default=['.jpg', '.jpeg', '.png', '.webp'])
    if '.txt' in exts:
        raise ValueError('Image extensions must not include .txt.')
    datasets = []
    for folder in folders:
        entries = sorted((p for p in folder.iterdir() if p.is_file()),
                         key=lambda p: (p.name.casefold(), p.name))
        images = [p for p in entries if p.suffix.lower() in exts]
        captions = {}
        for p in entries:
            if p.suffix.lower() == '.txt':
                captions.setdefault(p.stem.casefold(), []).append(p)
        image_counts = {}
        for p in images:
            key = p.stem.casefold()
            image_counts[key] = image_counts.get(key, 0) + 1
        pairs, missing, ambiguous = [], 0, 0
        for image in images:
            key = image.stem.casefold()
            matches = captions.get(key, [])
            if not matches:
                missing += 1
            elif len(matches) != 1 or image_counts[key] != 1:
                ambiguous += 1
            else:
                pairs.append((image, matches[0]))
        datasets.append({'folder': folder, 'pairs': pairs, 'missing': missing,
                         'ambiguous': ambiguous, 'images': len(images)})
    base = max(range(len(datasets)), key=lambda i: len(datasets[i]['pairs']))
    others = [i for i in range(len(datasets)) if i != base]
    suffixes = dict(zip(others, _build_suffixes(suffix, len(others))))
    output_entries = list(out.iterdir()) if out.is_dir() else []
    occupied = {p.name.casefold() for p in output_entries}
    # Reserve stems even for orphaned output images with a different extension.
    pair_exts = set(exts) | {'.txt', '.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    occupied_stems = {p.stem.casefold() for p in output_entries if p.suffix.lower() in pair_exts}
    plan = []
    for index in [base] + others:
        for image, caption in datasets[index]['pairs']:
            stem = image.stem + suffixes.get(index, '')
            bump = 0
            while True:
                target_stem = stem if not bump else f'{stem}_{bump}'
                target_image = out / (target_stem + image.suffix.lower())
                target_caption = out / (target_stem + '.txt')
                names = {target_image.name.casefold(), target_caption.name.casefold()}
                if not names.intersection(occupied) and target_stem.casefold() not in occupied_stems:
                    occupied.update(names)
                    occupied_stems.add(target_stem.casefold())
                    plan.append((index, image, caption, target_image, target_caption, bool(bump)))
                    break
                bump += 1
    return folders, out, datasets, base, suffixes, plan


def preview(form):
    try:
        move = parse_bool(form.get('move_instead'), default=False)
        before = _move_fingerprint(form) if move and (form.get('out_dir') or '').strip() else None
        folders, out, datasets, base, suffixes, plan = _inspect(form)
        if move and before != _move_fingerprint(form):
            raise ValueError('Files changed during preview. Scan again.')
        result = {
            'ok': True, 'sources': [str(folder) for folder in folders],
            'pairs': len(plan), 'conflicts': sum(item[-1] for item in plan),
            'output_path': str(out), 'base_index': base,
            'missing_sidecars_skipped': sum(d['missing'] for d in datasets),
            'ambiguous_skipped': sum(d['ambiguous'] for d in datasets),
            'source_details': [
                {'path': str(d['folder']), 'pairs': len(d['pairs']), 'images': d['images'],
                 'missing': d['missing'], 'ambiguous': d['ambiguous'],
                 'base': i == base, 'suffix': suffixes.get(i, '')}
                for i, d in enumerate(datasets)
            ],
            'examples': [{'source': str(image), 'image': dest.name, 'caption': txt.name}
                         for _, image, _, dest, txt, _ in plan[:12]],
        }
        if move and plan:
            token = secrets.token_urlsafe(32)
            with _MOVE_PREVIEW_LOCK:
                now = time.monotonic()
                for old, (created, _) in list(_MOVE_PREVIEWS.items()):
                    if now - created > _MOVE_PREVIEW_TTL:
                        _MOVE_PREVIEWS.pop(old, None)
                _MOVE_PREVIEWS[token] = (now, before)
                while len(_MOVE_PREVIEWS) > 32:
                    _MOVE_PREVIEWS.popitem(last=False)
            result['plan_token'] = token
        return result
    except _SourceValidationError as exc:
        return {'ok': False, 'error': str(exc), 'source_errors': exc.source_errors}
    except (OSError, ValueError, RuntimeError) as exc:
        return {'ok': False, 'error': str(exc)}


def preview_move(form):
    # Keep the existing API and one-time token contract.
    return preview({**form, 'move_instead': True})


def _consume_move_preview(form):
    token = (form.get('move_plan_token') or '').strip()
    with _MOVE_PREVIEW_LOCK:
        saved = _MOVE_PREVIEWS.pop(token, None)
    return bool(saved and time.monotonic() - saved[0] <= _MOVE_PREVIEW_TTL and saved[1] == _move_fingerprint(form))

def _label_for_index(idx: int) -> str:
    if idx < 26:
        return chr(ord("A") + idx)
    return f"Set {idx + 1}"

def _auto_suffix(base: str, index: int) -> str:
    if index <= 1:
        return base
    if re.match(r".*_[A-Za-z]$", base):
        prefix = base[:-1]
        letter = base[-1]
        alphabet = string.ascii_uppercase if letter.isupper() else string.ascii_lowercase
        pos = alphabet.find(letter)
        if pos >= 0:
            new_pos = pos + (index - 1)
            if new_pos < len(alphabet):
                return prefix + alphabet[new_pos]
    return f"{base}{index}"

def _build_suffixes(base_suffix: str, count: int) -> List[str]:
    base = (base_suffix or "").strip() or "_B"
    return [_auto_suffix(base, i + 1) for i in range(count)]


def _path_within(path: str, root: str) -> bool:
    try:
        path_resolved = readable_path(path).resolve()
        root_resolved = readable_path(root).resolve()
    except Exception:
        return False
    return path_resolved == root_resolved or root_resolved in path_resolved.parents


def _transfer_pair(src_img, src_txt, dst_img, dst_txt, move: bool):
    if move:
        moved = []
        try:
            shutil.move(str(src_img), str(dst_img))
            moved.append((dst_img, src_img))
            shutil.move(str(src_txt), str(dst_txt))
            moved.append((dst_txt, src_txt))
            return True, ""
        except Exception as exc:
            rollback_errors = []
            for moved_path, original_path in reversed(moved):
                try:
                    if not moved_path.exists():
                        continue
                    if original_path.exists():
                        rollback_errors.append(
                            f"cannot rollback {moved_path.name}; source exists: {original_path}"
                        )
                        continue
                    shutil.move(str(moved_path), str(original_path))
                except Exception as rollback_exc:
                    rollback_errors.append(f"{moved_path.name}: {rollback_exc}")
            message = str(exc)
            if rollback_errors:
                message = f"{message} | rollback issues: {'; '.join(rollback_errors)}"
            return False, message

    created = []
    try:
        for source, target in ((src_img, dst_img), (src_txt, dst_txt)):
            # Exclusively claim a new path and track it before copying so a failed
            # copy is cleaned up too, never an existing destination file.
            with target.open('xb'):
                pass
            created.append(target)
            shutil.copy2(str(source), str(target))
        return True, ""
    except Exception as exc:
        cleanup_errors = []
        for created_path in reversed(created):
            try:
                if created_path.exists():
                    created_path.unlink()
            except Exception as cleanup_exc:
                cleanup_errors.append(f"{created_path.name}: {cleanup_exc}")
        message = str(exc)
        if cleanup_errors:
            message = f"{message} | cleanup issues: {'; '.join(cleanup_errors)}"
        return False, message


def handle(form, ctx):
    if not _COMBINE_LOCK.acquire(blocking=False):
        return build_tool_result('combine', ['Another combine operation is running.'],
                                 ok=False, error='Another combine operation is running.', scope='Combine Dataset')
    try:
        return _execute(form)
    finally:
        _COMBINE_LOCK.release()


def _execute(form):
    lines: List[str] = []

    def _done(ok, error='', **result):
        return build_tool_result('combine', lines, ok=ok, error=error,
                                 scope='Combine Dataset', **result)

    move = parse_bool(form.get('move_instead'), default=False)
    try:
        folders, out, datasets, base, suffixes, plan = _inspect(form)
        if move and not _consume_move_preview(form):
            raise ValueError('Move preview is missing or outdated. Preview the pairs again before moving.')
        if not plan:
            raise ValueError('No valid image + caption pairs found.')
        ensure_out_dir(out)
    except (OSError, ValueError, RuntimeError) as exc:
        lines.append(str(exc))
        return _done(False, str(exc))

    lines.append(f"Datasets: {len(datasets)} | Output: {out}")
    for i, dataset in enumerate(datasets):
        lines.append(f"Source {_label_for_index(i)}: {dataset['folder']} "
                     f"(pairs: {len(dataset['pairs'])}, missing: {dataset['missing']}, "
                     f"ambiguous: {dataset['ambiguous']})")
        lines.append("  Base set (no suffix)" if i == base else f"  Suffix: {suffixes[i]}")
    missing = sum(d['missing'] for d in datasets)
    ambiguous = sum(d['ambiguous'] for d in datasets)
    changed = errors = conflicts = 0
    for _, image, caption, dest, txt, conflict in plan:
        # Do not overwrite a target that appeared after planning.
        if os.path.lexists(dest) or os.path.lexists(txt):
            ok, error = False, 'Destination changed after planning; retry with a fresh preview.'
        else:
            ok, error = _transfer_pair(image, caption, dest, txt, move)
        if ok:
            changed += 1
            conflicts += int(conflict)
        else:
            errors += 1
            lines.append(f"[ERROR] {image}: {error}")
    lines.append(f"{'Moved' if move else 'Copied'} {changed} pairs. "
                 f"Skipped: {missing + ambiguous}. Collision renames: {conflicts}. Errors: {errors}.")
    return _done(errors == 0, '' if not errors else f'{errors} pair transfer(s) failed.',
                 state='partial' if errors and changed else 'failed' if errors else 'completed',
                 scanned=sum(d['images'] for d in datasets), changed=changed,
                 skipped=missing + ambiguous, conflicts=conflicts, errors=errors,
                 warnings=missing + ambiguous, output_path=str(out),
                 issues=[line for line in lines if line.startswith('[ERROR]')],
                 next_action='Review failed pairs and retry.' if errors else 'Inspect the combined output.')
