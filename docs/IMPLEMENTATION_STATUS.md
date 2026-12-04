# BatchBench Implementation Status

## 2026-12-02 EPUB extraction workspace

- Replaced the flat form with a two-column Assembly workspace, separate file/folder selection, conditional numbering, illustrative/live filename and output-tree previews, and collapsed advanced options. The native file picker reuses the local Windows picker; manual paths remain supported.
- Dedicated Preview and Extract actions use the shared registered tool endpoint. Preview plans actual filenames without writing. Keep both preserves existing image and report files; workspace overwrite requires a matching reviewed plan and confirmation. Replacements are staged; duplicate sanitized book folders are rejected to prevent ambiguous output.
- Structured results distinguish reading-order fallback warnings, per-book errors, partial completion, image counts and report paths. Raw logs and open-output/report actions remain accessible. Existing archive extraction and reading-order discovery are retained.


## 2026-12-02 BB-01 loading and validation fixes

- Dataset Health forms opt out of the legacy page-navigation busy overlay; the scan owns its inline busy state. Corrected native numeric validation for the default 16 MP rule. Default list results use file icons and request only the inspected image; optional visible-row thumbnails load serially. Selection changes no longer recreate thumbnail elements. Browser regression cases cover the default rule and asynchronous scan/rules/caption-save flows; local runtime testing remains pending.

## 2026-12-02 BB-01 Dataset Health

- Upgraded the existing Health tab with Raw/WIP/Final policy, Quick/Deep local inspection, issue/file/statistics workspace, cancellable scan jobs, bounded metadata and thumbnail cache, guarded caption repair and Quick Fix previews/recovery.
- Shared read-only scanner with Workflow compatibility adapter. Fixed comma-space false warnings, tag-count/token-count confusion, ambiguous pairing and truncated findings. Interactive staging metadata is excluded; Workflow still guards export against remaining staging files.
- Retained the synchronous Health scan, caption and image endpoints, Home snapshot event, tab ID, and CLIP caption deep links. Added job/result APIs and focused Python/browser test cases.
- Runtime, browser, and Windows resource verification are pending; code changes alone are not final feature acceptance.

## 2026-12-02 Knowledge Base

- Replaced the Guide accordion with goal-based discovery, local full-content search, article navigation, visual examples, steps, parameter reference and limitations. Home and Dataset Health are covered alongside other tools; the existing Guide tab ID remains stable.
- README usage remains canonical. Explicit public-facing sections of dataset rules, decisions and product docs plus task-oriented tutorials supply other articles. The source section can be inspected in the reader; missing sources are flagged. No external API or new runtime dependency.
- Added browser-local saved/recent articles, deep links and non-modal contextual Help through the shared workspace bar. Opening a tool uses normal tab navigation and does not run it.
- Added focused Python and browser regression checks; full runtime and browser verification remain pending.

## 2026-12-02 Home Project Command Center
- Redesigned Home around active project, dataset overview, and compact recent-tool tiles; reused path context, existing tool routing, and Dataset Health audit. Unknown counts remain unknown; reports are held in the page session and potentially stale after editing tools. No automatic audit or new dependencies.
- Added a focused browser regression scenario with mocked audit responses. Local browser verification remains pending.

Last reviewed against the local working tree on 2026-10-03. Existing unrelated working-tree edits were preserved.

## 2026-12-02 Compact Workspace Navigation

- Refined the shared sidebar into expanded and icon-only desktop modes, with persistent
  category disclosures, filtered tool search, and mobile drawer focus behavior.
- Integrated the desktop brand and collapse control into the full-height sidebar,
  removing the redundant top bar; added a compact-mode search shortcut and retained
  a separate mobile opener beneath the desktop breakpoint. Existing tab targets,
  recent tools and lazy loading are retained.
- The project summary consumes live Tag Editor state for the matching project without
  extra scanning or persisted counts. The original workspace path controls remain intact.
- Added rendered-menu and browser regression coverage. Actual browser execution and
  visual verification remain pending.

## 2026-11-19 Guided Tagging design handoff

- Rebuilt the modal's desktop split, labeled stepper, adjacent requirement and
  selection-mode badges, and current-image caption preview with copy and expand.
- Grouped deduplicated recommendations by source, with live search and contextual
  provenance. Desktop session actions stay in the footer, with **More** on compact
  widths and **Retry draft save** after draft failures.
- Manual tags default to the current image. Bulk apply previews the affected
  filenames and validates that scope again at confirmation. Caption writes still
  use the existing explicit save flow.

## 2026-11-16 Tag Editor workspace polishing (task 004)

- Preserved the existing `neo` Guided Tagging changes and integrated desktop workspace.
- Added working-dataset counts and confirmed caption-write progress, labeled Autosuggest
  configuration, model readiness and real inspection phase/count/cancel/error states.
- Grouped browser finding/display controls; moved the counted Workspace toggle beside
  Refresh; retained hidden selections, pair staging/return, saved visibility and resizing.
- Unified card selection/preview feedback, removed nested maintenance disclosures, and
  added accurate scan empty states and paired-caption batch readiness/counts.
- Export reports included matching images independently of browser recursion, shows
  local error/loading feedback and keeps Download ZIP outside collapsed batch tools.
- Focused Python checks: 45 passed, 8 subtests passed. Four local Chromium suites cover
  the existing workflows and new mocked model/error states. Seven workspace widths
  and native 125%/150% browser zoom were checked.
- Details, ownership, acceptance evidence and limits: `docs/TAG_EDITOR_POLISHING.md`.

## 2026-11-16 Guided Tagging modal refinement

- Refined `neo` baseline `4959682` in the existing Bootstrap/vanilla JS workspace.
- Glossary browsing uses 12 initial entries, 24-result increments, full local search,
  category filters, direct draft selection, selected-state feedback and result counts.
- Selected tags include clearly marked live manual drafts, immediate counts and compact
  expansion controls. Recommendations retain their source styles and selection feedback.
- Desktop keeps the image, header and footer visible with a compact sticky step banner.
  Desktop/mobile navigation and saving reflect the same step-resolution rules.
- Draft and caption status are consolidated. Draft failures have an explicit retry action;
  bulk apply/undo report failed persistence and accurate changed-image counts. Tag clicks
  cannot trigger a caption write on the final step.
- Focused Python checks and two local Chromium workflow regressions passed. Screenshots
  cover five requested widths and short desktop heights. Zoom checks use equivalent CSS
  viewports; native zoom, real mobile keyboards and assistive technology remain unverified.
- See `docs/GUIDED_TAGGING_REFINEMENT.md` for behavior, audit ownership and verification.

## 2026-10-03 Guided Tagging mobile workspace

- Phone portrait and short landscape layouts use one modal scroll area. Only the contained image preview is sticky; a slim green current-image progress bar (`45/60`) and action rows scroll normally. The preview contracts while a tag input is active.
- Previous/next segment and image actions stay visible in separate full-width rows. The optional segment picker, image zoom controls, and session actions expand inline under More.
- Image filenames and autosave metadata stay available on desktop; mobile save errors appear beside Save & Next. Mobile tagging controls have larger touch targets, and Close stays available in the action row.
- The mobile Tools drawer hides the Tag Editor dock while open and keeps keyboard focus within the drawer.
- Desktop Guided Tagging gives the image more of the modal height. The complete caption stays on one line by default and expands with Show all tags.

## 2026-09-25 UI/workflow implementation

- Home now opens first, with direct Tag Editor and Dataset Health navigation, a collapsible desktop rail, and a searchable mobile drawer. Heavy Tag Editor, Workflow, Settings, and Glossary panes are deferred until opened. Bootstrap and icons are vendored locally.
- Shared path context separates project, dataset, source, output, and working roles. Tag Editor may derive an existing `<project>/dataset`; unrelated source/output inputs are not changed by project selection.
- Auto Tag Assist generates reviewable proposals before writing. Selected proposals use one-time tokens and source fingerprints; the packaged external Python worker can return proposals. Existing caption backup behavior remains on Apply.
- Dataset Normalization Apply is tied to a one-time fingerprinted preview and rejects changed options/files. Preview reports all scanned captions, changed/unchanged totals, and changed-only examples.
- Dataset Health reuses Workflow audit checks and supports guarded caption inspection/editing with paired image preview and stale-file detection.
- Guided Tagging is the first Tag Editor action, shows complete caption tags, distinguishes session autosave from `.txt` writes, and keeps Save & Next reachable in the mobile footer. Selected pair moves show scope and validate a fresh preview when used from the UI.
- Workflow keeps a compact normal path and moves uncommon rule controls under Advanced. Manual review carries project context back to Tag Editor and exposes Return to Workflow.
- Combine Dataset uses a source folder list. Move mode requires a fresh pair-count and collision preview. Webtoon Splitter, Stitch Groups, and Flatten & Renumber now put tuning controls under Advanced. Image → PNG avoids overwriting existing output names and reports collision renames.
- CLIP Token Check groups over-limit, near-limit, and longest captions with links into Dataset Health. Settings shows Guided Flow unsaved state and warns on navigation.
- A shared operation result component renders structured counts/issues/output before technical logs for normal form tools, while legacy service handlers continue to work.

Current scope: some specialized batch tools still use their existing form/result layouts, and legacy direct Tag Editor move APIs remain callable for compatibility. These are not yet fully migrated to the new preview/result pattern.

This document describes the repository as it exists now and separates implemented behavior from intended direction.

## Current Product State

BatchBench already functions as a broad local dataset-preparation application rather than a small collection of disconnected scripts.

The current navigation groups tools into image preparation, dataset assembly, tagging, workflow, and reference/settings areas.

## Implemented

### Tag Editor corrective desktop refinement (2026-11-15)

- Restored one main workspace; removed the unsuccessful launcher-only Tag Images / Manage Dataset split.
- Guided Tagging retains the original neo panel hierarchy and category colors, visible recommendations and glossary, direct segment access, grouped manual entry, and persistent image inspection.
- Filename and caption/selection filters operate on loaded images. Browser cards use compact caption summaries and keep full preview access. One contextual staging action replaces duplicated controls.
- Batch edits expose inspected/changed/unchanged/skipped/failed and backup counts; file-operation results remain visible after refresh. Folder maintenance is secondary to staging.
- Draft writes are serialized; close/unload guards preserve pending work. Save & Next prevents repeated writes and reports caption success separately from session-save failure.
- Segment navigation preserves pending manual text in its original segment. Image shortcuts no longer intercept typing in free mode.
- Selection updates preserve gallery thumbnails and focus. Caption writes defer dataset-wide gallery/tag refresh until the editor closes.
- Existing pair previews, conflict handling, backups, file return, and pipeline review wiring remain. See [Tag Editor workflow and verification](TAG_EDITOR_REDESIGN.md).

### Core local application

- Flask local web application.
- Shared Jinja/Bootstrap UI shell.
- Tab-based tool navigation.
- Shared local folder selection/path-oriented workflow.
- Runtime logs/status for batch operations.

### Dataset Tag Editor

- project initialization around `database/`, `dataset/`, `dataset/_temp/`, and `prompt.txt`,
- source image copy/move preparation,
- automatic creation of missing sidecar captions during initialization,
- manual caption editing,
- bulk tag operations,
- Guided Tagging Flow,
- prompt/cheat-sheet integration,
- local suggestion/glossary integration,
- persistent tagging session state,
- session reconciliation when images or guided segments change,
- preservation of missing historical session items without assigning them to a different image,
- Dataset Tag Editor-only mobile layout and touch controls for Guided Tagging, Dataset Browser, Bulk Tag CRUD, and Dataset Workspace, including a compact sticky Guided Tagging image preview, scrolling Save & Next action, keyboard-safe tag inputs/autosuggest, and touch-native Tagging Flow mapping controls,
- configurable Project Root browse base with remembered-project precedence,
- safe browser download of generated dataset ZIP files for remote/mobile use.

### Tag reference and suggestion system

- local Danbooru tag catalog,
- CSV/SQLite catalog data,
- local autocomplete/suggestion usage during typing,
- explicit catalog synchronization/import behavior,
- glossary/wiki support,
- Danbooru reference lookup.

### Auto Tag Assist

- curated CAFormer S36 dbv4 and WD SwinV2 v3 model profiles,
- explicit AnimeTimm RGB and SmilingWolf BGR preprocessing adapters,
- CAFormer ONNX Runtime CPU inference and per-tag optimized thresholds,
- writable-data model manager with background download and local-folder installation,
- reusable Jio7 semantic classification/filtering,
- fixed/MCUT threshold behavior,
- semantic tag policy support,
- character identity omission policy,
- custom keep/block rules,
- preview/review logging,
- replacement behavior,
- policy leak auditing,
- color-sanity filtering,
- local/cached model paths where configured.

### Guided Flow Context Suggestions

- explicit **Inspect Dataset** background job with progress and cancellation,
- CAFormer recommended by default while WD remains selectable,
- compact segment-routed Detected chips that require explicit user selection,
- Jio7 defaults that keep action, expression, object, setting, and other while hiding appearance/outfit classes,
- persistent resumable cache under `dataset/_temp/tag_suggestions/`,
- cache invalidation by image fingerprint, model/revision, sensitivity/threshold strategy, classifier version, and suggestion-policy version,
- inspection does not modify caption `.txt` files.

### Dataset normalization and review

- normalization presets/rules,
- tag modification workflows,
- CLIP token checking,
- pair/audit behavior in the dataset workflow.

### Dataset Workflow

Workflow presets currently cover concepts such as:

- raw images -> tagged dataset,
- existing captioned dataset -> final export,
- image preparation only.

The pipeline supports isolated working copies, reorderable/compiled steps, manual-review pauses, resume/status state, audit, and final export.

### Image and dataset utilities

The repository includes tools such as:

- Image -> PNG conversion,
- Photo Adjust,
- Brush Blur,
- Color Brush,
- Manga Palette Studio (four harmony modes, perceptual reference matching, local palette drafts, non-destructive image sampling and export),
- EPUB extraction,
- Webtoon Panel Splitter,
- Stitch Groups,
- Flatten & Renumber,
- Combine Dataset.

### Windows runtime

- Windows launcher/package support,
- packaged executable build scripts,
- user-data/resource path separation,
- system tray integration,
- shared writable data-root support through `BATCHBENCH_DATA_DIR`.

### Optional integrations

- Discord Rich Presence is optional and designed not to expose dataset contents, tags, prompts, paths, trigger words, or filenames.

### Tests

The repository has meaningful regression coverage across services and APIs, including areas such as:

- tag editor initialization/transactions,
- guided session reconciliation,
- Auto Tag Assist,
- Danbooru APIs,
- runtime paths,
- folder picking,
- image operations,
- webtoon splitting,
- Color Brush,
- Discord presence,
- workflow UI/guide behavior.

## Caption Representation Migration

### Space-separated caption boundary implemented

BatchBench writes caption tags such as:

```text
long hair
```

instead of:

```text
long_hair
```

The implementation now distinguishes between:

- Danbooru/catalog/query identifiers (`long_hair`), and
- BatchBench caption/display form (`long hair`).

Covered surfaces include:

- caption parsing/serialization helpers,
- Dataset Tag Editor reads/writes,
- Guided Tagging Flow selections,
- normalization,
- Auto Tag Assist final writes,
- trigger/protected-tag comparison,
- prompt/cheat-sheet generation,
- glossary/suggestion insertion,
- pipeline audit/export,
- README/examples,
- regression tests.

Legacy underscore captions and saved session values remain accepted and are normalized in memory. Files are rewritten only by an explicit save, tagging operation, normalizer apply, or final export. Configured trigger literals remain exact.

## Known Technical Debt

### Large application entry point

`app.py` contains substantial route/API wiring and has continued to grow.

Direction: keep it working, but move new cohesive behavior into `services/` instead of expanding the monolith when practical.

### Large Dataset Tag Editor template

`templates/dataset_labeling.html` is a very large interactive surface.

Direction: extract cohesive UI/JavaScript pieces when a touched feature would otherwise make the file materially harder to maintain. Do not rewrite the frontend wholesale.

### Mixed safety mechanisms

The repository currently includes working-copy/staging behavior plus some feature-specific `.bak` options.

Direction: do not standardize on `.bak`. Prefer isolation/output separation for new work while retaining existing backups where removing them would reduce current safety.

## Platform Status

- Windows: primary target; packaged runtime exists.
- Linux: intended to remain runnable, but not the primary test target.
- macOS: no hard compatibility promise.

## Offline Status

Most manual/local workflows can operate offline.

Internet may still be required for:

- first-time remote model download,
- Danbooru catalog synchronization,
- uncached Danbooru wiki/reference fetches,
- Discord Rich Presence.

Normal local tagging and local catalog usage should not become network-dependent.

## Recommended Next Engineering Sequence

1. Implement the caption-space representation boundary and migrate affected tag read/write paths.
2. Add focused regression tests for underscore catalog form vs space caption form.
3. Update README/examples after behavior is correct.
4. Continue incremental extraction from `app.py` / Dataset Tag Editor only when touched by real feature work.
5. Keep improving pair-integrity/audit feedback where real workflow failures reveal gaps.

Avoid pausing product work for a broad repository rewrite.

## Tag Editor further refinement (task 002, 2026-11-15)

Implemented connected sequential step navigation; optional split browsers with saved
visibility and keyboard/pointer resizing; a staged browser with search, sort, folder
filter, selection, preview, incremental loading, and paired return actions; full-panel
internal drops; staged-only Tag Explorer with incremental chips and explicit info
actions; manual-input-safe auto-sync; full-width composer with read-only preview;
separate dataset maintenance and export sections; and state-aware LED status labels.
The shared pair move service now preserves nested staging paths and handles
case-insensitive image/caption collisions and rollback. Explicit dataset flattening
remains separate. Existing uncommitted draft-save/reporting changes were retained.

Task-002 validation: 80 focused Python tests and 10 subtests passed. The Chromium workflow suite passed at 1920, 1440, 1024, 768, and 375px. See `docs/TAG_EDITOR_FURTHER_REDESIGN.md` for scope, files, screenshots, and limits.


## Combine Dataset workspace refinement

- Added compact ordered folder management, editable paths, duplicate cues, explicit Copy/Move selection, collapsed advanced settings, and operation summary.
- Copy and Move share a read-only planner with actual base/suffix assignments, skipped missing/ambiguous pairs, collision counts, and sample output names. Move retains one-time fingerprinted review and explicit confirmation. Structured results report changed/skipped/error counts and provide output-folder access.

## 2026-12-02 Assembly workspace redesign

- Image Stitcher and Flatten & Renumber use configuration/preview workspaces, read-only plans, paged mappings, structured results and output actions. Combine Datasets keeps its existing workflow with clarified identity.
- Rename preview reserves actual output names and excludes generated destinations; stitching uses bounded thumbnails and stages PNGs before replacement. Browser runtime and full regression execution still need verification.

## Photo Adjust Studio

Photo Adjust uses a viewport-first local workspace with a shared versioned adjustment engine, cached adaptive previews, filmstrip, comparison, history, custom presets, sample proofing, and reviewed non-destructive export. The legacy Pipeline handler and unversioned presets remain v1. Studio export copies matching captions when enabled and reports per-file failures; cancellation stops between files. The new service stores custom presets in writable user data. Preview and export share the engine; reduced-resolution previews are approximate for spatial adjustments. Windows/browser performance and packaged-build validation remain to be measured.

## 2026-12-02 BB-02 Duplicate Finder

- Added exact/pixel/visual matching, protected cross-folder comparison, resumable review, side-by-side/overlay, keeper suggestions, guarded caption copy, journaled quarantine and recovery, JSON/TXT exports, and focused regression fixtures. BB-01 remains accepted by user feedback; BB-02 awaits local runtime and visual review.

## 2026-12-02 BB-03 Image Culling

- Added keyboard-first Focus Review, lazy Contact Sheet, persistent decisions and undo, optional quality flags, target count, crop markers, guarded quarantine and recovery with a separate category, report export, and regression fixtures. BB-02 accepted from user feedback; BB-03 requires runtime testing and visual acceptance.

## 2026-12-02 BB-04 Crop Workspace

- Added sequential crop canvas, marked queue, ratio locks, multi-region outputs, draft persistence, separate output and guarded replacement recovery, caption review, reports and fixture tests. BB-03 accepted from user feedback. BB-04 awaits local runtime and visual acceptance.

## 2026-12-03 BB-05

Added virtual chapter splitting and internal refinement workspace; BB-04 accepted by user feedback. BB-05 runtime and visual acceptance pending.

## 2026-12-05 BB-07

BB-05 accepted by user feedback. BB-06 intentionally skipped. BB-07 adds Project Hub to Home, structured/standalone registry, project-scoped defaults, existing-session summary adapters, explicit handoffs, switching safeguards and regression fixtures. Runtime/visual acceptance pending; no comparator or version snapshot feature was added.
