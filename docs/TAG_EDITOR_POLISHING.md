# Tag Editor workspace polishing (task 004)

Implemented on `neo` for `todo/004-tagging editor polishing.md`. The working tree
already contained task-003 Guided Tagging refinements; those changes were preserved.
The original Bootstrap/system-font dark theme, `--bb-*`/`--te-*` tokens and integrated
page remain. No dependencies were added and no commit or push was made.

## Initial audit and ownership

| Priority | Existing behavior | Applied refinement | Owner |
| --- | --- | --- | --- |
| High | Autosuggest exposed only a long inline status and allowed inspection before model readiness | Separate labeled configuration/action rows; model readiness, job state, real progress, cancellation and duplicate guards | Existing `q*Context*` functions in `templates/dataset_labeling.html` |
| High | Batch Apply could look available with no paired-caption targets; successful empty scans asked for another scan | Explicit scan state, actual `tag_files` targets, mode-specific readiness, distinct empty/error/filter messages | `scanTagViz`, `renderTagViz`, `updateBatchReadiness`, workspace `batchState` |
| High | Export download DOM could stay inside collapsed batch tools | Move both ZIP button and download wrapper into the separate export section | `arrangeWorkspaceLayout`, `zipDatasetFolder` |
| Medium | Long workspace action sat beside selection; maintenance nested two disclosures | Counted Workspace toggle beside Refresh; one Dataset Maintenance disclosure | `BatchBenchTagWorkspace.install` |
| Medium | Staged checkbox changes rebuilt thumbnails; preview/selection and control sizing lacked consistency | In-place selection updates, shared card feedback and compact wrapping controls | Workspace JS/CSS |

The Jinja template owns the original controls, model/job requests, scan state and file
operations. `arrangeWorkspaceLayout` moves the existing DOM. The workspace module then
groups controls, installs the split layout, staged browser and presentation helpers.
Controls are moved rather than cloned; the existing handlers remain their owners.

## Resulting behavior

- Local project context identifies the working `dataset/`, loaded/total browser counts,
  staged count and editor status. The actual path remains in its focusable title and in
  the unchanged global path/copy bar.
- Guided launcher progress counts only available session images with
  `final_tags_written`. Draft persistence and failed caption writes do not increment it.
  Existing start/resume/review labels remain; opening has a duplicate guard and spinner.
- Autosuggest retains the model list and CAFormer recommendation. Balanced maps to
  `normal`. Missing models expose Download Model and disable Inspect Dataset. Downloads
  and inspections have loading/error states. Inspection uses backend phases and actual
  `processed/total`; no progress percentage is shown while discovering/loading a model.
  Model changes clear suggestion state; stale job responses cannot update another project.
  Core manual tagging remains usable when the model API fails.
  The static setup recommendation preview no longer references the modal's undefined
  selection variable; this directly related defect could prevent first-time setup opening.
- Browser finding controls and display/loading controls form separate compact groups.
  Local filters do not rescan files. Select visible retains hidden selections; Stage
  reflects the entire submitted selection and remains disabled while operations run.
- Workspace visibility/count uses its own button with `aria-expanded`/`aria-controls`.
  Existing visibility/ratio keys, 35–65 divider limits, keyboard resizing, auto-open after
  successful staging, folder destinations and incremental loading remain.
- External uploads retain their dedicated destination and validation. The internal return
  target stays out of the idle reading path; internal/invalid drag overlays identify the
  destination and never turn an OS drop into an internal move.
- Both card grids retain thumbnails, previews, checkboxes, selection tint, two-line
  filenames, full path titles, caption state and compact tag summaries. Selecting staged
  cards updates the existing nodes. Card body selection and preview remain separate.
- Dataset Maintenance contains folder browsing/creation, explicit flattening, empty-folder
  cleanup and confirmed folder deletion. Created folders receive selection feedback.
  File operation results sit below the browsers and remain visible if staging is hidden.
- Batch disclosure preference persists. Empty staged datasets have a compact explanation.
  Explorer distinguishes unscanned, scanning, no staged images, no caption tags, filter
  misses and scan failure; chips still start at 40 and expand by 40. Existing tag selection,
  explicit Danbooru inspection and manual-input-safe synchronization remain.
- Composer modes use one active treatment and `aria-pressed`. Targets count actual paired
  caption files, including empty files. Missing sidecars are skipped under the existing
  rules. If every staged image lacks a sidecar, Add Tags offers caption creation with
  the existing confirmation; read-only preview models that creation without writing it.
  Clean Duplicates needs no input. Invalid rename mappings and absent targets disable Apply.
- Batch/move summaries preserve actual changed/unchanged/skipped/failed counts and errors.
  Finishing a move refreshes batch readiness. A project switch during a scan queues a new
  scan and ignores the old response.
- Export has its own loading/error/result status and visible Download ZIP. The image-list
  response adds `export_image_count`: matching image extensions across all dataset folders,
  excluding `_temp`, independently of browser recursion/load limit. ZIP still includes all
  other dataset files; the UI states this distinction rather than implying filters affect ZIP.
- Restrained transitions use existing tokens; only busy indicators animate continuously.
  Reduced motion disables CSS animations/transitions and the staged-count pop. Mobile
  keeps its dock/task layout and uses a full-row local project context.

## Changed files

- `templates/dataset_labeling.html`: launcher/Autosuggest markup and state integration,
  scan/readiness counts, selection labels, export placement/feedback and folder keyboard action.
- `static/js/dataset_tag_editor_workspace.js`: control grouping, workspace toggle,
  maintenance composition, staged selection, counts and presentation helpers.
- `static/css/dataset_tag_editor_workspace.css`: scoped layout, semantic states,
  typography, component sizes, hover/focus, motion and responsive refinements.
- `services/tag_editor.py`: read-only export image-count metadata; file semantics unchanged.
- `tests/tag_editor_polishing.browser.cjs`: new checks using the existing Playwright framework.
- `tests/tag_editor_further_redesign.browser.cjs`: counted toggle and extra workspace widths.
- `tests/guided_tagging.browser.cjs`: confirmed caption-progress assertions.
- `tests/tag_editor_workspace.browser.cjs`: align an old unsaved-label assertion with the
  current explicit “Draft saved · Caption not written” state while retaining the no-write check.
- `tests/test_tag_editor_further_redesign.py`: recursive export count versus browser scope.
- `README.md`, `docs/UI_UX.md`, `docs/IMPLEMENTATION_STATUS.md`, this report: workflow/status docs.

## Verification

All data writes use temporary synthetic projects. Model download/inference and remote
Danbooru calls are mocked or blocked. Existing installed Playwright/Chromium were used;
BatchBench gained no testing dependency.

- `pytest tests/test_tag_editor_further_redesign.py tests/test_tag_editor_reporting.py
  tests/test_tag_editor_transactions.py tests/test_tagging_session_reconcile.py
  tests/test_app_tag_editor_file_api.py -q`: **45 passed, 8 subtests passed**.
- `node tests/tag_editor_polishing.browser.cjs`: model readiness/download; inspection
  startup/loading/count/completion/cancel/fail/retry; duplicate guards; local filtering and
  hidden selections; partial pair moves; retained thumbnail nodes; missing/empty sidecar
  counts; invalid/empty/successful/filtered scans; four-mode readiness; read-only creation
  preview; batch partial failure; 40-tag increments; maintenance; export failure/retry and
  download with batch collapsed; layout persistence; keyboard focus; reduced motion;
  queued project switching and model-API-independent manual setup.
- `node tests/tag_editor_further_redesign.browser.cjs`: existing split browser, staged
  return/folder paths, divider persistence, explorer/sync, four batch modes, preview,
  backup/export, sequential guided steps/revisits/save/resume checks.
- `node tests/guided_tagging.browser.cjs`: existing task-003 modal regression plus
  caption-write progress of 0 after draft/failure, 1 after first caption and 2 on completion.
- `node tests/tag_editor_workspace.browser.cjs`: existing invalid/empty/project cases,
  165-image collection, image/caption safety, batch modes, caption failure/double-save,
  focus/keyboard behavior, mobile smoke and native browser zoom. Its former status-copy
  assertion was stale after the preserved task-003 changes and was updated as above.
- Node syntax checks for the workspace module/new suite and `git diff --check` pass.
  Browser suites exercise the rendered inline JavaScript and report no uncaught page errors.

Screenshots and geometry: `_work/tag-editor-polishing/`, with workspace widths 1920,
1440, 1366, 1024, 768, 390 and 375 pixels. Native Chromium zoom is set through a temporary
extension and verified at 125% and 150%. Existing guided/modal artifacts remain under
`_work/guided-tagging/`, `_work/tag-editor-further/` and `_work/tag-editor-corrective/`.

## Craft report

**Checked:** hierarchy, dark-theme/token continuity, control grouping/sizing, empty/error
states, selected/hover/focus states, keyboard actions, reduced motion, browser overflow,
file-operation feedback and the integrated manual/batch/export workflows.

**Verdict:** the requested refinement is implemented and passes the focused local checks.
The full Python suite, other browsers, real models/downloads, packaged EXE, physical
touch keyboards and screen readers were not tested. Synthetic screenshots verify layout,
not real artwork quality. No caption serializer, inference algorithm or filesystem
transaction rules were changed; the backend addition is read-only count metadata.
