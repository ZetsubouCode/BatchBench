# Guided Tagging modal refinement

Implemented on `neo`, starting from clean HEAD `4959682`, for task
`todo/003-guided tagging flow modal adjustment.md`. No prototype asset was supplied in
the repository task materials; the written specification and existing BatchBench UI
served as the reference. No dependencies, backend storage formats or caption serializers
were changed.

## Existing behavior reused

| Area | Owning implementation |
| --- | --- |
| Modal and step panels | `templates/dataset_labeling.html`, `qRenderQuiz` |
| Image load, zoom, fit, fullscreen and pan | `qImageUrl`, `qApplyQuizImageZoom`, `qToggleImageFullscreen`, image pointer handlers |
| Step resolution, locking and revisit | `BatchBenchTagWorkspace.progress`, `qStepProgress`, `qMoveSegment`, `qMoveToSegmentNumber` |
| Selected/preselected tags and ownership | `qSelectedChip`, `qAddTagsToSegmentState`, `qImageTagSet` |
| Mapped recommendations | `qSegmentRecommendationRows`, `qRenderQuizChips` |
| Optional contextual suggestions | `qLoadCurrentContextSuggestions`, `qRenderContextSuggestions` |
| Manual draft input/autocomplete | `qUpdateStateFromInputs`, `attachGlossarySuggest`, `qApplyManualTagsToCurrent` |
| Modal glossary | `qRenderGlossaryTags`, loaded `danbooruState.glossary` |
| Draft persistence | `qScheduleSessionSave`, `qSaveSessionNow`, existing save queue/version checks |
| Caption writing | `qSaveImage`, `/api/tagging-quiz/image/save`, `services/tag_editor.py` |
| Bulk apply/undo | `qConfirmManualApplyAll`, `qApplyManualTagsToAll`, `qUndoManualApplyAll` |
| Keyboard and close protection | `qHandleQuizImageArrow`, `qHandleQuizModalEscape`, modal hide handler |
| Mobile dock/actions and focus return | existing mobile bridge and workspace install handlers |

## Resulting behavior

- Desktop keeps the existing roughly 42/58 split, with one primary tag-pane scroll area.
  Only the compact step banner is sticky. Filename truncation retains the relative path
  in its title. The contained image, caption expansion and image controls remain intact.
- Session Progress counts resolved steps across available images, retaining previously
  resolved draft steps when revisiting. Completed images continue contributing.
- Next Segment is disabled when progression is locked. Save is disabled until every
  guided step is resolved; completed-image free tagging can still save. The last image
  uses Save & Finish. Required/optional rules and later selections remain intact.
- Selected tags show an immediate count, default identification and dashed manual-draft
  chips. Selected lists collapse after 12 chips; recommendations collapse after 24.
  Expansion is explicit and recommendation search still sees every available source row.
- Glossary results start at 12, then show 24 when browsing/searching/filtering, with
  increments of 24. Filtering runs over the full loaded catalog and deduplicates before
  slicing. Existing category identifiers and catalog storage are unchanged.
- Glossary buttons add/remove current-step tags immediately. A selection owned by another
  step is identified without moving it. Search, category, batch size, keyboard focus and
  desktop browsing position survive selection. The category filter remains a native select.
- Manual typing still updates drafts, preview and resolution. Enter/Add moves draft tags
  into selected tags. Clear input refreshes the preview and removes only manual draft tags.
- Bulk confirmation reports the number of drafts that can actually change. Completion
  reports actual additions only after persistence succeeds. Undo updates drafts only and
  conservatively invalidates caption-write status; it never claims to revert caption files.
- One visible save status per layout distinguishes unsaved, saving draft, draft saved,
  saving caption, caption saved and failure. More includes Retry draft save. A stale failed
  draft response cannot replace the status for a newer draft version.
- Tag-click auto-advance remains for nonfinal steps. On the final step it leaves caption
  writing to the explicit save action. This intentional behavior change prevents implicit
  file writes from recommendations, autocomplete or glossary selection.
- Escape exits image fullscreen and closes desktop More with focus restoration. Glossary
  management returns focus to its launcher. Existing shortcuts and close/save guards remain.

## Verification

All projects and image/caption writes used temporary synthetic fixtures. Browser checks
use the existing local Playwright installation, with no dependency added to BatchBench.

- `pytest tests/test_tagging_session_reconcile.py tests/test_tag_editor_further_redesign.py
  tests/test_app_tag_editor_glossary_api.py tests/test_tag_editor_transactions.py -q`:
  **34 passed**.
- `node tests/guided_tagging.browser.cjs`: **passed**. Covers 112-entry and 500+ entry catalogs,
  duplicates, long names, empty results/catalog, full-catalog normalized search, combined
  category filtering, incremental rendering, selection/removal, draft-only selection,
  preview/count updates, manual paste/Enter/Clear, 40 selected tags and 42 recommendations
  with expansion, long filenames and captions,
  typing shortcut isolation, bulk confirmation/undo and save failures, earlier-step
  removal with retained later data, caption failure/success, final-image label, failed
  close protection/retry, close during a pending save, final Save & Finish, completed-image
  free tagging, fullscreen and overlay focus return.
- `node tests/tag_editor_further_redesign.browser.cjs`: **passed**. Covers main explorer
  incremental rendering, browser/staging pair moves, resizing, autosync, four batch modes,
  preview, backup/export, required/single/optional guided steps, revisit, save and resume.
- JavaScript syntax checks include the Flask-rendered inline scripts. `git diff --check`
  passed.

Screenshots and geometry are local artifacts under `_work/guided-tagging/` and
`_work/tag-editor-further/`. Requested widths: 1920, 1440, 1024, 768 and 375 pixels.
Additional short-height layouts: 1440×640 and 960×600. The dedicated fixture asserts
no horizontal overflow, usable image dimensions, consistent desktop image position while
scrolling tags, and enabled save controls after resolution. 125%/150% zoom coverage uses
the equivalent CSS viewport sizes on a 1440×900 display; it is not a native zoom test.

The full Python suite, real-model inference, network integrations, packaged EXE, real
mobile keyboards, screen readers and native browser zoom were not tested. The solid
reference image in screenshots is a temporary synthetic fixture, not replacement artwork.
