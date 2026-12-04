# UI / UX Guidelines

BatchBench is a local productivity tool. Optimize for speed, clarity, and low friction rather than visual novelty.

## Tag Editor task 004 polishing

Use **Staging Workspace** consistently for the optional staged-image panel. Its counted
collapsed edge shelf replaces the old header toggle; selection actions stay together.
Browser filters are local to loaded images and retain selections outside the view.
Batch target counts use paired captions, not staged image totals; empty captions count,
missing sidecars follow the existing explicit creation/skip rules. A successful zero-tag
scan is an empty result, not an instruction to rescan. Export includes dataset subfolders
regardless of browser recursion and keeps its download action outside the batch disclosure.
Launcher caption progress counts confirmed writes separately from draft persistence.
Autosuggest always exposes current status, disables inspection for unavailable models,
and uses real job phases/counts. Keep manual tagging usable independently. See
`TAG_EDITOR_POLISHING.md` for implementation ownership and verification.

## 1. Visual Direction

Use the existing Bootstrap-based visual language and keep the interface utility-first.

Prefer:

- clear hierarchy,
- compact spacing,
- readable forms,
- useful grouping,
- obvious primary actions,
- restrained borders/background separation,
- icons when they improve scanning,
- concise helper text.

Avoid "AI slop" patterns:

- gratuitous gradients,
- glowing blobs or decorative light effects,
- marketing-style hero sections,
- eyebrow/kicker text above every heading,
- excessive cards,
- nested cards for simple content,
- oversized empty spacing,
- decorative badges with no functional meaning,
- repeated explanatory copy that pushes the actual tool below the fold.

A plain, dense, understandable utility screen is better than a polished-looking but slower workflow.

## 2. Information Architecture

Keep the current high-level categories coherent:

- Image Tools,
- Dataset Assembly,
- Tag Tools,
- Dataset Workflow,
- Reference/Settings.

Tagging-related features should remain easy to reach because tagging is the product's primary concern.

Do not add a new top-level category for a single small feature when it fits an existing category.

## 3. Tool Page Structure

A typical tool should expose, in roughly this order:

1. source/input,
2. output/target,
3. the small set of important options,
4. optional advanced controls,
5. preview/dry-run when meaningful,
6. primary action,
7. result summary/log.

Avoid putting every input inside its own card.

Use sections, spacing, simple borders, accordions, or fieldsets before creating additional nested containers.

## 4. Defaults

Defaults should optimize the owner's normal workflow and reduce repetitive setup.

Examples:

- derive an output folder when the destination is obvious,
- remember the active tab or recent safe settings when already supported,
- prefer offline/local resources when available,
- default potentially risky automation toward preview/review.

Do not invent "smart" behavior that changes files based on guesses.

## 5. Manual Tagging UX

Dataset Tag Editor and Guided Tagging Flow should minimize repetitive interaction.

Prioritize:

- keyboard shortcuts,
- fast next/previous navigation,
- visible progress,
- clear selected/current tags,
- quick add/remove actions,
- useful autocomplete,
- cheatsheet/glossary access without leaving the flow,
- resume behavior that preserves work,
- predictable single-choice/multi-choice semantics.

Automated recommendations should look like suggestions, not authoritative answers.

Tag Editor uses one compact, information-rich workspace for the launcher, browser,
staging, and batch operations. Do not split it into a launcher-only Tag Images page
and a Manage Dataset page. Guided Tagging has a 43/57 desktop split with the image and
caption on the left and the current step, labeled stepper, tags, and manual entry on
the right. Requirement and selection mode share the step header's status row. The
image, session header, and footer remain visible while the tag pane scrolls on desktop.
Step and save buttons reflect actual validation, with visible instructions when locked.
Session progress counts resolved steps across available images, including saved drafts.

The desktop footer displays session actions directly. Narrow layouts group secondary
session actions under **More**. Draft retry appears after a draft persistence error.
The footer and caption preview report the current image's status. A confirmation
message identifies a completed caption write after advancing. A failed draft save
keeps the dialog open when the user tries to close it.

Recommendations show a tag in each group that suggests it. All copies share one
selection state. Selected tags show one chip in the chosen source group, with
separate groups for manual and free-tagging additions. Adding a tag places it
alongside others in its group in the Selected tags display. Search matches tags
and source names. Help and provenance are available through tooltips. Bulk apply
shows the affected filenames and count. Manual additions default to the current
image.

The modal glossary starts with 12 entries and renders 24 at a time when browsing or
filtering. Search always covers the full loaded catalog. Results use a responsive grid
and directly toggle current-step selections, preserving filters and scroll position.
Selected tags owned by another step are identified without silently moving them.
Tag selection and final-step auto-advance never write captions; the explicit save action
owns caption writes. Manual typing remains live session-draft input.

The UI must not imply that an autotagger result is inherently correct.

## 6. Tag Display

Human-facing caption tags should use the canonical BatchBench display form with spaces:

```text
long hair
looking at viewer
white shirt
```

If a feature must expose the underlying Danbooru identifier (`long_hair`) for debugging or reference, distinguish it from the caption representation instead of mixing both silently.

## 7. Destructive Actions

When an action overwrites, moves, or deletes data:

- label the behavior clearly,
- show the target path/scope,
- expose preview/dry-run where useful,
- do not hide overwrite behavior inside generic wording such as `Save`,
- show completion/error logs.

Do not add confirmation dialogs to every harmless action. Reserve confirmation friction for genuinely destructive operations that cannot be easily inspected beforehand.

## 8. Logs and Feedback

Every batch action should end with a trustworthy result state.

Prefer a compact summary such as:

```text
Scanned: 120
Changed: 84
Skipped: 34
Renamed conflicts: 1
Errors: 1
Output: D:\datasets\project\output
```

Then show actionable details for warnings/errors.

Long-running tasks should expose progress/status rather than looking frozen.

## 9. Offline and Network UX

Network-dependent behavior must be obvious.

Good examples:

- `Sync Danbooru catalog`,
- `Fetch wiki`,
- `Download/load model` when a remote model is selected.

Do not make ordinary typing, browsing local datasets, or manual tagging depend on live network calls.

When cached/local data is available, use it without requiring internet access.

## 10. Responsive Scope

The application is desktop-first, with intentional tablet and mobile task views. Keep the active image, tags, and Save & Next reachable in Guided Tagging, including when the software keyboard opens. Use one searchable mobile tool drawer and preserve the Tag Editor mobile dock and sticky image.

## Shared workspace behavior

- Compact Workspace Navigation integrates the application brand and icon-only collapse control into a full-height desktop sidebar; there is no redundant desktop top header. The independently scrolling tool list sits below the sidebar header and project summary. Compact mode keeps the toggle and a search shortcut accessible. The mobile drawer retains a separate measured header and opener. Desktop uses an expanded text-and-icon rail or a compact icon-only rail; the preference and collapsed tool categories persist locally. Search reveals matching tools/categories without changing stored group preferences, and full tool labels remain available in compact mode. Mobile retains a keyboard-accessible off-canvas drawer.
- The project card shows the selected folder name and only live, matching Tag Editor counts/status. Unknown or unloaded project status is explicitly marked unchecked; the card does not trigger filesystem scans or store stale readiness. Full paths remain in the workspace context bar.

- Keep project, dataset, source, output, and working paths distinct. Only Tag Editor understands `<project>/dataset` as a project convention.
- Browse prefers the operating system's native folder dialog for local Windows sessions, starts at the current or remembered path when possible, and preserves the input on cancellation. Non-Windows, remote, or unavailable native environments keep the existing BatchBench folder dialog as a fallback. The selected path still passes existing allowed-root and tool validation.
- Home is a compact Project Command Center: active project and existing resume/setup actions, a real Dataset Health overview, and compact recent-tool tiles using sidebar icons. Use restrained navy surfaces, spacing instead of extra rules, and a useful empty state. Global paths show their trailing segments while preserving full-path tooltips and copy actions. Overview results are session-only, scoped to the selected dataset, never scanned automatically, and marked potentially stale after editing tools or known changes. Caption coverage measures matching sidecars, not manual tagging completion. Heavy Tag Editor, Workflow, Settings, and Glossary panes load when opened.
- Auto Tag Assist starts with read-only proposals; only reviewed selections may write captions.
- Normalization Apply must use a current server-validated preview token. Any changed option or relevant file invalidates it.
- Dataset Health reuses Workflow's audit and lets users inspect or edit individual captions with stale-file protection.
- Show structured counts, failures, output path, and next action before expandable technical logs.
- Keep Bootstrap and icon assets local so the shell works offline.

## 11. Accessibility and Clarity

Use proper labels, button text, focus behavior, and semantic controls where practical.

Tooltips should be short and explain non-obvious behavior, not duplicate visible labels.

Do not rely on color alone for error/success/destructive states.

## 12. New UI Dependencies

Do not add a frontend framework merely to build one new tool.

Continue with Jinja, Bootstrap, and focused vanilla JavaScript unless a new technology solves a concrete problem significantly better and the setup/maintenance cost is justified.

## Tag Editor task 002 refinement

Guided navigation uses a compact connected stepper. Resolve a step by choosing tags,
entering manual tags, or explicitly choosing Not Applicable. Future steps stay locked;
completed steps remain revisitable. Progress counts resolved steps independently of
the active view. Save & Next requires all guided steps to be resolved. Free tagging
of completed captions retains its existing navigation.

The unified Dataset Workspace uses a persistent right-edge Staging shelf. The shelf
has minimized, peek, and expanded states, with peek as the wide-desktop default
and minimized for narrow containers. Peek shows up to three actual staged thumbnails
and the real staged total. Click the shelf to expand; collapse restores the last
collapsed state. Staging from the shelf or browser selection updates counts without
automatically expanding. The full panel retains independent filters and scrolling.
Layout mode and divider ratio persist locally; keyboard arrows resize and Home or
double-click restores 60:40. End minimizes. The divider snaps to collapsed states;
when the available container is too narrow, expanded panels stack. Hiding the panel
never moves or deletes files.
Tag Explorer scans staged captions only, renders 40 chips initially, keeps a removable
selection area, and separates selection from optional Danbooru inspection. Manual
composer input pauses auto-sync until Sync to Tags. Batch tools and Dataset Export
span the available width below the browsers.


## 13. Dataset Tag Editor setup state

The Tag Editor uses a dedicated inline setup state until the selected project is
ready. The main project-root field is the initial focus of the layout; the
folder tree shows existing and planned filesystem items, with copyable absolute
paths. Missing folders are normal planned work, while incompatible filesystem
types and invalid roots are blocking errors. Additional initialization settings
and the independent Trigger Safety Check are expandable by default.

The full operational workspace stays mounted but hidden and inert while setup
is incomplete, checking, or initializing. Gallery, staging, tag scan, session
and cheat-sheet requests require project readiness. Initialization still uses
preview and explicit confirmation; partial failures retain a visible error and
initialization log. A successful check unlocks the existing workspace and moves
project settings back into the drawer. No automatic initialization is performed.


## Adaptive Dataset Workspace shelf

Use a single shared workspace surface, compact browser controls, and a subtle amber
staging accent. The edge shelf accepts internal image-card drops through the existing
pair-move handler; external files are copied through the existing dataset upload
handler on the Dataset Browser only. Empty staging shows an actionable drop area
instead of disabled filters and batch controls. A failed inventory scan is not an empty
result. Return-all, move-all-to-new-folder and selected-destination operations keep
their original scopes. Keep selected actions at the bottom of the staging panel;
all-pair actions retain existing confirmation and file safety. Browser settings
(recursive, load limit, grid density) live in an expandable View Settings control;
manual column selections are maximums and adapt to panel width. Thumbnails preserve
aspect ratio with contain, and caption summaries are available through an explicit
inspection control. No new network or frontend dependencies.


## Combine Dataset workspace

Use a compact two-column source/destination layout that stacks on narrow screens. Display folder names above editable paths, native browse and reorder/remove controls, and Copy/Move as explicit choices. Base and suffix labels are populated only after a read-only preview, using largest valid pair count and source order for ties. Preview is optional for Copy and required with a fresh token and confirmation for Move. Keep project context independent, advanced naming controls collapsed, and reuse the shared operation result.

## Image → PNG workspace

Use a compact flat heading, two equal folder panels with editable full paths and visible folder names, and a read-only conversion settings strip (PNG, top-level images, no overwrite). Do not present unsupported format or recursion controls. Preserve a manually chosen output when source changes; Use default restores source/output. Reset clears selections, not files. Retain the shared folder picker, persisted paths, busy feedback, and operation result. Stack folder panels on narrow screens.

## Brush editing workspace

Brush Blur and Color Brush share a compact source and image-navigation strip, a canvas-first workspace with an adjacent tool rail, a property inspector, and collapsed technical logs. Keep preview/view controls separate from file writes. Brush Blur retains its existing mask resolution and preview pipeline; Color Brush retains its original-resolution paint layer, zoom/pan, and eyedropper. Preserve existing output defaults (Blur: overwrite with backup; Color: copy), warn before overwriting without backup, and protect unsaved edits when reloading or changing images. Reset brush settings must not clear the mask/paint layer or change output mode. On narrow containers stack the inspector without distorting the image. Share styling via `templates/brush_editor_styles.html` while retaining the separate editing engines.

## Manga Palette Studio

Use a compact desktop-first reference / color explorer / character palette workspace. Offer Triadic (default), Analogous, Complementary and Split Complementary with contextual tooltips. Keep the hue/saturation wheel and its lightness slice stable across Color, Grayscale and Value Match views; calculate matching from OKLab lightness, not HSL lightness. Match each sampled role independently, preserve locked colors, and allow manual override. Place palette comparison beneath the workspace and collapse the existing Pixel SVG Sampler. Use a neutral reference canvas, original-image area sampling, and local per-project palette drafts; never write or modify source images. Color Brush handoff changes only the selected brush color.


## Webtoon Splitter workspace

Use the guided two-column workspace: source and automatic/custom destination, separator colors, detection presets, collapsed fine-tuning and ordering, then read-only selected-chapter preview. Keep the actual source resolution for analysis and downsample only the display. Preserve legacy field names for Workflow, and remember safe configuration without persisting overwrite. Explicitly confirm overwrite, report discarded segments and output conflicts, and keep source files separate from generated PNGs. The main Split action operates on every discovered chapter; preview is optional and chapter-specific.


## Settings workspace

Settings uses three local sections within the existing tool shell: Guided Flow
(default), Behavior, and Tag Catalog. Guided Flow and Behavior edit the same
configuration draft and share an explicit Save changes / Discard action.
Switching sections must not discard unsaved changes. Import JSON and cheat-sheet
generation are draft operations; cheat-sheet generation previews the replacement
step list before applying it. Reset remains an explicitly confirmed, immediately
persisted operation. Preserve stable IDs when editing a step label; generated
and duplicated step IDs must be unique.

The flow builder keeps numbered, reorderable steps beside the selected editor.
Provide drag handles and accessible move controls, compact mode/requirement
cues, editable ordered answer tags and a bulk text editor. Use human-facing
caption tags with spaces, and expose internal IDs under advanced settings.
Step-level suggestions and behavior are separate groups. Global preferences
belong in Behavior, including explicit staging/direct target choices and visual
Contain/Cover choices. No setting change may write dataset captions.

Tag Catalog separates resource status and maintenance from suggestion
preferences. Preference changes retain their independent auto-save API, with
visible saving/error/retry states and serialized requests. Keep technical logs
and full local paths in expandable diagnostics; active operation progress and
errors remain visible without opening the log. Sync remains manual and network
optional. Retain existing endpoint contracts, local assets and theme tokens.

### Tag Glossary Wiki workspace

Use a desktop master-detail workspace with independent collection/reader scrolling, searchable expandable categories and contextual management. Overview prioritizes definition and extracted guidance, then a bounded image gallery; separate Related tags and Full wiki tabs retain source details. Show warnings only when supported by the extracted data, distinguish aliases and co-occurrence from synonyms, and allow linked references without implicitly saving them. Favorites, recent references and expansion preferences are browser-local; caption-space copy and existing shared glossary persistence remain authoritative. On narrow screens switch between collection and article with a visible back control. Network refresh is explicit and scoped to the selected reference.

### Assembly workspaces

Image Stitcher joins pixels; Flatten & Renumber reorganizes files; Combine Datasets merges valid image-caption pairs. Use compact transformation examples, distinct sidebar sublabels, shared preview/action hierarchy, and collapsed technical controls. The first two tools require a current read-only plan before browser execution. Move and overwrite are explicit confirmed actions. Keep registry and pipeline identifiers unchanged.

## Photo Adjust Studio

Keep the image visible beside the independently scrolling Light/Color controls on desktop. Source folder defaults to the active workspace dataset on initial entry but does not silently switch a manually selected folder. A dedicated action reloads the active dataset. Use single, side-by-side or draggable split comparison, filmstrip marking, sample proofing, and a separate reviewed export dialog. Neutral defaults to engine v2; legacy presets explicitly display their engine. Preview never writes dataset files; export always writes copies and preserves captions when requested. Full-resolution detail is opt-in; normal interactive preview is reduced resolution.


### Knowledge Base

Keep the existing Guide tab identifier and label it Knowledge Base. The landing
page prioritizes search and user goals; a dedicated reader uses a collapsible
navigation tree, section controls and a wide readable article. Use diagrams
only to explain input/output, file structure or tag differences; examples are
illustrative and never execute a dataset operation. Keep source instructions,
parameters and safety notes accessible, with primary Open tool actions.
Contextual Help is non-modal and reuses article content without resetting tool
state. No new runtime dependency or remote help fetch. On narrow screens the
navigation collapses and the article remains readable. Use existing tokens,
visible keyboard focus and reduced-motion-aware hover feedback.

## Panel Refinement (BB-05)

Keep Webtoon Splitter configuration and Automatic Split. Refine Panels opens an internal three-pane workspace with chapter navigator, virtual scroll canvas, selected-panel inspector, explicit approve and reviewed export. Manual geometry is in aligned integer pixels; short segments remain recoverable. Keep page seams and optional separator snapping visible. Drafts and output manifests are stored outside sources. No global busy overlay.

## Project Hub (BB-07)

Keep Home, existing sidebar and dataset health overview. Use a primary resume CTA, saved-activity cards, independent preparation states, recent projects, searchable project-library dialog and explicit contextual handoffs. Clearly distinguish last saved progress from verified current files. No automatic scans or model loading from Home; block switching while work is active or unsaved. On narrow displays stack cards. Preserve independent folder usage.
