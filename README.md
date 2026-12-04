# BatchBench - Local Batch Image and Dataset Toolkit

BatchBench is a small Flask app that runs on your own machine at `localhost`.
It wraps common image, caption, and LoRA dataset preparation utilities behind a
browser UI.

Current feature set:

- **Workflow Guide** generated from this README.
- **Image Tools**: Image to PNG Converter, Photo Adjust, Brush Blur, Color Brush, Manga Palette Studio.
- **Dataset Assembly**: EPUB Image Extractor, Webtoon Panel Splitter, Image Stitcher, Flatten and Renumber, Combine Datasets.
- **Tag Tools**: Dataset Tag Editor, Caption Normalizer, multi-model Auto Tag Assist, CLIP Token Check.
- **Dataset Workflow** with reorderable step cards and pause/resume controls.
- **Tag Glossary Wiki** with reusable glossary categories and Danbooru reference lookup.
- **Settings** for Guided Tagging Flow, local Danbooru tag suggestions, and tag catalog sync/import.

Runs on Windows, Linux, and macOS.

---

## 0) Requirements

- Install **Python 3.11+**: <https://www.python.org/downloads/>
- Make sure Python runs from a terminal with `python --version` or `python3 --version`.
- Auto Tag Assist supports the included Timm/PyTorch WD runtime and the CPU-oriented ONNX Runtime CAFormer path.

---

## 1) Extract the Project Folder

Example locations:

- Windows: `C:\BatchBench`
- Linux/macOS: `~/BatchBench`

---

## 2) Install Dependencies

Windows:

- Run `setup.bat` by double-clicking it or launching it from Command Prompt.

Linux/macOS:

```bash
chmod +x setup.sh run.sh
./setup.sh
```

The setup script will:

- create `.venv`
- install packages from `requirements.txt`
- create `.env` from `.env.example` if `.env` is missing

---

## 3) Start the App

Windows:

- Run `run.bat`

Linux/macOS:

```bash
./run.sh
```

Open this URL in your browser:

- <http://127.0.0.1:5000/>

The launch script opens the app in your browser, watches app source files, and
reloads the local server after code changes. In debug mode, the browser page
also refreshes itself when app, template, or static files change.

---

## Discord Rich Presence

Discord Rich Presence is optional. BatchBench works normally without Discord.
No bot token, client secret, OAuth configuration, or public server is needed.
The activity only reports broad tool categories, never dataset contents, tags,
paths, prompts, trigger words, or filenames.

Manual setup:

1. Open Discord Developer Portal.
2. Create an application named `BatchBench`.
3. In the application's General Information page, upload an application icon.
   Discord uses this icon in compact activity surfaces; Rich Presence art
   assets are used inside the expanded profile activity card.
4. Copy its Application ID.
5. Run:

```bash
python scripts/export_discord_asset.py
```

6. In the application's Rich Presence / Art Assets section, upload:

```text
static/icons/discord_presence.png
```

7. Set the uploaded asset key exactly to:

```text
batchbench
```

8. Add this to `.env`:

```env
DISCORD_RICH_PRESENCE_ENABLED=true
DISCORD_APPLICATION_ID=your_application_id_here
DISCORD_PRESENCE_ASSET_KEY=batchbench
```

9. Restart BatchBench.
10. Keep Discord desktop open and make sure activity sharing is enabled.

The Discord asset must be uploaded manually once because Discord hosts Rich
Presence art assets.

Packaged Windows builds read writable BatchBench data from the same project
folder when launched from `dist\BatchBench\BatchBench.exe`. This includes the
Danbooru CSV/SQLite catalog, tag suggestion settings, Guided Tagging Flow
settings, and Tag Glossary Wiki data. If you move the EXE elsewhere, set
`BATCHBENCH_DATA_DIR` in `.env` to the BatchBench source/data folder you want
both source and EXE launches to share.

When launched through the Windows EXE, BatchBench also creates a system tray
icon. Use **Open BatchBench** to reopen the browser tab and **Exit BatchBench**
to stop the local server cleanly.

Windows build:

Double-click `compile_exe.bat`. It creates/uses `.venv`, installs build
requirements, and writes the executable to:

```text
dist\BatchBench\BatchBench.exe
```

Command-line equivalent:

```bat
compile_exe.bat
```

---

## 4) MD5 Checksums for Project Files

Run with the virtual environment Python:

Windows:

```bat
.venv\Scripts\python.exe md5sum.py
```

Linux/macOS:

```bash
.venv/bin/python md5sum.py
```

This prints MD5 values and writes `checksums.md`.

---

## Offline Tagger Models

Auto Tag Assist uses a curated model registry rather than arbitrary Hugging Face IDs:

- **CAFormer S36 dbv4** (`animetimm/caformer_s36.dbv4-full`) uses ONNX Runtime with `CPUExecutionProvider`, RGB input, white padding, 384×384 crops, ImageNet normalization, and per-tag optimized thresholds. It is recommended for Guided Flow Context Suggestions.
- **WD SwinV2 Tagger v3** (`SmilingWolf/wd-swinv2-tagger-v3`) remains the legacy-compatible model and retains its WD-specific RGB-to-BGR preprocessing and MCUT/fixed thresholds.

Use the model controls in Auto Tag Assist to download a model or install it from an existing local folder. Files are validated and copied into BatchBench writable data under `models/taggers/`; the source folder is not modified. Downloads are explicit background jobs and use normal cached Hugging Face credentials or `HF_TOKEN` without logging tokens.

CAFormer may require accepting its model conditions on Hugging Face. If access is gated, accept the conditions and authenticate Hugging Face before retrying. Manual tagging remains available when any model/download/runtime fails.

Jio7 semantic classification is bundled as versioned application data. The recommended filter keeps `action`, `expression`, `object`, `setting`, and `other`, while excluding `attire`, `feature`, `meta`, `meme`, `style`, and `count`. Auto Tag Assist permits unclassified tags to fall through to its existing policy unless strict classification is selected; Context Suggestions hide unclassified tags by default.

---

## 5) Tool Guide

This section is also used by the in-app **Knowledge Base** (formerly Guide). Search by task or tool, open a dedicated article, or use Help while working in a tool. The Knowledge Base also includes selected dataset rules and task-oriented tutorials in [docs/KNOWLEDGE_BASE.md](docs/KNOWLEDGE_BASE.md). All help content is local; opening an article or tool does not execute an operation.

### Workspace

#### Home
How to use:
- Choose or change your project folder to see the active workspace.
- Use **Resume tagging** to open Tag Editor, or **Inspect dataset** to request a Dataset Health scan.
- Open a recently used tool or browse the tool rail.
Watch out:
- Dataset counts are unknown until an inspection is available; they may become stale after edits.
- Individual tools can be used without selecting a project.

### Image Tools

#### Crop Workspace
How to use:
- Select an editable dataset, All Images or Needs Crop, and Separate Output (default) or explicit Replace Working Images. New separate-output sessions require an empty destination; resume reuses the recorded destination. Separate output mirrors relative paths; replace preserves format and journals original image bytes.
- Drag or resize a crop, use ratio presets, rotate by 90°, or suggest border trim. Enter saves and advances; Shift+Enter keeps the original; S defers. Draft undo/redo is separate from saved-file recovery.
- Multiple regions require separate output and a deliberate caption policy. Single crops preserve existing caption contents and flag caption review. No resizing, model inference, or automatic tag rewriting.
- Save validates source-pixel bounds, staged output and source/caption integrity. Recovery can restore unchanged replacement images or withdraw unchanged separate outputs without deletion. Interrupted/partial results are listed in history.
- Sessions and drafts persist locally. Include remaining images expands a marked-only separate output queue. JPEG is re-encoded at quality 95, WebP losslessly; ICC/DPI preserved where supported, EXIF metadata not guaranteed. Animated and oversized images can be kept unchanged or deferred. Export JSON/TXT and review affected captions.

#### Image -> PNG Converter
How to use:
- Fill **Source Folder** with a folder of images. **Output Folder** auto-fills as `<source>\output`; a manually chosen destination is preserved when the source changes. Use **Use default** to resume automatic naming, or **Reset** to clear both selections. Click **Convert to PNG**.
Parameters:
- Source Folder: folder containing Pillow-supported image files at the top level.
- Output Folder: destination for generated `.png` files; defaults to `<source>\output` and is created if missing.
Watch out:
- This tool is not recursive.
- Every supported source image is converted to `.png`.

#### Photo Adjust (preset)
How to use:
- Choose a source folder or use the active dataset folder. Select an image from the filmstrip.
- Select a preset or adjust the light and color controls; compare against the original using side-by-side or split view.
- Use **Batch proofing** to review multiple examples before export.
- Open **Export batch**, choose the scope, destination, format and other output settings, then review the export plan before writing.
Parameters:
- Source folder: supported image files; Subfolders controls recursive discovery.
- Presets: reusable light and color adjustments.
- Export scope: all images, marked images or the current image.
- Output folder, format, suffix and limit: control the generated files.
- Copy captions: include matching captions when exporting images.
Watch out:
- Preview and proofing do not write output images.
- Use a separate destination; review the actual output plan and conflicts.
- Re-encoding may change image metadata. Choose the output format intentionally.

#### Brush Blur
How to use:
- Fill Folder, click **Load Images**, select an image, then click **Open**.
- Choose Gaussian Blur, Mosaic, or Box Blur; adjust Brush Size, Strength, and Feather.
- Paint the mask, click **Preview Result**, then click **Apply & Save** when the preview is correct.
Parameters:
- Output: `overwrite` replaces the source image; `copy` writes a separate file.
- Create `.bak`: creates a backup before overwrite.
- Paint, Erase, Undo, Redo, and Clear Mask control the manual mask.
Watch out:
- Preview before saving.
- This tool edits one image at a time and is best for local touch-up work.

#### Color Brush
How to use:
- Fill Folder, click **Load Images**, select an image, then paint directly on the image.
- Choose Brush type, Color, Brush size, Opacity, and Paint/Erase/Pick Color tools.
- Use zoom, pan, Undo, Redo, and Clear Paint while reviewing the edit, then click **Apply & Save**.
Parameters:
- Folder: image folder scanned recursively by the Color Brush image list.
- Image: selected source image to paint.
- Brush type: Hard Round, Soft Round, Marker, or Airbrush.
- Color: synced color picker, hex input, and swatch.
- Brush size: size in source-image pixels.
- Opacity: paint layer opacity from `1%` to `100%`.
- Output: `Copy as _paint` writes a separate file; `Overwrite selected image` replaces the source image.
- Create `.bak` before overwriting: creates a backup only when overwrite mode is used.
Watch out:
- Edits stay in the browser until **Apply & Save**.
- Copy mode avoids changing the source image and never creates a duplicate backup.
- Very large images can take longer to save because the final paint layer is applied at original resolution.

#### Manga Palette Studio
How to use:
- Open, drop, or paste a manga reference. Choose Hair, Eyes, Outfit, or add a custom character role, then sample a solid pixel, an area of screentone, or a custom region.
- Choose Triadic (default), Analogous, Complementary, or Split Complementary. Use the harmony tooltips to compare their hue relationships.
- Switch between Color, Grayscale and Value Match wheel views. The same hue/saturation spectrum is retained; Value Match dims candidates outside the reference lightness tolerance at the current wheel slice.
- Select a candidate or adjust the color with the wheel, HEX input or native picker. Lock value keeps a role's sampled lightness while changing hue; turn it off for an exact manual override.
- Set a base role, lock approved colors, and regenerate unlocked roles. Compare selected colors, their perceptual grays, and the sampled reference tones.
- Copy individual shades or the whole palette, send the active color to Color Brush, or export JSON, PNG or HEX text. Import a palette JSON to continue later.
- Open Advanced tools to build and download the existing pixel SVG sampler.
Parameters:
- The wheel uses familiar HSL hue/saturation coordinates; OKLab lightness is used for matching and OKLCH with sRGB gamut mapping for tonal shades.
- Tolerance defaults to ±5 perceptual lightness points. Sampling defaults to an 11 × 11 original-pixel area; 1, 5 and 21 pixel options and a custom region are available.
- SVG pixels, Cell, Gap and Levels control sampling resolution, spacing and quantization. Ignore white paper filters near-white source pixels.
Watch out:
- Grayscale matching suggests plausible artistic choices; screentone and white paper do not establish a character's original colors.
- Source images and captions are never modified. Palette settings are saved in this browser per project (or scratch workspace); the image itself is not persisted.
- Reference sampling works offline. Screen eyedropper and clipboard access depend on browser support. Large reference images and SVG output are bounded for responsiveness.


### Dataset Assembly

#### EPUB Image Extractor
How to use:
- Select an EPUB file or a folder containing EPUBs. The native file picker is available for local Windows sessions; otherwise paste the full path. Use the folder picker for batch input.
- Choose an output folder and filename mode. The live example is illustrative; Preview extraction inspects the actual embedded files, output names and conflicts without writing.
- Click Extract Images directly with the default Keep both files policy, or review the current preview and confirm before overwriting. Review result counts, per-book warnings, and detailed logs; open the output folder or JSON reports from the results.
- Continue with PNG Converter, Flatten and Renumber, or Webtoon Panel Splitter if needed.
Best for:
- Preparing ebook or comic source images before renaming, converting, splitting, or tagging.
Parameters:
- Source EPUB: a single .epub file or a folder. Include subfolders and the processing limit apply to batch folders.
- Output folder: each EPUB gets a sanitized stem subfolder. Duplicate output folder names within a batch must be extracted separately or renamed.
- Filename mode: Sequential numbers files starting at the chosen number and padding; Original filenames preserves embedded basenames subject to sanitization. Original image extensions are retained.
- Preserve reading order: follows the OPF spine when possible; otherwise uses archive order with a warning.
- Include cover image: places a detected cover first when reading-order metadata is available. Archive-order fallback may include the cover even if unchecked.
- Advanced settings: include SVG (off), generate per-book JSON reports (on), all EPUBs or a custom limit, and file conflict policy.
- Keep both files (default): existing images and reports are preserved; new conflicts receive numeric suffixes. Overwrite requires a fresh preview in the workspace and stages replacements before replacing existing files.
Watch out:
- Extraction copies embedded files, not rendered pages; DRM-protected EPUBs cannot usually be extracted.
- A preview is a plan, not a guarantee that every member can be read or written successfully. Review partial failures before retrying.

#### Webtoon Panel Splitter

Panel Refinement: choose Refine Panels after inspecting the source. Chapters are analyzed on demand; drag boundaries, split at a cursor or separator band, merge adjacent panels, restore short segments, trim horizontal margins, and include/exclude panels. Approve chapters before exporting. Drafts persist locally; redetection explicitly replaces a chapter draft. Refined exports use a fresh revision or resume a verified partial export, and never copy source captions. Automatic Split and Workflow retain their existing settings; merged strips default off for new UI settings and are subject to the 16 MP output budget. The virtual chapter engine reads one aligned page at a time; large individual pages and outputs require manual preparation. JSON/TXT reports list geometry and export results.

How to use:
- Choose **Source folder**. BatchBench remembers the source, inspects eligible pages and chapters, and uses Automatic output unless you choose a custom destination.
- Choose separator colors and a detection preset (Standard is the existing default). Expand Fine-tune detection or File selection & ordering only when needed.
- Select a chapter and click **Preview** to see real detected separator bands, discarded short segments, and existing output conflicts. Preview does not write files and only covers the selected chapter.
- Click **Split panels** to process every detected chapter. Existing outputs are skipped unless you explicitly choose and confirm overwrite. Review result counts and open the output folders.
Parameters:
- Automatic output: `<chapter>/_panels`; custom output: `<output>/<chapter>`. Source pages are not modified.
- Standard / Strict / Relaxed fill the detection parameters; manual edits display Custom. Color tolerance is the maximum absolute difference per RGB channel (legacy threshold = 255 - tolerance).
- Fine-tune detection: minimum separator height, color tolerance, row coverage, allowed interruptions, minimum panel height.
- File selection & ordering: filename filter, image formats, natural or creation-date ordering, and resize or center-padding.
- Keep merged strip also saves the full stacked PNG. Reset settings restores defaults without clearing folders.
Watch out:
- Only eligible top-level pages and immediate chapter folders are processed; numbered chapter folders are preferred. Generated _panels and the selected output folder are excluded from discovery.
- Strict and Relaxed are starting presets; preview a representative chapter when changing source or settings. Short segments are discarded rather than merged.
- Overwrite replaces matching output filenames only; it does not delete unmatched older output files. Prefer a new output destination for substantially different cuts.

#### Stitch Groups
How to use:
- Open **Image Stitcher** (formerly Stitch Groups) to join numbered fragments into one PNG per group.
- Choose source and destination, vertical or horizontal layout, and resize rule.
- Click **Preview groups** to inspect detected groups, dimensions, skipped files and a selected thumbnail. Review again after changing settings.
- Click **Stitch groups** to write the reviewed output, then open the output folder.
Parameters:
- Advanced settings include filename pattern, extensions, gap, background, skip single groups and overwrite.
- Reverse order changes the stacking sequence. Overwrite is off by default and requires confirmation in the browser.
Watch out:
- Only top-level files matching `<prefix>_<number>` are grouped. Standalone files and captions are not stitched.
- The default output is `<source>/combined`. Output is PNG; auto align can resize parts.
- Duplicate part numbers and unsafe destinations are skipped. Output canvases above 150 megapixels are blocked.

#### Flatten & Renumber
How to use:
- Choose a source containing standalone images or immediate child folders and an output (default `_renamed`).
- Choose Copy (default) or Move and whether to keep matching captions.
- Review the live naming example and optionally adjust numbering and sorting.
- Click **Preview renaming** to see actual output names, conflicts, missing captions and skipped ambiguous pairs.
- Execute the reviewed operation; open the output or, for compatible multi-part groups, open Image Stitcher without starting it.
Parameters:
- Start numbering at, group number digits, part number digits, separator, three sort orders and image extensions.
- Standalone images receive a single number; each immediate subfolder receives a shared group number and numbered parts.
Watch out:
- Does not stitch or re-encode images. Does not recurse below immediate subfolders. The destination and default generated folder are excluded from discovery.
- Existing output stems are reserved; collisions receive a suffix. Ambiguous caption matches are skipped; missing captions do not block images.
- Move removes originals after the new pair is copied successfully. Review and confirmation are required in the browser.
- Stitcher ignores standalone filenames, so inspect the selected groups before proceeding.

#### Combine Dataset
How to use:
- Add at least two source folders in the folder list and choose a destination. Paths remain editable; folder controls browse, reorder, or remove entries.
- Copy is the default. Click **Preview** to inspect pair counts, missing/ambiguous pairs, actual base and suffixes, collision renames, and sample filenames without writing files. Copy can also run directly via **Combine datasets**.
- For Move, preview is required. Review the destination and counts, click **Move reviewed pairs**, and confirm. Changing a source, destination, or setting invalidates the review.
Parameters:
- Source folders: at least two dataset folders.
- Suffix for non-base sets: added to file names from non-base datasets to avoid collisions; with more than two datasets, suffixes auto-increment as `_B`, `_C`, `_D`.
- Image ext: extensions treated as image and caption pairs.
- Transfer mode: Copy keeps source files; Move removes successfully transferred image + `.txt` pairs.
Watch out:
- Only top-level image and `.txt` pairs are processed.
- The base set is the source with the most pairs; ties follow input order.
- Name collisions get `_1`, `_2`, and so on.

### Tag Tools

#### Dataset Tag Editor
- Open **Tag Editor** directly from the tool rail or Home. One workspace keeps Guided Tagging, Dataset Browser, staging, batch edits, and export together. Project Setup appears until the project is ready, then remains available on demand.
- Project Root is a project-specific path. Other tools keep separate dataset, source, and output paths. Once a project is selected, its existing `dataset/` can be offered to dataset tools.
- Guided Tagging shows the complete caption across steps, with controls to expand or copy it. The footer reports progress and save status for the current image. **Caption saved: … .txt** appears briefly after the file write. Close waits for pending draft saves. If saving fails, **Retry draft save** is available in the desktop footer or under **More** on narrow screens.
- In Guided Tagging, glossary results add/remove tags directly in the current step. Search covers the complete loaded glossary; **Browse all** and **Show more** expand the compact result grid. Selected tags in another step remain owned by that step.
- Typing manual tags updates the session draft and preview. The plus button (**Add tags**) moves those tags into the current image's selection. The reset button (**Clear input**) clears the manual draft. **Apply to all** previews the affected session drafts before confirmation. Its additions can be undone. **Save & Next Image** or **Save & Finish** writes the current image's caption after all guided steps are resolved. In Free Tagging, saving appends new tags after the retained caption tags.
- Moving selected dataset images to `_temp` or another folder first shows image/caption counts, missing captions, destination, and name conflicts. Existing sidecars move with images.
How to use:
- Fill **Project Root**, the parent folder that contains `database/`, `dataset/`, `dataset/_temp`, and `prompt.txt`.
- **Browse** opens the remembered Project Root first. With no remembered project it starts at `TAG_EDITOR_PROJECT_BASE` (default `E:\_Training DATA`) and falls back to the drive list when that location is unavailable.
- If Project Setup appears, run **Initialize Project** first.
- Use **Guided Tagging Flow** for structured image-by-image review.
- Open **Batch tag operations** beside the browser for direct add, remove, rename, and duplicate cleanup operations. Results distinguish inspected, changed, unchanged, skipped, failed, and backed-up captions.
- Search filenames and filter caption availability or selected images without rescanning. Filters apply to **loaded images**; increase **Load limit** to include more files. Selection is retained when filters change; **Stage selected** acts on the full selected count.
Parameters:
- Project Root: dataset project root. The tool resolves `database/`, `dataset/`, and `dataset/_temp` automatically.
- Image extensions: scanned image extensions such as `.png,.jpg`.
- Tags / mapping: used by Bulk Tag CRUD for add/remove or rename mappings such as `old->new; old2->new2`.
- Create `.bak` backups: creates backups before bulk edits.
Bulk Tag CRUD:
- Add Tags appends tags that are not already present.
- Remove Tags deletes matching tags.
- Rename Tags replaces tags using `old->new; old2->new2` mappings.
- Clean Duplicates removes duplicate tags.
Guided Tagging Flow:
- The flow stores session state in `dataset/_temp/tagging_session.json`.
- Final output remains normal sidecar `.txt` caption files.
- On desktop, the original neo panel organization keeps Selected / Preselected tags, Recommendations, Manual Tags, and Glossary directly accessible beside the image. Segment buttons and Previous/Next segment controls stay together; **Previous image** and **Save & Next** occupy the bottom action area. Pending manual tags stay in their original segment. The complete caption remains under the image with **Show all tags** for long captions.
- On mobile, the bottom dock opens tagging, Dataset Browser, Dataset Workspace, and ZIP export. Guided Tagging keeps the image visible above a scrollable tag workspace. The image toolbar handles zoom, **Jump to step** opens the step picker, and **More** holds session actions. Save errors appear next to the save action.
- Recommendation chips can repeat when the same tag comes from different mapped cheat-sheet groups, but selecting any copy adds one caption tag and hides the matching copies for that image.
- Manual tagging supports caption chips, autocomplete, glossary quick pick, keyboard shortcuts, and optional image preview inside the cheat-sheet overlay.
- Danbooru-aware autocomplete uses the local catalog under `data/tag_catalog/`; typing does not call Danbooru.
- Suggestions can show source, category, post count, validation state, alias mapping, glossary source, recent usage, and segment relevance when the local data supports it.
- Alias entries insert their canonical tag. Unknown tags are allowed and can be added to the project custom whitelist so they stop repeating as warnings.
- Segment ranking favors the active step, preferred tags, active tag packs, project history, recent tags, and glossary categories. **Show all tags** opens broader catalog results.
- Tag packs are project-local reusable groups stored in `database/tagging_assist.json`; applying a pack appends and deduplicates tags without overwriting existing tags.
- Pinned packs can be applied with `Alt+1` through `Alt+9`.
- **Uncertain / revisit later** stores uncertainty and notes in review metadata, not captions. The **Uncertain only** queue helps return to those images.
- Sibling propagation uses explicit groups and a preview. The default mode is append-only; replace modes must be selected deliberately by API callers.
- **Caption Lint** is advisory and never edits captions. It can report unknown tags, aliases, deprecated tags when known locally, duplicates, malformed tags, missing triggers, rare one-off tags, simple conflicts, grayscale/color advisories, and related quality-control issues.
- Optional machine suggestions are stored separately per image with model and threshold metadata. They do not change captions or completion status until the user adds a suggestion.
- **Inspect Dataset** runs the selected curated model as a resumable background job and stores Context Suggestions under `dataset/_temp/tag_suggestions/`.
- Context Suggestions are routed to the useful active segment (for example expression, pose/action, background, or camera), appear as compact **Detected** chips, and never write captions until clicked.
- Unchanged images reuse cached predictions. Image, model, threshold/sensitivity, classification-data, and suggestion-policy changes invalidate the relevant cache entries.
Watch out:
- Bulk Tag CRUD works in `dataset/_temp`.
- **Undo** restores files from `_temp` to `dataset/`.
- **Dataset zip** zips `dataset/` without `_temp`; after generation, **Download ZIP** transfers the archive through the browser, including when BatchBench is opened remotely.
- Folder browsing always refers to the filesystem of the machine running BatchBench, including when the UI is opened from a phone.
- **Move all from _temp** moves staged files into a timestamped folder.
- Add Tags can create new `.txt` files for images without captions after UI confirmation.
- The Tag Editor treats captions as simple tag lists. Use Caption Normalizer for files containing `#optional:` or `#warning:` blocks.

#### Dataset Health
- Open **Dataset Health** from the tool rail or Home. Select a dataset, choose Raw, Work in Progress (default), or Final, and click **Inspect Dataset**. A recognized project root offers its editable dataset folder.
- Quick Scan inspects file pairs, captions, and image headers; Deep Scan additionally verifies and decodes supported static images within a 16 MP safety limit. Animated/oversized decodes are explicitly skipped. Neither mode writes dataset files.
- Use Issues, All files, and Statistics to review findings. Select an issue and its affected files; open a caption or use a deterministic Quick Fix. Quick Fix preview shows each proposed change and requires confirmation; only captions are changed.
- Scan Rules: short edge 512 px, maximum aspect ratio 3:1, large image warning 16 MP; choose token estimate, exact local tokenizer or disabled, optional trigger override, recursion, and cache. Thresholds are review warnings, not training requirements.
- Existing caption saves and Quick Fixes use fingerprints and atomic replacement; the last Quick Fix has guarded recovery data outside the dataset. After a change, affected files are rechecked using valid cached metadata. External changes require reinspection.
- Download the complete JSON or readable TXT report outside the training dataset. Report readiness applies only to enabled checks; a cancelled or incomplete scan is not a clean result.
- Inspection cache is local and bounded (up to eight dataset cache files, 24 MiB per file). Force full scan bypasses it; Clear cache removes the selected dataset cache. No GPU, network, or new dependencies are required. Exact tokenizer fallback is explicitly labeled. Pipeline retains separate export blocking rules.

#### Duplicate Finder
How to use:
- Choose the working dataset and optionally a separate read-only reference dataset. Exact Scan compares equal-sized files using SHA-256; Visual Scan also computes decoded pixel hashes and compact perceptual hashes. Strict, Balanced and Broad are heuristic presets, not AI confidence scores.
- Review groups in the side-by-side or overlay workspace. Set a reference image, compare captions and mark Keep or Quarantine. Visual groups are direct pairs; similar images are not necessarily redundant. Save & Next records decisions, including keeping any undecided group members.
- Mark confirmed duplicates in bulk only for exact/pixel groups without caption conflicts. Review changes shows a guarded move plan. No permanent image deletion; quarantine is outside the active dataset, on the same filesystem when possible. Recovery restores original paths without overwrite.
- Caption copy is explicit, previewed and recoverable; the reference folder is never written. After applying changes, incremental revalidation starts automatically; unchanged fingerprints and eligible saved review decisions are reused. Reports are downloadable as JSON or TXT.
- Visual scan skips animated, invalid and oversized images (16 MP safety guard). The 20,000-image, 500,000 candidate comparison and 20,000 visual group limits prevent unbounded workloads; partial results are labeled. Force full scan bypasses cached fingerprints. No new model, GPU or dependency is needed.

#### Image Culling
How to use:
- Select an editable working dataset, choose Quick Review or Assisted Review, and Start Review. Resume a saved session or explicitly archive it with Start new review. Source database, staging and quarantine folders are excluded.
- In Focus Review, use 1 Keep, 2 Maybe, 3 Reject, 0 Clear, arrows to navigate, Ctrl+Z to undo, F for fullscreen, Space for Fit/actual size, and +/− for zoom. Auto-advance is enabled initially. Decisions and the cursor are saved outside the dataset.
- Contact Sheet shares review state, offers paginated lazy thumbnails, Shift-range selection, batch decisions, and filters. Optional Needs Crop is independent of review state; kept marked files are available for future crop workflow. Target count is informational only.
- Assisted Review analyzes lightweight quality flags sequentially while you review. Flags are hints, not scores or automatic rejection. Oversized or animated images may be skipped; use Locate Original for on-disk inspection.
- Review rejects previews the selected image and sidecar moves into a separate culling quarantine. Keep at least one image; Maybe and Unreviewed remain unchanged. Recovery supports individual pairs or operations and never silently overwrites. Refresh inventory after external edits and download JSON/TXT reports.
- Review state is local, bounded to 20,000 images per session; no new models, GPU, or network access required.

#### Caption Normalizer
How to use:
- Fill Dataset folder, choose preset type and preset file, then click **Preview changes**.
- Review changed captions and totals, then click **Apply this preview**. Changing any relevant setting or source file requires a new preview. **Scan dataset** is informational and does not enable Apply.
Parameters:
- Dataset folder: folder containing images and `.txt` captions.
- Image extensions: image extensions matched with `.txt` captions.
- Include subfolders: scans recursively.
- Create missing `.txt`: writes empty captions for images without a caption.
- Create backups (`.bak`): backs up captions before overwrite.
- Normalize order: sorts tags according to the selected preset.
- Preset type/file: JSON preset under `presets/<type>/`.
- Extra remove, keep, and identity tags: comma-separated or newline-separated overrides.
- Move unknown backgrounds to `#optional:`: moves tags not listed in `allow_general` to the optional block.
- Background frequency threshold: overrides preset `frequency_threshold`; blank uses the preset value.
- Preview limit: number of files shown in preview.
Supported caption formats:
- `tag1, tag2, tag3`
- `#optional: tagA, tagB`
- `#warning: note`
Preset rules:
- Presets live under `presets/<type>/`, for example `presets/anime/normalize_v1.json`.
- Rule order is trim, replace, remove, deduplicate, optional handling, background policy, then sort.
- `remove_tags` removes exact matches unless the tag is kept.
- `remove_regex` uses case-insensitive Python regex.
- `replace_map` replaces exact tags.
- `keep_tags`, extra keep tags, and identity tags are preserved.
- `optional_handling` moves configured tags to `#optional:`.
- `sort` can prioritize groups before alphabetic ordering.
- `background_policy` can keep broad background tags while moving specific or rare background tags to optional.
Watch out:
- Apply uses a one-time server-validated preview. Stale, reused, or changed plans are rejected.
- Invalid regex rules are ignored.
- Add new presets under `presets/<type>/` and click Reload in the UI.

#### Auto Tag Assist
How to use:
- Fill Dataset Folder, choose a curated model, configure the trigger tag and policy, then click **Generate proposals**. This first action never writes captions.
- Review each proposed caption, existing/kept/added/dropped tags, excluded tags, and write policy. Select the rows to change, then click **Apply reviewed proposals**.
Parameters:
- Dataset Folder: folder containing images and optional `.txt` captions.
- Model: CAFormer S36 dbv4 (ONNX/CPU) or WD SwinV2 Tagger v3 (Timm/PyTorch).
- Model manager: explicit Download or Install from local folder; no model is downloaded silently.
- Trigger tag: inserted first and protected from filtering.
- Character policy: default is `Character - omit identity`, which removes recurring identity traits while keeping promptable expression, pose, outfit, and scene tags.
- Threshold: optimized uses CAFormer `best_threshold` per tag or WD model-specific MCUT/default behavior; custom settings remain under Advanced.
- Jio7 semantic categories: the recommended defaults keep action, expression, object, setting, and other.
- Replacement mode: replaces selected existing captions after creating a timestamped backup; generating proposals writes nothing.
- Color sanity: can drop weak color-attribute tags when the image does not support them.
Watch out:
- The model can only return tags from its known vocabulary.
- Review preview samples before writing captions, especially after changing thresholds or policy overrides.
- A normal strict character-policy run should report `Final policy leaks: 0`.

#### CLIP Token Check
How to use:
- Fill Dataset Folder, choose mode, then click **Scan captions**.
- Review Over limit, Near limit, and Longest captions. **Open caption** takes you to Dataset Health with that caption and its paired image for inspection.
Parameters:
- Image Extensions: image and `.txt` pairs to scan.
- Token Limit: warning threshold; default is `77`.
- Top N: number of longest captions to show.
- Mode `estimate`: lightweight scan without an extra tokenizer.
- Mode `exact`: uses a locally cached CLIP tokenizer from `transformers`; otherwise the scan falls back to estimate without downloading.
- Recursive scan: includes subfolders.
- Include `_temp`: scans staging captions when needed.
Watch out:
- Use this as a review signal, not an automatic deletion rule.
- Run it again after caption cleanup to confirm token counts are reasonable.

### Workflow

#### Dataset Workflow
How to use:
- Choose a dataset source, final output folder, and starting point. The normal options for that starting point remain visible; model thresholds and rule overrides are under Advanced.
- Click **Preview Workflow** and inspect the step plan before **Run Workflow**. The custom step builder remains under Advanced.
Parameters:
- Dataset Source Folder: original dataset copied into the working folder.
- Working Directory: job workspace at `<working>/jobs/<job_id>/`.
- Output Directory: destination for final artifacts such as zip files.
- Working copy mode: `copy`, `hardlink`, or `incremental`.
- Run controls: Preview Workflow, Run Workflow, Resume Workflow at manual review, Stop Workflow, and Open Working Folder.
- Step cards can run Offline Tagger, Tag Editor, Normalization, Zip result, dedup tags, converter, photo adjust, combine, renumber, stitch, and webtoon split steps.
Workflow:
- Prepare working copy, run step cards in order, then update artifacts and logs.
Watch out:
- The pipeline does not modify the original dataset.
- Put image-only steps before steps that edit captions.
- `Zip result` should usually be the last step.
- The Dataset Tag Editor pipeline step uses the `_temp` staging workflow for non-manual modes.
- Pipeline state is stored in `_work/pipeline_jobs/<job_id>/state.json`.

### Reference

#### Tag Glossary Wiki
How to use:
- Search the collection or expand a category in the folder tree. Recently viewed and Favorites provide quick access; the tree and article reader scroll independently on desktop.
- Select a tag to load the Overview, Related tags and Full wiki tabs. View all reference images or open an image and use the left/right arrow keys. Follow wiki-linked tags and use the article back/forward buttons.
- Copy tag uses the caption-space format. Add tags opens a multi-tag entry dialog with a normalized preview and category selection; use the category and article action menus for management.
- Removing a category moves its tags to Unsorted. Reading or favoriting an uncollected reference does not add it to the collection.
Parameters:
- Glossary data is stored in `tag_editor_glossary.json`. Favorites, recent references and explorer preferences are stored in this browser.
- Normal lookups use the existing cache; Refresh from Danbooru explicitly requests fresh data for the selected tag.
Watch out:
- Internet access is required for uncached Danbooru wiki or reference-image fetches and explicit refresh.
- The glossary syncs with the Dataset Tag Editor quick picker in the same browser session. No dataset captions or images are modified by reference browsing.

#### Settings
How to use:
- Configure **Guided Tagging Flow** step cards. Each card is one review question such as Body Composition or Camera Angle.
- Choose `Single choice` when one answer should replace other tags in the same step.
- Choose `Multi choice` when several tags may remain together.
- Choose `Manual tagging` for full-caption editing with autocomplete and glossary quick pick.
- Configure Danbooru Tag Suggestions by syncing from Danbooru, importing CSV, exporting CSV, rebuilding the local index, and choosing category filters.
- Save the config after reviewing changes.
Parameters:
- Step Label and ID define the user-facing name and stable metadata key.
- Mode controls single-choice, multi-choice, or manual-tagging behavior.
- Default queue controls the initial filter: Missing only, All images, Conflict only, Not reviewed, or other supported queue modes.
- Required, Auto advance, Segment-only autosuggest, Danbooru catalog autosuggest, and Allow Not Applicable tune step behavior.
- Tags define answer options for single and multi-choice steps.
- Global Behavior controls default target area, image fit, thumbnail preload count, keyboard shortcuts, auto-save, current tags, and progress display.
- Catalog settings control local Danbooru suggestions, deprecated tag inclusion, minimum post count, maximum suggestions, and allowed Danbooru categories.
- Create steps can build editable draft steps from a `prompt.txt` cheat sheet.
- The Tagging Flow Setup preview keeps duplicate recommendation chips only when they come from different mapped cheat-sheet groups; defaults and final captions still count each normalized tag once.
Watch out:
- Danbooru catalog suggestions are local while typing. The app contacts Danbooru only when you manually sync or fetch wiki/reference data.
- Export JSON before large flow changes if you want a backup.
- Change step IDs carefully after review has started because IDs are used by metadata.
- Cheat sheets are vocabulary references; Guided Tagging Flow is the workflow. Imported steps are not saved until you click Save config.

---

## Offline Autotagger Reference

### What the autotagger does

The Offline Autotagger uses the selected curated model to produce probabilities for known Danbooru tags. It does not generate arbitrary natural-language captions, and it cannot invent tags outside the model vocabulary. Accepted tags are written as comma-separated sidecar `.txt` captions with spaces (`long hair`). Jio7, model metadata, Danbooru lookups, and policy matching continue to use underscore keys internally (`long_hair`).

### Processing order

```text
profile adapter inference
-> model-aware optimized/custom threshold
-> model category/rating filter
-> Jio7 semantic filter
-> semantic policy
-> color sanity
-> model category split
-> tag limits
-> custom exclusions
-> final policy safety filter
-> trigger insertion
-> leak audit
-> .txt write
```

The semantic policy runs before MCUT and tag limits so blocked identity tags do not consume the strongest scores or fill the tag cap before useful controllable tags are considered.

### Character identity policy

`Character - omit identity` is the default policy for new runs.

| Group               | Examples                                  | Default  |
| ------------------- | ----------------------------------------- | -------- |
| Character names     | named WD character tags                   | Removed  |
| Demographic         | `1girl`, `solo`                           | Removed  |
| Appearance identity | `blue hair`, `long hair`, `blue eyes`     | Removed  |
| Body identity       | `large breasts`, `wide hips`, `dark skin` | Removed  |
| Permanent marks     | `tattoo`, `scar`, `mole`                  | Optional |
| Expression          | `smile`, `closed eyes`                    | Kept     |
| Pose/framing        | `sitting`, `cowboy shot`                  | Kept     |
| Outfit/accessory    | `red dress`, `hair ornament`              | Kept     |
| Scene               | `indoors`, `window`, `sunset`             | Kept     |

Omitted recurring identity is expected to bind more strongly to the trigger, while captioned variable details remain promptable. Custom keep and block overrides are available in Advanced settings.

### Threshold modes

`fixed` uses static confidence thresholds for general and character tags. `mcut` estimates a per-image threshold from score gaps, with relax values that can lower the threshold for each category. Minimum-tag settings can force MCUT to keep weaker tags; after identity groups are removed this can introduce low-confidence filler, so `Policy MCUT minimum general tags` defaults to `0` for strict character-policy output.

### Existing caption behavior

Replacement is the new default. When replacement is enabled, existing `.txt` captions selected for processing are copied to:

```text
.batchbench_backup/offline_tagger_YYYYMMDD_HHMMSS/
```

Then the generated main caption is written atomically. Turning replacement off skips non-empty existing captions and only creates missing or empty captions. Preview mode writes nothing and creates no backup. Legacy `write_mode=append` is still accepted for saved configurations and direct callers, but it is not exposed as the normal default UI behavior.

### Trigger tag

The trigger tag is always pinned first. It is exempt from semantic policy filtering, exact exclusions, regex exclusions, sorting, and the final leak audit.

### Color sanity

Color sanity checks color-attribute tags such as hair, eye, and skin colors against the image. Low-presence color tags can be dropped unless their WD score passes the high-score override. Its ratio, saturation, value, and override parameters are available in Advanced settings.

### Preview and logs

Use Preview only to verify kept and removed tags before writing. Logs show the selected policy, blocked groups, replacement mode, backup path, sample kept tags, sample policy removals, aggregate policy drops, skipped existing captions, and final leak count. A normal character-policy run should report `Final policy leaks: 0`.

### Pipeline behavior

The Dataset Workflow Offline Tagger uses the same `services/offline_tagger.py` and `services/tag_policy.py` implementation as the standalone tool. New workflow configurations default to `Character - omit identity` and replacement with backups, while legacy saved `write_mode` values are still parsed.

### Limitations

- Semantic groups are deterministic rules, not perfect visual understanding.
- Each supported model can only return tags from its known vocabulary.
- Low-confidence or visually ambiguous content may still require manual correction.
- Policy leak audit verifies tags, but you should still review samples.
- Outfit details that are also permanent character design elements may need custom keep/block overrides depending on the dataset.

### Examples

Example A: identity removed

Input WD candidates:

```text
1girl, solo, blue hair, long hair, blue eyes, smile,
looking at viewer, red dress, sitting, indoors, window
```

Output:

```text
mytrigger, smile, looking at viewer, red dress, sitting, indoors, window
```

Example B: expression exception

Input:

```text
1girl, white hair, closed eyes, hair ornament, smile, upper body
```

Output:

```text
mytrigger, closed eyes, hair ornament, smile, upper body
```

---

## Tips

- If a tool says **folder not found**, paste the full path, for example:

  ```text
  D:\_Training DATA\MySet
  ```

- You can drag a folder into many path boxes to paste its path.
- Back up important data before bulk operations.

### Tag Editor staging workspace

The Dataset Browser reads `dataset/`, excluding `dataset/_temp/`. Choose **Workspace**
beside Refresh to show the **Staging Workspace**, or stage selected images to open it
automatically. Hiding the panel leaves staged files untouched. Resize the divider by
dragging or using arrow keys; double-click or Home restores the balanced layout.

Stage Selected and Return Selected move images with their existing caption sidecars.
Staging and returning preserve relative folders; conflicts are renamed and logged.
Return All returns staged pairs to matching dataset folders. The separate dataset
maintenance command can flatten subfolder files into dataset root explicitly.

Tag Explorer scans staged captions. Select tags, choose an operation, and use
**Preview Changes** before **Apply to N captions**. The target count uses paired caption
files, including empty captions. Add Tags offers caption creation with confirmation
when all staged images lack sidecars. Preview writes no captions
or backups and provides no rollback. Manual input pauses automatic selection sync;
**Sync to Tags** resumes it. Export ZIP excludes everything under `_temp/`, including
staged images, and includes other files under `dataset/`.

Guided Tagging locks future steps until each current step has tags or is explicitly
marked **Not Applicable**. Completed steps can be revisited without clearing later
choices. **Save & Next** writes captions after all guided steps are resolved.

The launcher counts confirmed caption writes separately from saved session drafts.
Autosuggest shows model availability, inspection phase, actual image progress and
cancellation. **Balanced** sensitivity keeps the existing `normal` behavior. Model
download or inspection failures do not block manual tagging. Filename/caption filters
work on loaded images; **Select visible** retains selections outside the current filter.
Export includes all dataset subfolders, even when the browser's Recursive option is off.

### Project Hub (Home)

Open an existing structured project or standalone dataset through **Change project** / Project Library. Pin, search, rename display labels, add notes, and resume saved work. Switching checks active operations and drafts, then reloads the UI with the selected context; independent overrides and preferences are project-scoped. Saved progress is historical, not a readiness score. Home reads existing session summaries without scanning images. Explicitly link a chapter source in Project Details when it is outside the working dataset. Relocation updates registry metadata only; old path-keyed sessions remain at their original locations. Forgetting an entry never removes images, captions, or tool sessions. Use tools independently to leave project mode.
