# BatchBench learning guides

Tool usage and parameters remain in README.md. Dataset rules and accepted decisions
remain in their respective documents. This file contains task-oriented guidance
that complements them. The Knowledge Base renders the sections below.

## Your first BatchBench dataset

A dataset is a collection of images with matching text captions. BatchBench helps
prepare those files; automatic suggestions are not a substitute for manual review.

1. Collect and clean your source images. Use image preparation tools only if needed.
2. Open Dataset Tag Editor and initialize a project using a suitable source folder.
3. Use Guided Tagging Flow or manual tagging to review each caption.
4. Open Dataset Health to inspect missing pairs and caption issues.
5. Review the final editable dataset rather than the retained source or staging folder.

Read Understanding folder roles and Image and caption pairs before moving files.

## Prepare manga or webtoon images

Start from source material and select only the steps that match your input.

1. If the source is EPUB, extract the images with EPUB Image Extractor.
2. If the source consists of long pages with separators, preview and split panels with Webtoon Splitter.
3. If filenames or immediate subfolders are inconvenient, preview Flatten & Renumber.
4. Use Image Stitcher only when numbered fragments should become one image.
5. Apply Photo Adjust or brush tools only to images requiring correction.
6. Review captions in Dataset Tag Editor, then inspect with Dataset Health.

## Merge datasets safely

1. Check each dataset with Dataset Health if its pair integrity is uncertain.
2. Open Combine Datasets, add the source folders and choose a separate destination.
3. Keep Copy unless you explicitly intend to remove successfully transferred source pairs.
4. Preview the operation and review base selection, suffixes, conflicts and missing pairs.
5. Execute the reviewed transfer and inspect the resulting dataset.

Do not use Image Stitcher for this task: it combines image pixels rather than datasets.

## Clean automatically generated tags

1. Generate proposals in Auto Tag Assist and review the selected model and policy.
2. Review existing, added, kept and dropped tags before applying selected proposals.
3. Use Dataset Tag Editor for human corrections.
4. If a consistent cleanup rule is needed, preview a Caption Normalizer preset before applying it.
5. Inspect the resulting captions with Dataset Health and CLIP Token Check.

## Organize fragmented comic images

Use Flatten & Renumber when files need consistent names and a flat structure.
Use Image Stitcher when the content of numbered fragments needs to be joined.
Use Combine Datasets only for merging separate captioned collections.

1. Inspect source folders and decide which result you need.
2. Preview renaming if groups need consistent filenames.
3. If the result contains compatible numbered fragments, preview them in Image Stitcher.
4. Review the selected groups, order, dimensions and output before stitching.

## Final dataset inspection

1. Open Dataset Health and inspect the intended final dataset.
2. Review missing and orphaned captions, empty captions, duplicate or malformed tags and staging leftovers.
3. Open the affected captions and inspect their paired images before editing.
4. Use CLIP Token Check to review long captions; the warning threshold is not an automatic deletion rule.
5. Repeat the relevant inspection after changes.

## Missing or orphaned captions

An image and its caption must have the same filename stem. A missing caption
does not mean the image itself is damaged.

1. Inspect the correct folder with Dataset Health.
2. Review missing and orphaned pairs and confirm their intended filenames.
3. Create an empty missing caption only when you intend to review and fill it.
4. Reinspect after corrections. Do not blindly delete orphaned files.

## Incorrect grouping or output conflicts

Image Stitcher groups numbered fragments; standalone filenames are not groups.
Flatten & Renumber organizes names without combining pixels. Combine Datasets
handles image-caption pairs.

1. Check the actual source filenames and destination.
2. Review duplicate part numbers, conflicting output names and skipped items in the preview.
3. Adjust the source or settings, then generate a fresh preview before retrying.
4. Avoid overwrite unless the existing output is intentionally replaceable.

## Recover from incorrect captions

Recovery depends on the tool, the write policy and available working copies or backups.
A preview does not create a backup by itself.

1. Stop further writes and identify the affected dataset and operation.
2. Review the operation report, available working copies, staging data or feature-specific backups.
3. Recover only the intended captions, keeping their matching image stems intact.
4. Reopen and inspect the recovered captions before continuing.

If no recovery copy exists, do not assume that a universal undo is available.
