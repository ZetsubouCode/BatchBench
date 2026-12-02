"""Read-only, offline knowledge base presentation model.

Existing README extraction stays authoritative for tool usage. The metadata below
describes discovery, examples and navigation, not operational defaults.
"""
import re
from collections import Counter

# purpose, use cases, input, output, related ids, actual navigation key, aliases
TOOL_INFO = {
    "home": ("Resume work and inspect the active workspace.", "Start a new project or return to recent dataset preparation tasks.", "Optional project or dataset folder", "Workspace overview and tool shortcuts", ["tags", "health"], "home", "workspace dashboard project recent tools"),
    "webp": ("Convert image formats to PNG.", "Standardize image formats before editing or assembly.", "Supported images", "PNG files", ["batch", "rename"], "webp", "convert webp jpg png format"),
    "batch": ("Adjust lighting and color across a collection.", "Apply consistent exposure, contrast or color to many images.", "Source images", "Adjusted images", ["webp", "blur"], "batch", "photo brightness contrast exposure preset"),
    "blur": ("Blur a selected area of an image.", "Obscure unwanted details without editing the entire image.", "Image and painted mask", "Locally blurred image", ["color-brush", "batch"], "blur_brush", "blur mosaic mask censor"),
    "color-brush": ("Paint targeted color corrections.", "Correct selected image regions rather than changing every pixel.", "Image and brush strokes", "Edited image", ["blur", "palette_helper"], "color_brush", "recolor paint brush"),
    "palette_helper": ("Sample and organize manga reference colors.", "Build a palette for hair, eyes, outfit or custom roles.", "Manga reference", "Color samples", ["color-brush"], "palette_helper", "manga color eyedropper swatch"),
    "epub-extractor": ("Extract images from EPUB books.", "Collect source pages from a book before preparing images.", "EPUB files", "Extracted image folders", ["webtoon", "rename"], "epub_extractor", "ebook manga extract pages"),
    "webtoon": ("Split long chapter images at separators.", "Extract panels from vertically arranged webtoon pages.", "Chapter images", "Separate PNG panels", ["epub-extractor", "merge", "rename"], "webtoon", "split crop panels gutters stripes"),
    "merge": ("Join numbered image fragments into one image per group.", "Reconstruct split comic pages or join fragments in sequence.", "Numbered image fragments", "One PNG per group", ["rename", "combine", "webtoon"], "merge", "stitch groups merge join fragments gabung"),
    "rename": ("Flatten folders and number files consistently.", "Organize scattered images without stitching or re-encoding them.", "Images and immediate subfolders", "Renumbered images and matching captions", ["merge", "combine"], "rename", "group renamer flatten organize filenames"),
    "combine": ("Merge dataset folders while preserving image-caption pairs.", "Combine prepared datasets without joining the image pixels.", "At least two dataset folders", "Combined image-caption pairs", ["merge", "rename", "health"], "combine", "merge combine dataset folders gabung"),
    "tags": ("Review and edit captions manually.", "Prepare accurate captions using guided or manual tagging and bulk edits.", "Tag Editor project", "Reviewed captions", ["offline", "normalize", "health", "tag-wiki"], "tags", "guided tagging manual bulk crud prompt"),
    "health": ("Inspect dataset integrity and caption issues.", "Find missing or orphaned captions, damaged images, duplicate tags and other issues with stage-specific checks.", "Dataset folder", "Issue report and review tools", ["clip-tokens", "tags", "normalize"], "health", "audit check missing txt orphan error"),
    "duplicates": ("Find identical and visually similar images.", "Review repeated images before cropping and tagging, then quarantine unwanted pairs.", "Working dataset and optional protected reference folder", "Reviewed groups and recoverable quarantine operations", ["health", "tags"], "duplicates", "duplicate similarity hash quarantine exact pixel compare"),
    "culling": ("Review and select images before preparation.", "Use keyboard-driven Keep, Maybe, Reject and crop markers; quarantine only confirmed rejects.", "Working dataset folder", "Persistent review decisions and recoverable rejected pairs", ["duplicates","health","tags"], "culling", "culling reject keep maybe photo selection review contact sheet crop quarantine"),
    "crop": ("Crop images in sequence.", "Use source-pixel crop geometry, optional Needs Crop queue, and recoverable output.", "Working dataset and output folder", "Verified crops and caption-review list", ["culling","health","tags"], "crop", "crop trim resize region rotation output recover"),
    "normalize": ("Clean existing captions using preset rules.", "Remove unwanted or repeated tags and apply consistent caption policy.", "Existing captions and preset", "Reviewed normalized captions", ["offline", "tags", "health"], "normalize", "cleanup dedup remove replace caption rules"),
    "offline": ("Generate local model caption proposals for review.", "Start with model suggestions instead of entering every tag manually.", "Images and supported local model", "Reviewable caption proposals", ["tags", "normalize", "health"], "offline_tagger", "offline tagger autotagger caformer wd model"),
    "clip-tokens": ("Inspect caption token lengths.", "Find captions near or above a configured warning threshold.", "Image-caption pairs", "Token review report", ["health", "normalize"], "clip_tokens", "clip length tokenizer 77 tokens"),
    "pipeline": ("Plan and run a sequence of dataset operations.", "Repeat a multi-step preparation workflow with a working copy.", "Dataset and step plan", "Reviewed workflow artifacts", ["tags", "health", "normalize"], "pipeline", "pipeline automation workflow zip"),
    "tag-wiki": ("Look up tag meanings and related references.", "Understand unfamiliar Danbooru vocabulary before using it.", "Tag or collection", "Definition and references", ["tags", "settings"], "tag_wiki", "glossary wiki danbooru definition"),
    "settings": ("Configure tagging flow and application behavior.", "Customize review steps and local suggestions for your workflow.", "Configuration", "Saved preferences", ["tags", "tag-wiki"], "settings", "preferences guided flow catalog"),
}

EXAMPLES = {
    "webp": {"kind": "files", "before": ["image.jpg", "image.webp"], "after": ["image.png", "image_1.png"]},
    "health": {"kind": "files", "before": ["001.png + 001.txt", "002.png"], "after": ["001: matched pair", "002: missing caption"]},
    "clip-tokens": {"kind": "files", "before": ["001.txt", "002.txt"], "after": ["001: within threshold", "002: review token warning"]},
    "merge": {"kind": "stitch", "before": ["001_1.png", "001_2.png", "001_3.png"], "after": ["001.png"]},
    "rename": {"kind": "files", "before": ["cover.png", "Chapter A/page1.png", "Chapter A/page2.png"], "after": ["001.png", "002_1.png", "002_2.png"]},
    "combine": {"kind": "files", "before": ["A/001.png + 001.txt", "B/001.png + 001.txt"], "after": ["001.png + 001.txt", "001_B.png + 001_B.txt"]},
    "normalize": {"kind": "tags", "before": ["character name", "long hair", "watermark", "long hair"], "after": ["character name", "long hair"]},
    "offline": {"kind": "tags", "before": ["character name"], "after": ["character name", "long hair", "blue eyes"]},
    "tags": {"kind": "tags", "before": ["character name", "long hair"], "after": ["character name", "long hair", "blue eyes"]},
}

# Only explicit public-facing sections are read. Never expose arbitrary doc paths.
ARTICLES = [
    ("first-dataset", "Getting Started", "Your first BatchBench dataset", "docs/KNOWLEDGE_BASE.md", "Your first BatchBench dataset", "Initialize a project, review captions and inspect the result.", ["tags", "health"]),
    ("folder-roles", "Getting Started", "Understanding folder roles", "docs/DATASET_RULES.md", "3. Dataset Tag Editor Project Layout", "Know where source, editable and staging files belong.", ["tags", "pipeline"]),
    ("caption-format", "Getting Started", "Caption format and tag vocabulary", "docs/DATASET_RULES.md", "1. Canonical Caption Format", "Understand comma-separated tags and the Danbooru boundary.", ["tags", "tag-wiki"]),
    ("image-pairs", "Getting Started", "Image and caption pairs", "docs/DATASET_RULES.md", "2. Image and Caption Pairing", "Understand why matching filenames matter.", ["combine", "health"]),
    ("safe-files", "Getting Started", "Safe dataset operations", "docs/DECISIONS.md", "D004 - Safety comes from separation before backup files", "Understand copies, staging and preview before changing files.", ["combine", "pipeline"]),
    ("manual-authority", "Getting Started", "Manual review and automation", "docs/PRODUCT.md", "1. Manual tagging is authoritative", "Understand why automated suggestions need review.", ["offline", "tags"]),
    ("manga-recipe", "Workflow Recipes", "Prepare manga or webtoon images", "docs/KNOWLEDGE_BASE.md", "Prepare manga or webtoon images", "Choose only the image preparation steps you need.", ["epub-extractor", "webtoon", "rename", "tags", "health"]),
    ("merge-recipe", "Workflow Recipes", "Merge datasets safely", "docs/KNOWLEDGE_BASE.md", "Merge datasets safely", "Preserve pairs and review the destination before transfer.", ["combine", "health"]),
    ("caption-recipe", "Workflow Recipes", "Clean automatically generated tags", "docs/KNOWLEDGE_BASE.md", "Clean automatically generated tags", "Review suggestions, normalize and inspect captions.", ["offline", "tags", "normalize", "health"]),
    ("fragment-recipe", "Workflow Recipes", "Organize fragmented comic images", "docs/KNOWLEDGE_BASE.md", "Organize fragmented comic images", "Understand when to renumber and when to stitch.", ["rename", "merge", "combine"]),
    ("final-review", "Workflow Recipes", "Final dataset inspection", "docs/KNOWLEDGE_BASE.md", "Final dataset inspection", "Inspect integrity and token warnings before using the dataset.", ["health", "clip-tokens"]),
    ("missing-pairs", "Troubleshooting", "Missing or orphaned captions", "docs/KNOWLEDGE_BASE.md", "Missing or orphaned captions", "Find and inspect missing or unmatched sidecar files.", ["health", "tags", "combine"]),
    ("group-conflicts", "Troubleshooting", "Incorrect grouping or output conflicts", "docs/KNOWLEDGE_BASE.md", "Incorrect grouping or output conflicts", "Review names, groups and destination before retrying.", ["merge", "rename", "combine"]),
    ("recover-captions", "Troubleshooting", "Recover from incorrect captions", "docs/KNOWLEDGE_BASE.md", "Recover from incorrect captions", "Identify what changed and use the applicable recovery mechanism.", ["tags", "normalize", "offline", "health"]),
]


def extract_section(text, heading):
    """Keep nested headings and fenced blocks; stop at the next peer heading."""
    lines, level, fenced = [], None, False
    for line in text.splitlines():
        match = None if fenced else re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if level is None:
            if match and match[2] == heading:
                level = len(match[1])
            continue
        if match and len(match[1]) <= level:
            break
        lines.append(line)
        if line.strip().startswith(("~~~", chr(96) * 3)):
            fenced = not fenced
    return "\n".join(lines).strip()


def markdown_blocks(text):
    """Conservative local Markdown subset; rendered by escaping Jinja templates."""
    blocks, code, paragraph = [], None, []
    def flush():
        if paragraph:
            blocks.append({"kind": "p", "text": " ".join(paragraph)})
            paragraph.clear()
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(("~~~", chr(96) * 3)):
            flush()
            if code is None:
                code = []
            else:
                blocks.append({"kind": "code", "text": "\n".join(code)})
                code = None
        elif code is not None:
            code.append(raw)
        elif not line:
            flush()
        elif re.match(r"^#{1,6}\s+", line):
            flush()
            blocks.append({"kind": "heading", "text": re.sub(r"^#+\s+", "", line)})
        elif re.match(r"^(?:[-*]|\d+[.)])\s+", line):
            flush()
            kind = "step" if line[0].isdigit() else "bullet"
            value = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line)
            if blocks and blocks[-1]["kind"] == kind:
                blocks[-1]["items"].append(value)
            else:
                blocks.append({"kind": kind, "items": [value]})
        elif line != "---":
            paragraph.append(line)
    flush()
    if code is not None:
        blocks.append({"kind": "code", "text": "\n".join(code)})
    return blocks


def build_articles(items, read_text, resource_path):
    """Build from trusted packaged resources on request; no network or writes."""
    articles = []
    for original in items:
        item = dict(original)
        info = TOOL_INFO.get(item["id"])
        if info:
            purpose, best, inp, out, related, target, aliases = info
        else:
            purpose, best, inp, out, related, target, aliases = item["summary"], "", "", "", [], "", ""
        item.update(category="Tool Reference", purpose=purpose, best=best,
                    input=inp, output=out, related=related, target=target,
                    aliases=aliases, example=EXAMPLES.get(item["id"]),
                    source="README.md", missing=not bool(item["steps"]),
                    blocks=[])
        articles.append(item)
    # Read each selected resource just once; source edits appear on next page load.
    sources = {}
    for aid, category, title, path, heading, purpose, related in ARTICLES:
        if path not in sources:
            sources[path] = read_text(resource_path(path))
        section = extract_section(sources[path], heading)
        articles.append(dict(id=aid, category=category, group="", title=title,
                             purpose=purpose, best="", input="", output="",
                             related=related, target="", aliases="", example=None,
                             source=path, source_title=heading, missing=not bool(section),
                             blocks=markdown_blocks(section), raw_source=section, steps=[], details=[], watch=[]))
    counts = Counter(item["id"] for item in articles)
    if any(value > 1 for value in counts.values()):
        raise ValueError("Duplicate knowledge base article id")
    return articles
