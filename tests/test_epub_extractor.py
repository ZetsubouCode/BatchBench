import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from services.epub_extractor import handle


def _write_test_epub(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>""",
        )
        zf.writestr(
            "OEBPS/content.opf",
            """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <metadata>
    <meta name="cover" content="cover-image"/>
  </metadata>
  <manifest>
    <item id="cover-image" href="Images/cover.jpg" media-type="image/jpeg"/>
    <item id="chap1" href="Text/chapter1.xhtml" media-type="application/xhtml+xml"/>
    <item id="chap2" href="Text/chapter2.xhtml" media-type="application/xhtml+xml"/>
    <item id="page1" href="Images/page001.jpg" media-type="image/jpeg"/>
    <item id="page2" href="Images/page002.png" media-type="image/png"/>
  </manifest>
  <spine>
    <itemref idref="chap2"/>
    <itemref idref="chap1"/>
  </spine>
</package>""",
        )
        zf.writestr(
            "OEBPS/Text/chapter1.xhtml",
            """<?xml version="1.0"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <body><img src="../Images/page001.jpg"/></body>
</html>""",
        )
        zf.writestr(
            "OEBPS/Text/chapter2.xhtml",
            """<?xml version="1.0"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <body><svg><image href="../Images/page002.png"/></svg></body>
</html>""",
        )
        zf.writestr("OEBPS/Images/cover.jpg", b"cover")
        zf.writestr("OEBPS/Images/page001.jpg", b"page1")
        zf.writestr("OEBPS/Images/page002.png", b"page2")


class EpubExtractorTests(unittest.TestCase):
    def test_extracts_in_reading_order_with_cover_first_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub = root / "Book One.epub"
            out = root / "out"
            _write_test_epub(epub)

            active_tab, log, meta = handle(
                {
                    "epub_input": str(epub),
                    "output_dir": str(out),
                    "use_reading_order": "on",
                    "extract_cover": "on",
                    "create_report": "on",
                },
                {},
            )

            self.assertEqual(active_tab, "epub_extractor")
            self.assertTrue(meta["ok"], log)
            book_dir = out / "Book One"
            self.assertEqual((book_dir / "001.jpg").read_bytes(), b"cover")
            self.assertEqual((book_dir / "002.png").read_bytes(), b"page2")
            self.assertEqual((book_dir / "003.jpg").read_bytes(), b"page1")
            report = json.loads((book_dir / "extract_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["mode"], "reading_order")
            self.assertEqual(report["found_images"], 3)
            self.assertEqual(report["extracted"], 3)

    def test_dry_run_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub = root / "book.epub"
            out = root / "out"
            _write_test_epub(epub)

            _, log, meta = handle(
                {
                    "epub_input": str(epub),
                    "output_dir": str(out),
                    "dry_run": "on",
                    "use_reading_order": "on",
                    "extract_cover": "on",
                },
                {},
            )

            self.assertTrue(meta["ok"], log)
            self.assertIn("Dry run finished", log)
            self.assertFalse(out.exists())

    def test_cover_can_be_removed_when_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub = root / "book.epub"
            out = root / "out"
            _write_test_epub(epub)

            _, log, meta = handle(
                {
                    "epub_input": str(epub),
                    "output_dir": str(out),
                    "use_reading_order": "on",
                    "extract_cover": "off",
                    "create_report": "off",
                },
                {},
            )

            self.assertTrue(meta["ok"], log)
            book_dir = out / "book"
            self.assertEqual((book_dir / "001.png").read_bytes(), b"page2")
            self.assertEqual((book_dir / "002.jpg").read_bytes(), b"page1")
            self.assertFalse((book_dir / "003.jpg").exists())

    def test_rerun_preserves_images_and_reports_and_preview_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub, out = root / "book.epub", root / "out"
            _write_test_epub(epub)
            form = {"epub_input": str(epub), "output_dir": str(out)}
            self.assertTrue(handle(form, {})[2]["ok"])
            report = out / "book" / "extract_report.json"
            before = report.read_bytes()
            _, _, preview = handle({**form, "dry_run": "on"}, {})
            info = preview["artifacts"]["epub"]
            self.assertEqual(preview["counts"]["conflicts"], 4)
            self.assertEqual(info["books"][0]["examples"], ["001_1.jpg", "002_1.png", "003_1.jpg"])
            self.assertEqual(info["books"][0]["report_name"], "extract_report_1.json")
            self.assertEqual(len(list((out / "book").iterdir())), 4)
            self.assertTrue(handle(form, {})[2]["ok"])
            self.assertEqual(report.read_bytes(), before)
            self.assertEqual((out / "book" / "001_1.jpg").read_bytes(), b"cover")
            self.assertTrue((out / "book" / "extract_report_1.json").is_file())

    def test_workspace_overwrite_requires_fresh_review_and_preserves_changed_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub, out = root / "book.epub", root / "out"
            _write_test_epub(epub)
            form = {"epub_input": str(epub), "output_dir": str(out), "create_report": "off"}
            self.assertTrue(handle(form, {})[2]["ok"])
            target = out / "book" / "001.jpg"
            target.write_bytes(b"old")
            risky = {**form, "overwrite": "on", "epub_workspace": "1"}
            self.assertFalse(handle(risky, {})[2]["ok"])
            preview = handle({**risky, "dry_run": "on"}, {})[2]["artifacts"]["epub"]
            self.assertEqual(preview["replacements"], 3)
            target.write_bytes(b"changed since preview")
            stale = handle({**risky, "epub_plan_token": preview["token"]}, {})[2]
            self.assertFalse(stale["ok"])
            self.assertEqual(target.read_bytes(), b"changed since preview")
            fresh = handle({**risky, "dry_run": "on"}, {})[2]["artifacts"]["epub"]
            self.assertTrue(handle({**risky, "epub_plan_token": fresh["token"]}, {})[2]["ok"])
            self.assertEqual(target.read_bytes(), b"cover")

    def test_failed_replacement_keeps_existing_file_and_removes_partial_new_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub, out = root / "book.epub", root / "out"
            _write_test_epub(epub)
            book_dir = out / "book"
            book_dir.mkdir(parents=True)
            target = book_dir / "001.jpg"
            target.write_bytes(b"original")
            form = {"epub_input": str(epub), "output_dir": str(out),
                    "overwrite": "on", "create_report": "off"}

            def broken_copy(src, dst, length):
                dst.write(b"partial")
                raise OSError("simulated write failure")

            with patch("services.epub_extractor.shutil.copyfileobj", side_effect=broken_copy):
                _, _, meta = handle(form, {})
            self.assertFalse(meta["ok"])
            self.assertEqual(target.read_bytes(), b"original")
            self.assertEqual(list(book_dir.iterdir()), [target])
            self.assertEqual(meta["artifacts"]["epub"]["failed_images"], 3)

    def test_corrupt_epub_is_partial_failure_and_valid_book_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "broken.epub").write_bytes(b"not a zip")
            _write_test_epub(root / "valid.epub")
            out = root / "out"
            _, _, meta = handle({"epub_input": str(root), "output_dir": str(out)}, {})
            self.assertFalse(meta["ok"])
            self.assertEqual(meta["state"], "partial")
            self.assertEqual(meta["counts"]["created"], 3)
            self.assertEqual(meta["artifacts"]["epub"]["book_count"], 2)
            self.assertFalse((out / "broken").exists())

    def test_archive_fallback_is_a_warning_and_original_filenames_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub = root / "fallback.epub"
            with zipfile.ZipFile(epub, "w") as zf:
                zf.writestr("Images/page.png", b"image")
            out = root / "out"
            _, _, meta = handle({"epub_input": str(epub), "output_dir": str(out),
                                 "rename_mode": "original"}, {})
            self.assertTrue(meta["ok"])
            self.assertEqual(meta["counts"]["warnings"], 1)
            self.assertEqual(meta["state"], "completed_with_warnings")
            self.assertEqual((out / "fallback" / "page.png").read_bytes(), b"image")

    def test_duplicate_book_folders_are_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b"):
                (root / name).mkdir()
                _write_test_epub(root / name / "book.epub")
            out = root / "out"
            _, _, meta = handle({"epub_input": str(root), "output_dir": str(out),
                                 "recursive": "on"}, {})
            self.assertFalse(meta["ok"])
            self.assertIn("same output folder", meta["error"])
            self.assertFalse(out.exists())

    def test_allowed_root_policy_is_enforced_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub, out = root / "book.epub", root / "out"
            _write_test_epub(epub)
            _, _, meta = handle({"epub_input": str(epub), "output_dir": str(out)},
                                {"epub_allowed_path": lambda p: p == epub.resolve()})
            self.assertFalse(meta["ok"])
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
