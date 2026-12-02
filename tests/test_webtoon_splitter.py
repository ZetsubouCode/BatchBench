import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from services import webtoon_splitter


class WebtoonSplitterOrderingTests(unittest.TestCase):
    def test_name_order_can_descend_naturally(self):
        paths = [Path("1.png"), Path("10.png"), Path("2.png")]

        ordered = webtoon_splitter._sort_paths(paths, "name", "desc")

        self.assertEqual([p.name for p in ordered], ["10.png", "2.png", "1.png"])

    def test_created_order_can_descend(self):
        paths = [Path("old.png"), Path("new.png"), Path("middle.png")]
        timestamps = {"old.png": 1.0, "middle.png": 2.0, "new.png": 3.0}

        with patch("services.webtoon_splitter._created_ts", side_effect=lambda p: timestamps[p.name]):
            ordered = webtoon_splitter._sort_paths(paths, "ctime", "desc")

        self.assertEqual([p.name for p in ordered], ["new.png", "middle.png", "old.png"])

    def test_handle_passes_selected_sort_order_to_merge(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("1.png", "10.png", "2.png"):
                (root / name).write_bytes(b"placeholder")

            seen = []

            def fake_merge_many(images, *_args):
                seen.append([p.name for p in images])
                return Image.new("RGB", (8, 8), "white")

            with patch("services.webtoon_splitter.merge_many", side_effect=fake_merge_many):
                _tab, log, meta = webtoon_splitter.handle(
                    {
                        "wt_folder": str(root),
                        "wt_exts": ".png",
                        "wt_sort_by": "name",
                        "wt_sort_dir": "desc",
                        "wt_dry_run": "on",
                    },
                    {},
                )

        self.assertTrue(meta.get("ok"), msg=log)
        self.assertIn("Order: name desc", log)
        self.assertEqual(seen, [["10.png", "2.png", "1.png"]])


class WebtoonSplitterStripeColorTests(unittest.TestCase):
    def test_parse_stripe_colors_accepts_multiple_hex_formats(self):
        colors, invalid = webtoon_splitter._parse_stripe_colors("#fff, 000000; #336699 nope")

        self.assertEqual(colors, [(255, 255, 255), (0, 0, 0), (51, 102, 153)])
        self.assertEqual(invalid, ["nope"])

    def test_find_stripes_can_match_white_and_black_rows(self):
        img = Image.new("RGB", (10, 20), "#336699")
        for y in range(2, 5):
            for x in range(10):
                img.putpixel((x, y), (255, 255, 255))
        for y in range(10, 13):
            for x in range(10):
                img.putpixel((x, y), (0, 0, 0))

        stripes = webtoon_splitter._find_stripes(
            img,
            threshold=245,
            min_height=2,
            ratio=1.0,
            max_gap=0,
            stripe_colors=[(255, 255, 255), (0, 0, 0)],
        )

        self.assertEqual(stripes, [(2, 4), (10, 12)])

    def test_empty_stripe_colors_falls_back_to_white(self):
        colors, invalid = webtoon_splitter._parse_stripe_colors("")

        self.assertEqual(colors, [(255, 255, 255)])
        self.assertEqual(invalid, [])


class WebtoonWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "chapter"
        self.root.mkdir()
        with Image.new("RGB", (20, 310), "#336699") as image:
            image.paste("white", (0, 150, 20, 160))
            image.save(self.root / "1.png")
        self.form = {"wt_folder": str(self.root), "wt_min_stripe": 8, "wt_min_panel": 100}
        self.source_bytes = (self.root / "1.png").read_bytes()

    def test_preview_is_read_only_and_matches_actual_split(self):
        inspection = webtoon_splitter.inspect_source(self.form)
        self.assertEqual(inspection["pages"], 1)
        self.assertEqual(inspection["chapters"][0]["output"], str(self.root / "_panels"))
        preview = webtoon_splitter.preview_chapter(self.form)
        self.assertEqual(preview["stripes"], [(150, 159)])
        self.assertEqual(preview["segments"], [(0, 150), (160, 310)])
        self.assertFalse((self.root / "_panels").exists())
        _, log, meta = webtoon_splitter.handle(self.form, {})
        self.assertTrue(meta["ok"], log)
        self.assertEqual(meta["counts"]["created"], 2)
        self.assertEqual((self.root / "1.png").read_bytes(), self.source_bytes)
        with Image.open(self.root / "_panels" / "chapter_001.png") as panel:
            self.assertEqual(panel.size, (20, 150))
        # Generated directories are not included on a second run.
        self.assertEqual(webtoon_splitter.inspect_source(self.form)["pages"], 1)
        again = webtoon_splitter.preview_chapter(self.form)
        self.assertEqual(again["conflicts"], 2)
        _, log, meta = webtoon_splitter.handle({**self.form, "wt_overwrite": "0"}, {})
        self.assertTrue(meta["ok"], log)
        self.assertEqual(meta["counts"]["skipped"], 2)

    def test_custom_output_excluded_and_short_segments_reported(self):
        output = self.root / "results"
        form = {**self.form, "wt_out_dir": str(output), "wt_min_panel": 151}
        preview = webtoon_splitter.preview_chapter(form)
        self.assertEqual(preview["discarded_count"], 2)
        self.assertEqual(preview["panel_count"], 0)
        self.assertFalse(output.exists())
        form["wt_min_panel"] = 100
        _, log, meta = webtoon_splitter.handle(form, {})
        self.assertTrue(meta["ok"], log)
        self.assertTrue((output / "chapter" / "chapter_001.png").exists())
        self.assertEqual(webtoon_splitter.inspect_source(form)["pages"], 1)

    def test_invalid_color_and_overlapping_output_are_rejected(self):
        with self.assertRaises(ValueError):
            webtoon_splitter.preview_chapter({**self.form, "wt_stripe_colors": "invalid"})
        _, _, meta = webtoon_splitter.handle({**self.form, "wt_out_dir": str(self.root), "wt_overwrite": True}, {})
        self.assertFalse(meta["ok"])
        self.assertEqual((self.root / "1.png").read_bytes(), self.source_bytes)

    def test_dry_run_reports_corrupt_source_failure_without_writes(self):
        (self.root / "bad.png").write_bytes(b"not a valid image")
        _, _, meta = webtoon_splitter.handle({**self.form, "wt_dry_run": True}, {})
        self.assertFalse(meta["ok"])
        self.assertGreater(meta["counts"]["errors"], 0)
        self.assertFalse((self.root / "_panels").exists())

    def test_preview_rejects_unknown_chapter_and_restricted_path(self):
        with self.assertRaises(ValueError):
            webtoon_splitter.preview_chapter({**self.form, "wt_chapter": "../outside"})
        with self.assertRaises(ValueError):
            webtoon_splitter.inspect_source(self.form, lambda path: False)

    def test_explicit_overwrite_and_false_boolean_flags(self):
        _, _, meta = webtoon_splitter.handle(self.form, {})
        self.assertTrue(meta["ok"])
        panel = self.root / "_panels" / "chapter_001.png"
        panel.write_bytes(b"existing")
        _, _, meta = webtoon_splitter.handle({**self.form, "wt_overwrite": False, "wt_dry_run": False}, {})
        self.assertTrue(meta["ok"])
        self.assertEqual(panel.read_bytes(), b"existing")
        _, _, meta = webtoon_splitter.handle({**self.form, "wt_overwrite": True}, {})
        self.assertTrue(meta["ok"])
        with Image.open(panel) as result:
            self.assertEqual(result.size, (20, 150))


if __name__ == "__main__":
    unittest.main()
