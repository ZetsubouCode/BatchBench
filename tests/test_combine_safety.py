import tempfile
import unittest
from pathlib import Path

from services import combine_datasets


class CombineDatasetSafetyTests(unittest.TestCase):
    def _make_pair(self, root: Path, stem: str):
        (root / f"{stem}.png").write_bytes(b"img")
        (root / f"{stem}.txt").write_text("tag\n", encoding="utf-8")

    def test_requires_output_folder(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            b = Path(td) / "b"
            a.mkdir(parents=True, exist_ok=True)
            b.mkdir(parents=True, exist_ok=True)
            self._make_pair(a, "one")
            self._make_pair(b, "two")

            _, _, meta = combine_datasets.handle(
                {
                    "source_folders": f"{a}\n{b}",
                    "out_dir": "",
                    "exts_combine": ".png",
                },
                {},
            )

            self.assertFalse(meta.get("ok"), msg=meta)
            self.assertIn("Output folder is required", meta.get("error", ""))

    def test_move_requires_current_preview_and_preserves_pairs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); a = root / 'a'; b = root / 'b'; out = root / 'out'
            a.mkdir(); b.mkdir(); out.mkdir()
            self._make_pair(a, 'same'); self._make_pair(b, 'same')
            form = {'source_folders': f'{a}\n{b}', 'out_dir': str(out),
                    'exts_combine': '.png', 'move_instead': '1'}
            _, _, denied = combine_datasets.handle(form, {})
            self.assertFalse(denied['ok'])
            self.assertTrue((a / 'same.png').exists())
            preview = combine_datasets.preview_move(form)
            self.assertTrue(preview['ok'])
            self.assertEqual(preview['pairs'], 2)
            (a / 'same.txt').write_text('changed externally', encoding='utf-8')
            _, _, stale = combine_datasets.handle({**form, 'move_plan_token': preview['plan_token']}, {})
            self.assertFalse(stale['ok'])
            self.assertTrue((a / 'same.png').exists())
            fresh = combine_datasets.preview_move(form)
            _, _, applied = combine_datasets.handle({**form, 'move_plan_token': fresh['plan_token']}, {})
            self.assertTrue(applied['ok'], applied)
            self.assertFalse((a / 'same.png').exists())
            self.assertFalse((a / 'same.txt').exists())
            self.assertEqual(len(list(out.glob('*.png'))), 2)
            self.assertEqual(len(list(out.glob('*.txt'))), 2)

    def test_copy_preview_is_read_only_and_base_uses_largest_set(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); a = root / 'a'; b = root / 'b'; out = root / 'out'
            a.mkdir(); b.mkdir()
            self._make_pair(a, 'one')
            self._make_pair(b, 'one'); self._make_pair(b, 'two')
            (a / 'missing.png').write_bytes(b'img')
            form = {'source_folders': f'{a}\n{b}', 'out_dir': str(out), 'exts_combine': '.png'}
            preview = combine_datasets.preview(form)
            self.assertTrue(preview['ok'], preview)
            self.assertEqual(preview['base_index'], 1)
            self.assertEqual(preview['source_details'][0]['suffix'], '_B')
            self.assertEqual(preview['pairs'], 3)
            self.assertEqual(preview['missing_sidecars_skipped'], 1)
            self.assertNotIn('plan_token', preview)
            self.assertFalse(out.exists())
            _, _, result = combine_datasets.handle(form, {})
            self.assertTrue(result['ok'], result)
            self.assertEqual(result['counts']['skipped'], 1)
            self.assertTrue((a / 'one.png').exists())
            self.assertTrue((out / 'one_B.txt').exists())
            self.assertTrue((out / 'one.txt').exists())

    def test_conflicting_and_ambiguous_pairs_are_reported(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); a = root / 'a'; b = root / 'b'; out = root / 'out'
            a.mkdir(); b.mkdir(); out.mkdir()
            self._make_pair(a, 'same'); self._make_pair(b, 'same')
            (a / 'ambiguous.png').write_bytes(b'img')
            (a / 'ambiguous.jpg').write_bytes(b'img')
            (a / 'ambiguous.txt').write_text('tag')
            (out / 'SAME.jpg').write_bytes(b'existing')
            form = {'source_folders': f'{a}\n{b}', 'out_dir': str(out)}
            preview = combine_datasets.preview(form)
            self.assertEqual(preview['ambiguous_skipped'], 2)
            self.assertEqual(preview['conflicts'], 1)
            _, _, result = combine_datasets.handle(form, {})
            self.assertTrue(result['ok'], result)
            self.assertEqual(result['counts']['changed'], 2)
            self.assertEqual(result['counts']['skipped'], 2)
            self.assertEqual((out / 'SAME.jpg').read_bytes(), b'existing')
            self.assertTrue((out / 'same_1.txt').exists())

    def test_same_output_and_path_suffix_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); a = root / 'a'; b = root / 'b'
            a.mkdir(); b.mkdir()
            self._make_pair(a, 'one'); self._make_pair(b, 'two')
            form = {'source_folders': f'{a}\n{b}', 'out_dir': str(a)}
            self.assertFalse(combine_datasets.preview(form)['ok'])
            self.assertFalse(combine_datasets.handle(form, {})[2]['ok'])
            form['out_dir'] = str(root / 'out')
            form['suffix_combine'] = '../bad'
            self.assertFalse(combine_datasets.preview(form)['ok'])
            self.assertFalse(combine_datasets.handle(form, {})[2]['ok'])
            self.assertFalse((root / 'out').exists())

    def test_duplicate_resolved_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); a = root / 'a'; b = root / 'b'; out = root / 'out'
            a.mkdir(); b.mkdir()
            form = {'source_folders': f'{a}\n{a / ".." / "a"}\n{b}', 'out_dir': str(out)}
            result = combine_datasets.preview(form)
            self.assertFalse(result['ok'])
            self.assertIn('source_errors', result)
            self.assertFalse(combine_datasets.handle(form, {})[2]['ok'])
            self.assertFalse(out.exists())

    def test_missing_folder_preview_reports_source_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); a = root / 'a'; b = root / 'missing'
            a.mkdir()
            result = combine_datasets.preview({'source_folders': f'{a}\n{b}', 'out_dir': str(root / 'out')})
            self.assertFalse(result['ok'])
            self.assertIn(str(b), result['source_errors'])


if __name__ == "__main__":
    unittest.main()
