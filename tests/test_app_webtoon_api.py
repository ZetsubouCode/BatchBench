import tempfile
import unittest
from pathlib import Path

from PIL import Image
from app import app


class WebtoonWorkspaceApiTests(unittest.TestCase):
    def test_inspect_preview_split_and_invalid_requests(self):
        client = app.test_client()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "chapter"
            root.mkdir()
            with Image.new("RGB", (20, 310), "#336699") as img:
                img.paste("white", (0, 150, 20, 160))
                img.save(root / "1.png")
            body = {"wt_folder": str(root), "wt_min_stripe": 8, "wt_min_panel": 100}
            inspect = client.post("/api/webtoon/inspect", json=body)
            self.assertEqual(inspect.status_code, 200)
            self.assertEqual(inspect.get_json()["pages"], 1)
            preview = client.post("/api/webtoon/preview", json=body)
            self.assertEqual(preview.status_code, 200)
            self.assertEqual(preview.get_json()["panel_count"], 2)
            self.assertFalse((root / "_panels").exists())
            response = client.post("/api/webtoon/split", json=body)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()["result"]["counts"]["created"], 2)
            self.assertEqual(client.post("/api/webtoon/preview", json={**body, "wt_chapter": "../outside"}).status_code, 400)
            self.assertEqual(client.post("/api/webtoon/inspect", json=[]).status_code, 400)
            self.assertEqual(client.post("/api/webtoon/unknown", json=body).status_code, 404)

    def test_workspace_template_controls(self):
        html = app.test_client().get("/?tab=webtoon").get_data(as_text=True)
        for expected in ('id="wt-form"', 'id="wt_folder"', 'id="wt-preview-button"',
                         'id="wt-preview-image"', 'data-wt-preset="standard"', 'webtoon_splitter.js'):
            self.assertIn(expected, html)


if __name__ == "__main__":
    unittest.main()
