import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from services import group_renamer, merge_groups_tool


class AssemblyWorkspaceTests(unittest.TestCase):
    def test_rename_preview_collision_and_stale_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"cover.png").write_bytes(b"original")
            (root/"cover.txt").write_text("caption")
            out=root/"_renamed"
            out.mkdir()
            (out/"001.jpg").write_bytes(b"existing")
            form={"rn_root":str(root),"rn_include_txt":"on","assembly_ui":"1"}
            p=group_renamer.preview(form)
            self.assertEqual(p["count"],1)
            self.assertEqual(p["rows"][0]["output"],"001-1.png")
            self.assertFalse((out/"001-1.png").exists())
            form["assembly_token"]=p["token"]
            (root/"another.png").write_bytes(b"new")
            self.assertFalse(group_renamer.handle(form,{})[2]["ok"])
            form["assembly_token"]=group_renamer.preview(form)["token"]
            self.assertTrue(group_renamer.handle(form,{})[2]["ok"])
            self.assertEqual((out/"001.jpg").read_bytes(),b"existing")

    def test_rename_move_keeps_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"a.png").write_bytes(b"pixels")
            (root/"a.txt").write_text("tag")
            form={"rn_root":str(root),"rn_move_instead":"on","rn_include_txt":"on","assembly_ui":"1"}
            form["assembly_token"]=group_renamer.preview(form)["token"]
            self.assertTrue(group_renamer.handle(form,{})[2]["ok"])
            self.assertFalse((root/"a.png").exists())
            self.assertEqual((root/"_renamed"/"001.txt").read_text(),"tag")

    def test_stitch_preview_geometry_and_safe_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i in (1,2):
                with Image.new("RGB",(20,10),"red") as image:
                    image.save(root/f"001_{i}.png")
            form={"merge_folder":str(root),"assembly_ui":"1"}
            p=merge_groups_tool.preview(form)
            self.assertEqual(p["dimensions"],"20 × 20 px")
            self.assertTrue(p["image"].startswith("data:image/png;base64,"))
            self.assertFalse((root/"combined").exists())
            form["assembly_token"]=p["token"]
            self.assertTrue(merge_groups_tool.handle(form,{})[2]["ok"])
            with Image.open(root/"combined"/"001.png") as output:
                self.assertEqual(output.size,(20,20))
            self.assertEqual(merge_groups_tool.preview(form)["count"],0)
            self.assertTrue((root/"001_1.png").exists())

    def test_failed_stitch_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with Image.new("RGB",(20,10),"red") as image:
                image.save(root/"001_1.png")
            out=root/"combined"
            out.mkdir()
            target=out/"001.png"
            target.write_bytes(b"existing")
            form={"merge_folder":str(root),"merge_overwrite":"on","assembly_ui":"1"}
            form["assembly_token"]=merge_groups_tool.preview(form)["token"]
            with patch.object(merge_groups_tool,"merge_many",side_effect=OSError("disk full")):
                self.assertFalse(merge_groups_tool.handle(form,{})[2]["ok"])
            self.assertEqual(target.read_bytes(),b"existing")
            self.assertEqual(list(out.iterdir()),[target])

    def test_invalid_output_and_ambiguous_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"a.png").write_bytes(b"a")
            (root/"a.jpg").write_bytes(b"b")
            (root/"a.txt").write_text("caption")
            form={"rn_root":str(root),"rn_include_txt":"on"}
            p=group_renamer.preview(form)
            self.assertEqual(p["ambiguous"],2)
            self.assertEqual(p["count"],0)
            with self.assertRaises(ValueError):
                group_renamer.preview({**form,"rn_out":str(root)})


if __name__ == "__main__":
    unittest.main()
