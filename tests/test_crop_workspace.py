"""Temporary image/caption fixtures; no real dataset writes."""
from pathlib import Path
import hashlib
import pytest
from PIL import Image, ImageDraw
from services import crop_workspace as cw, crop_geometry as geo, crop_recovery as rec
from services import image_culling as ic, duplicate_finder as df, dataset_health as health


@pytest.fixture
def root(tmp_path,monkeypatch):
    p=tmp_path/"dataset"
    p.mkdir()
    monkeypatch.setattr(cw,"user_path",lambda *parts:tmp_path/"appdata"/"/".join(parts))
    monkeypatch.setattr(ic,"user_path",lambda *parts:tmp_path/"appdata"/"/".join(parts))
    for module in (cw,ic,df,health):
        monkeypatch.setattr(module,"JOB",None)
    cw.PREVIEWS.clear()
    return p


def sample(root,name="a.png"):
    with Image.new("RGBA",(80,60),(0,0,0,0)) as im:
        ImageDraw.Draw(im).rectangle((10,10,59,49),fill=(20,40,200,255))
        im.save(root/name)
    return root/name


def draft(box=None,rotation=0,policy="copy"):
    return dict(regions=[box or [10,10,60,50]],rotation=rotation,caption_policy=policy)


def start(root,**kwargs):
    return cw.start(root,kwargs)


def test_crop_pixels_and_caption_preserved(root):
    src=sample(root)
    before=src.read_bytes()
    caption=b"tag_1, tag_2\r\n"
    (root/"a.TXT").write_bytes(caption)
    d=start(root)
    out=cw.action(d["id"],"a.png","save",draft())
    dest=Path(out["record"]["outputs"][0])
    with Image.open(dest) as im,Image.open(src) as original:
        assert im.size==(50,40)
        assert im.tobytes()==original.crop((10,10,60,50)).tobytes()
    assert dest.with_suffix(".TXT").read_bytes()==caption
    assert src.read_bytes()==before
    assert out["record"]["caption_review"]


def test_rotation_pixel_coordinates(root):
    src=sample(root)
    d=start(root)
    out=cw.action(d["id"],"a.png","save",draft([5,10,30,50],90))
    with Image.open(out["record"]["outputs"][0]) as im, Image.open(src) as original:
        assert im.tobytes()==original.transpose(Image.Transpose.ROTATE_270).crop((5,10,30,50)).tobytes()


def test_exif_orientation(root):
    p=root/"oriented.jpg"
    with Image.new("RGB",(60,80),"blue") as im:
        exif=im.getexif()
        exif[274]=6
        im.save(p,exif=exif)
    d=start(root)
    m=cw.meta(d["id"],p.name)
    assert (m["width"],m["height"])==(80,60)
    out=cw.action(d["id"],p.name,"save",draft([0,0,40,60]))
    with Image.open(out["record"]["outputs"][0]) as im:
        assert im.size==(40,60)
        assert im.getexif().get(274,1)==1


def test_invalid_geometry(root):
    sample(root)
    d=start(root)
    for box in ([0,0,0,20],[-1,0,10,10],[0,0,81,60],[0.5,0,10,10]):
        with pytest.raises(ValueError):
            cw.draft(d["id"],"a.png",draft(box))
    assert not (root.parent/"dataset_cropped").exists()


def test_draft_resume_and_source_change(root):
    sample(root)
    d=start(root)
    cw.draft(d["id"],"a.png",draft())
    d=start(root)
    assert d["records"][0]["draft"]==draft()
    with Image.new("RGB",(90,60),"red") as im:
        im.save(root/"a.png")
    d=start(root)
    assert d["records"][0]["state"]=="changed"
    assert d["records"][0]["draft"] is None


def test_multi_crop_explicit_policy(root):
    sample(root)
    (root/"a.txt").write_text("tag",encoding="utf-8")
    d=start(root)
    value=dict(rotation=0,regions=[[0,0,20,20],[20,20,40,40]],caption_policy="")
    cw.draft(d["id"],"a.png",value)
    with pytest.raises(ValueError):
        cw.action(d["id"],"a.png","save",value)
    value["caption_policy"]="empty"
    out=cw.action(d["id"],"a.png","save",value)
    paths=[Path(p) for p in out["record"]["outputs"]]
    assert [p.name for p in paths]==["a_crop01.png","a_crop02.png"]
    assert all(p.with_suffix(".txt").read_bytes()==b"" for p in paths)


def test_replace_and_restore(root):
    src=sample(root)
    before=src.read_bytes()
    (root/"a.txt").write_bytes(b"tag")
    d=start(root,mode="replace")
    out=cw.action(d["id"],"a.png","save",draft())
    assert src.read_bytes()!=before
    assert (root/"a.txt").read_bytes()==b"tag"
    restored=cw.restore(root,out["record"]["operation"])
    assert src.read_bytes()==before
    assert restored["session"]["records"][0]["state"]=="pending"


def test_restore_refuses_newer_edit(root):
    src=sample(root)
    d=start(root,mode="replace")
    out=cw.action(d["id"],"a.png","save",draft())
    src.write_bytes(b"newer data")
    with pytest.raises(ValueError):
        cw.restore(root,out["record"]["operation"])
    assert src.read_bytes()==b"newer data"


def test_keep_original_is_byte_exact(root):
    src=sample(root)
    d=start(root,format="png")
    out=cw.action(d["id"],"a.png","keep")
    assert Path(out["record"]["outputs"][0]).read_bytes()==src.read_bytes()
    assert out["record"]["state"]=="unchanged"


def test_output_collision_preserves_existing(root):
    src=sample(root)
    dest=root.parent/"dataset_cropped"
    d=start(root)
    dest.mkdir()
    (dest/"A.TXT").write_bytes(b"other")
    with pytest.raises(FileExistsError):
        cw.action(d["id"],"a.png","save",draft())
    assert (dest/"A.TXT").read_bytes()==b"other"
    assert src.exists()


def test_caption_edit_guard(root):
    sample(root)
    (root/"a.txt").write_text("old",encoding="utf-8")
    d=start(root)
    (root/"a.txt").write_text("new tags",encoding="utf-8")
    with pytest.raises(ValueError):
        cw.action(d["id"],"a.png","save",draft())
    assert (root/"a.txt").read_text()=="new tags"


def test_marked_queue_and_keep_integration(root):
    sample(root)
    sample(root,"b.png")
    review=ic.start(root,ic.config({}))
    ic.decide(review["id"],["a.png"],{"state":"keep","crop":True})
    d=start(root,scope="marked",mode="replace")
    assert [r["path"] for r in d["records"]]==["a.png"]
    cw.action(d["id"],"a.png","save",draft())
    assert ic.crop_candidates(root)==[]
    saved=ic.load_session(root)["decisions"]["a.png"]
    assert saved["state"]=="keep" and not saved["crop"]


def test_include_remaining(root):
    sample(root)
    sample(root,"b.png")
    review=ic.start(root,ic.config({}))
    ic.decide(review["id"],["a.png"],{"state":"keep","crop":True})
    d=start(root,scope="marked")
    cw.action(d["id"],"a.png","save",draft())
    d=cw.include_remaining(d["id"])
    assert d["total"]==2 and d["completed"]==1
    assert ic.crop_candidates(root)==["a.png"]


def test_withdraw_separate_outputs(root):
    src=sample(root)
    d=start(root)
    out=cw.action(d["id"],"a.png","save",draft())
    dest=Path(out["record"]["outputs"][0])
    cw.restore(root,out["record"]["operation"])
    assert not dest.exists() and src.exists()
    assert cw.current()["records"][0]["state"]=="pending"


def test_animated_and_oversized(root,monkeypatch):
    p=root/"a.gif"
    with Image.new("RGB",(40,40),"red") as a, Image.new("RGB",(40,40),"blue") as b:
        a.save(p,save_all=True,append_images=[b])
    sample(root,"b.png")
    monkeypatch.setattr(geo.fs,"MAX_PIXELS",100)
    d=start(root)
    assert not cw.meta(d["id"],"a.gif")["editable"]
    assert not cw.meta(d["id"],"b.png")["editable"]
    out=cw.action(d["id"],"a.gif","keep")
    assert Path(out["record"]["outputs"][0]).read_bytes()==p.read_bytes()


def test_border_hint_does_not_mutate(root):
    with Image.new("RGB",(100,100),"white") as im:
        ImageDraw.Draw(im).rectangle((10,10,89,89),fill="blue")
        box=geo.border_suggestion(im)
        assert box is not None and box[0]>0 and box[2]<100
        assert im.size==(100,100)


def test_protected_output_and_replace_png(root):
    with pytest.raises(ValueError):
        start(root,output=str(root/"output"))
    with pytest.raises(ValueError):
        start(root,mode="replace",format="png")
    with pytest.raises(ValueError):
        start(root,output=str(root.parent/"database"))


def test_partial_publish_failure_original_intact(root,monkeypatch):
    src=sample(root)
    before=src.read_bytes()
    d=start(root,mode="replace")
    orig=rec.os.replace
    def fail(src_path,dest):
        if Path(dest)==src:
            raise OSError("locked image fixture")
        return orig(src_path,dest)
    monkeypatch.setattr(rec.os,"replace",fail)
    with pytest.raises(OSError):
        cw.action(d["id"],"a.png","save",draft())
    assert src.read_bytes()==before
    assert rec.history(root)[0]["state"]=="partial"


def test_nonempty_new_output_requires_explicit_new_folder(root):
    sample(root)
    dest=root.parent/"dataset_cropped"
    dest.mkdir()
    (dest/"existing.txt").write_text("other",encoding="utf-8")
    with pytest.raises(ValueError,match="empty output"):
        start(root)
    assert (dest/"existing.txt").read_text()=="other"
