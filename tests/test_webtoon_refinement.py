"""Generated fixtures for BB-05; no real datasets."""
import time
from pathlib import Path
from io import BytesIO
import pytest
from PIL import Image, ImageDraw
from services import webtoon_refinement as r, webtoon_splitter as wt
from services.webtoon_virtual import Chapter
from utils.merge_groups_core import merge_many

@pytest.fixture
def root(tmp_path,monkeypatch):
    folder=tmp_path/"chapter"
    folder.mkdir()
    monkeypatch.setattr(r,"user_path",lambda *p:tmp_path/"state"/"/".join(p))
    monkeypatch.setattr(r,"SESSION",None)
    monkeypatch.setattr(r,"TASK",None)
    r.PREVIEWS.clear()
    for i in range(2):
        with Image.new("RGB",(40,100),"blue" if i==0 else "red") as im:
            im.paste("white",(0,90 if i==0 else 0,40,100 if i==0 else 10))
            im.save(folder/f"{i+1}.png")
    return folder

def form(root,**kw):
    return dict(wt_folder=str(root),wt_min_stripe=12,wt_min_panel=30,**kw)

def wait(id):
    for _ in range(1000):
        s=r.status(id)
        if s["task"]["state"]!="running":
            assert s["task"]["state"]=="complete",s["task"]
            return s["session"]
        time.sleep(.01)
    pytest.fail("Worker timed out")

def analyzed(root,**kw):
    s=r.open_session(form(root,**kw),lambda p:True)
    r.analyze(s["id"],".",lambda p:True)
    return wait(s["id"])

@pytest.mark.parametrize("resize",["none","match-width"])
def test_virtual_matches_legacy(root,resize):
    with Image.new("RGB",(30,60),"purple") as im:
        im.save(root/"3.png")
    paths=sorted(root.glob("*.png"))
    opts=wt._options(form(root,wt_resize=resize))
    c=Chapter(paths,resize)
    with merge_many(paths,"v","center",0,"#FFFFFF",resize) as legacy:
        assert (c.width,c.height)==legacy.size
        assert wt._analyze(c,opts)==wt._analyze(legacy,opts)
        box=(3,80,c.width-3,120)
        with c.crop(box) as actual,legacy.crop(box) as expected:
            assert actual.tobytes()==expected.tobytes()

def test_separator_crosses_seam(root):
    s=analyzed(root)
    c=s["chapters"]["."]
    assert c["stripes"]==[[90,109]]
    assert [p["box"] for p in c["panels"]]==[[0,0,40,90],[0,110,40,200]]
    assert not (root/"_panels").exists()

def test_merge_reconstructs_gutter_and_export(root):
    before={p.name:p.read_bytes() for p in root.glob("*.png")}
    (root/"1.txt").write_text("source caption")
    s=analyzed(root);id=s["id"]
    panel=dict(id="merged",box=[0,0,40,200],include=True,reviewed=True,short=False)
    r.save(id,".",[panel],"merged",True)
    plan=r.plan(id,["."],lambda p:True)
    r.export(id,["."],plan["token"],lambda p:True)
    result=wait(id)
    output=Path(result["chapters"]["."]["exports"][-1]["destination"])
    with Image.open(output/"chapter_001.png") as im:
        assert im.size==(40,200)
        assert im.getpixel((5,95))==(255,255,255)
    assert not list(output.glob("*.txt"))
    assert (root/"1.txt").read_text()=="source caption"
    assert {p.name:p.read_bytes() for p in root.glob("*.png")}==before

def test_short_segment_restore_and_exclusion(root):
    s=analyzed(root,wt_resize="none")
    id=s["id"];c=s["chapters"]["."]
    first,second=c["panels"]
    first.update(include=False,reviewed=True)
    second.update(include=True,reviewed=True)
    r.save(id,".",[first,second],second["id"],True)
    plan=r.plan(id,["."],lambda p:True)
    assert plan["chapters"][0]["included"]==1
    r.export(id,["."],plan["token"],lambda p:True)
    result=wait(id);dest=Path(result["chapters"]["."]["exports"][-1]["destination"])
    assert [p.name for p in dest.glob("*.png")]==["chapter_001.png"]

def test_draft_survives_resume(root):
    s=analyzed(root);c=s["chapters"]["."];c["panels"][0]["box"][3]=85
    r.save(s["id"],".",c["panels"],c["panels"][1]["id"])
    again=r.open_session(form(root),lambda p:True)
    assert again["chapters"]["."]["panels"][0]["box"][3]==85
    assert again["chapters"]["."]["selected"]==c["panels"][1]["id"]

def test_overlap_rejected(root):
    s=analyzed(root);c=s["chapters"]["."];c["panels"][0]["box"][3]=120
    with pytest.raises(ValueError): r.save(s["id"],".",c["panels"],None)

def test_unapproved_cannot_export(root):
    s=analyzed(root)
    with pytest.raises(ValueError): r.plan(s["id"],["."],lambda p:True)

def test_new_page_invalidates_plan(root):
    s=analyzed(root);c=s["chapters"]["."]
    r.save(s["id"],".",c["panels"],None,True)
    with Image.new("RGB",(40,40),"green") as im: im.save(root/"3.png")
    with pytest.raises(ValueError): r.plan(s["id"],["."],lambda p:True)

def test_changed_source_marks_stale_on_resume(root):
    s=analyzed(root)
    with Image.new("RGB",(40,120),"green") as im: im.save(root/"1.png")
    again=r.open_session(form(root),lambda p:True)
    assert again["chapters"]["."]["state"]=="stale"

def test_revision_preserves_captioned_outputs(root):
    output=root/"_panels";output.mkdir()
    (output/"chapter_001.png").write_bytes(b"previous output")
    (output/"chapter_001.txt").write_text("caption")
    s=analyzed(root);c=s["chapters"]["."];id=s["id"]
    r.save(id,".",c["panels"],None,True)
    plan=r.plan(id,["."],lambda p:True)
    r.export(id,["."],plan["token"],lambda p:True)
    result=wait(id)
    assert Path(result["chapters"]["."]["exports"][-1]["destination"]).name=="_panels_v002"
    assert (output/"chapter_001.png").read_bytes()==b"previous output"
    assert (output/"chapter_001.txt").read_text()=="caption"
    assert wt.inspect_source(form(root))["pages"]==2

def test_preview_is_bounded(root):
    s=analyzed(root)
    with Image.open(r.image(s["id"],".",[0,0,40,200],160,lambda p:True)) as im:
        assert max(im.size)<=160
    assert not (root/"_panels").exists()

def test_legacy_overwrite_protects_caption(root):
    out=root/"_panels";out.mkdir()
    (out/"chapter_001.png").write_bytes(b"previous")
    (out/"chapter_001.TXT").write_text("caption")
    _,_,meta=wt.handle(form(root,wt_overwrite=True),{})
    assert meta["ok"]
    assert (out/"chapter_001.png").read_bytes()==b"previous"


def test_short_segments_remain_available(root):
    with Image.new("RGB",(40,40),"purple") as im:
        im.paste("white",(0,10,40,25))
        im.save(root/"3.png")
    s=analyzed(root)
    c=s["chapters"]["."]
    short=[p for p in c["panels"] if p["short"]]
    assert short and all(not p["include"] for p in short)
    short[0]["include"]=True
    value=r.save(s["id"],".",c["panels"],short[0]["id"],True)
    assert any(p["short"] and p["include"] for p in value["chapters"]["."]["panels"])
