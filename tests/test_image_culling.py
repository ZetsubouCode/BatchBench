"""BB-03 generated fixtures; never use a real dataset."""
import shutil
import time

import pytest
from PIL import Image, ImageDraw

from services import image_culling as ic, dataset_health, duplicate_finder, quarantine, culling_quality
from services.image_fingerprints import sha256_file


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root=tmp_path/"working"
    root.mkdir()
    monkeypatch.setattr(ic,"user_path",lambda *p:tmp_path/"appdata"/"/".join(p))
    monkeypatch.setattr(ic,"JOB",None)
    monkeypatch.setattr(ic,"PLAN",None)
    monkeypatch.setattr(dataset_health,"JOB",None)
    monkeypatch.setattr(duplicate_finder,"JOB",None)
    yield root
    if ic.JOB:
        ic.JOB["cancel"].set()


def image(root,name,color="white",size=(96,128)):
    with Image.new("RGB",size,color) as im:
        ImageDraw.Draw(im).rectangle((12,16,48,80),fill="blue")
        im.save(root/name)


def opt(**kwargs):
    return ic.config(kwargs)


def start(root,**kwargs):
    return ic.start(root,opt(**kwargs))


def test_natural_order_quick_review_and_no_writes(dataset):
    for name in ("10.png","2.png","1.png"):
        image(dataset,name)
    before={p.name:sha256_file(p) for p in dataset.iterdir()}
    data=start(dataset)
    assert [r["path"] for r in data["records"]]==["1.png","2.png","10.png"]
    assert data["analysis"]=="off"
    d=ic.decide(data["id"],["1.png"],{"state":"keep","crop":True},"2.png")
    assert d["counts"]["keep"]==1 and d["cursor"]=="2.png"
    assert {p.name:sha256_file(p) for p in dataset.iterdir()}==before
    assert ic.crop_candidates(dataset)==["1.png"]


def test_resume_and_undo_after_restart(dataset):
    image(dataset,"a.png")
    image(dataset,"b.png")
    d=start(dataset)
    ic.decide(d["id"],["a.png"],{"state":"reject","reason":"wrong_character"},"b.png")
    d=start(dataset)
    assert d["cursor"]=="b.png" and d["counts"]["reject"]==1
    u=ic.undo(d["id"])
    assert u["cursor"]=="a.png" and u["counts"]["unreviewed"]==2


def test_changed_and_new_images_reenter_review(dataset):
    image(dataset,"a.png")
    image(dataset,"b.png")
    d=start(dataset)
    ic.decide(d["id"],["a.png","b.png"],{"state":"keep"})
    image(dataset,"a.png","red")
    image(dataset,"c.png")
    (dataset/"b.png").unlink()
    d=start(dataset)
    assert d["counts"]["unreviewed"]==2 and d["total"]==2
    assert d["warnings"] and not d["can_undo"]


def test_caption_edit_preserves_decision_but_requires_refresh(dataset):
    image(dataset,"a.png")
    image(dataset,"b.png")
    (dataset/"a.TXT").write_text("old",encoding="utf-8")
    d=start(dataset)
    ic.decide(d["id"],["a.png"],{"state":"reject"})
    (dataset/"a.TXT").write_text("new tags",encoding="utf-8")
    with pytest.raises(ValueError):
        ic.plan(d["id"])
    d=start(dataset)
    assert d["counts"]["reject"]==1
    assert ic.plan(d["id"])["captions"]==1


def test_quarantine_restore_and_untouched_maybe(dataset):
    for name in ("a.png","b.png","c.png"):
        image(dataset,name)
    (dataset/"a.TXT").write_text("original tags",encoding="utf-8")
    before=sha256_file(dataset/"a.png")
    d=start(dataset)
    ic.decide(d["id"],["a.png"],{"state":"reject","reason":"composition"})
    ic.decide(d["id"],["b.png"],{"state":"maybe"})
    p=ic.plan(d["id"])
    assert p["images"]==1 and p["captions"]==1 and p["remaining"]==2
    assert (dataset/"a.png").exists()
    result=ic.apply(d["id"],p["token"])
    assert result["results"][0]["state"]=="moved"
    assert not (dataset/"a.png").exists() and not (dataset/"a.TXT").exists()
    assert (dataset/"b.png").exists() and (dataset/"c.png").exists()
    assert result["review"]["counts"]["maybe"]==1
    assert len(quarantine.operations(dataset,"culling"))==1
    assert not quarantine.operations(dataset)
    restored=ic.restore(dataset,result["operation"],["a.png"])
    assert restored["results"][0]["state"]=="restored"
    assert sha256_file(dataset/"a.png")==before
    assert (dataset/"a.TXT").read_text(encoding="utf-8")=="original tags"
    assert restored["review"]["counts"]["unreviewed"]==2


def test_cannot_remove_entire_dataset_or_nonreject(dataset):
    image(dataset,"a.png")
    image(dataset,"b.png")
    d=start(dataset)
    with pytest.raises(ValueError):
        ic.plan(d["id"],["a.png"])
    ic.decide(d["id"],["a.png","b.png"],{"state":"reject"})
    with pytest.raises(ValueError):
        ic.plan(d["id"])


def test_stale_preview_and_path_scope(dataset):
    image(dataset,"a.png")
    image(dataset,"b.png")
    d=start(dataset)
    with pytest.raises(ValueError):
        ic.decide(d["id"],["../outside.png"],{"state":"reject"})
    ic.decide(d["id"],["a.png"],{"state":"reject"})
    p=ic.plan(d["id"])
    image(dataset,"a.png","red")
    with pytest.raises(ValueError):
        ic.apply(d["id"],p["token"])
    assert (dataset/"a.png").exists()


def test_restore_refuses_orphan_caption(dataset):
    image(dataset,"a.png")
    image(dataset,"b.png")
    d=start(dataset)
    ic.decide(d["id"],["a.png"],{"state":"reject"})
    moved=ic.apply(d["id"],ic.plan(d["id"])["token"])
    (dataset/"a.txt").write_text("unrelated",encoding="utf-8")
    out=ic.restore(dataset,moved["operation"])
    assert out["results"][0]["state"]=="restore_failed"
    assert (dataset/"a.txt").read_text(encoding="utf-8")=="unrelated"
    assert not (dataset/"a.png").exists()


def test_legacy_duplicate_category_recovery(dataset):
    image(dataset,"a.png")
    p=dataset/"a.png"
    plan=[dict(image="a.png",state="pending",files=[dict(path=p.name,sha=sha256_file(p),size=p.stat().st_size,state="pending")])]
    out=quarantine.execute(dataset,plan)
    assert quarantine.operations(dataset) and not quarantine.operations(dataset,"culling")
    assert quarantine.restore(dataset,out["operation"])[0]["state"]=="restored"


def test_source_and_staging_excluded(dataset):
    (dataset/"_temp").mkdir()
    (dataset/"database").mkdir()
    image(dataset/"_temp","a.png")
    image(dataset/"database","b.png")
    image(dataset,"c.png")
    d=start(dataset)
    assert [r["path"] for r in d["records"]]==["c.png"]
    with pytest.raises(ValueError):
        start(dataset/"database")


def test_quality_flags_are_not_decisions(dataset):
    with Image.new("RGB",(100,100),"black") as im:
        im.save(dataset/"dark.png")
    d=start(dataset,mode="assisted")
    for _ in range(500):
        status=ic.current(d["id"])
        if status["analysis"]=="complete":
            break
        time.sleep(.01)
    assert status["analysis"]=="complete"
    assert "very_dark" in status["records"][0]["flags"]
    assert status["records"][0]["state"]=="unreviewed"


def test_large_preview_skipped_and_report(dataset,monkeypatch):
    image(dataset,"a.png")
    d=start(dataset)
    monkeypatch.setattr(ic.fs,"MAX_PIXELS",100)
    with pytest.raises(ValueError):
        ic.preview(d["id"],"a.png","main")
    assert "decode_skipped" in ic.details(d["id"],"a.png")["flags"]
    assert "a.png" in ic.report(d["id"],"txt")


def test_session_write_failure_preserves_prior_decision(dataset,monkeypatch):
    image(dataset,"a.png")
    d=start(dataset)
    def fail(*args,**kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(ic.fs,"atomic_bytes",fail)
    with pytest.raises(OSError):
        ic.decide(d["id"],["a.png"],{"state":"keep"})
    assert ic.current(d["id"])["counts"]["unreviewed"]==1


def test_corrupt_session_requires_explicit_reset(dataset):
    image(dataset,"a.png")
    start(dataset)
    p=ic.session_path(dataset)
    p.write_text("not valid json",encoding="utf-8")
    with pytest.raises(ValueError):
        start(dataset)
    assert p.read_text(encoding="utf-8")=="not valid json"
    d=ic.start(dataset,opt(),reset=True)
    assert d["total"]==1 and list(p.parent.glob("*archived*"))


def test_restore_collision_does_not_overwrite(dataset):
    image(dataset,"a.png")
    image(dataset,"b.png")
    d=start(dataset)
    ic.decide(d["id"],["a.png"],{"state":"reject"})
    moved=ic.apply(d["id"],ic.plan(d["id"])["token"])
    (dataset/"a.png").write_bytes(b"new contents")
    restored=ic.restore(dataset,moved["operation"])
    assert restored["results"][0]["state"]=="restore_failed"
    assert (dataset/"a.png").read_bytes()==b"new contents"


def test_batch_undo_and_target_informational(dataset):
    for name in ("a.png","b.png","c.png"):
        image(dataset,name)
    d=start(dataset,target=1)
    out=ic.decide(d["id"],["a.png","b.png"],{"state":"keep"})
    assert out["counts"]["keep"]==2
    out=ic.undo(d["id"])
    assert out["counts"]["unreviewed"]==3


def test_refresh_reuses_assisted_quality_results(dataset):
    image(dataset,"a.png")
    d=start(dataset,mode="assisted")
    for _ in range(500):
        if ic.current(d["id"])["analysis"]=="complete":
            break
        time.sleep(.01)
    assert ic.current(d["id"])["analyzed"]==1
    d=start(dataset,mode="assisted")
    assert d["analyzed"]==1 and d["records"][0]["analyzed"]


def test_partial_pair_failure_rolls_back(dataset,monkeypatch):
    image(dataset,"a.png")
    image(dataset,"b.png")
    (dataset/"a.txt").write_text("tag",encoding="utf-8")
    d=start(dataset)
    ic.decide(d["id"],["a.png"],{"state":"reject"})
    p=ic.plan(d["id"])
    original=quarantine._move_no_replace
    def fail_caption(src,dst,digest):
        if src.name=="a.txt":
            raise OSError("locked caption fixture")
        return original(src,dst,digest)
    monkeypatch.setattr(quarantine,"_move_no_replace",fail_caption)
    out=ic.apply(d["id"],p["token"])
    assert out["results"][0]["state"]=="failed"
    assert (dataset/"a.png").exists()
    assert (dataset/"a.txt").read_text(encoding="utf-8")=="tag"
