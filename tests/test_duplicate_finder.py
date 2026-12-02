"""BB-02 local fixtures. No real dataset, network, or AI model."""
import shutil
import time

import pytest
from PIL import Image, ImageDraw

from services import duplicate_finder as df, dataset_health, image_fingerprints as fp, quarantine as q


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root=tmp_path/"working"
    root.mkdir()
    monkeypatch.setattr(df,"user_path",lambda *parts:tmp_path/"cache"/"/".join(parts))
    monkeypatch.setattr(df,"JOB",None)
    monkeypatch.setattr(df,"PLAN",None)
    monkeypatch.setattr(df,"COPY",None)
    monkeypatch.setattr(dataset_health,"JOB",None)
    return root


def sample(path):
    with Image.new("RGB",(96,128),"white") as im:
        draw=ImageDraw.Draw(im)
        draw.rectangle((8,14,60,80),fill="blue")
        draw.ellipse((25,30,88,110),fill="orange")
        im.save(path)


def options(**kw):
    return df.config({"mode":"exact","cache":False,**kw})


def wait(job):
    for _ in range(1000):
        s=df.status(job)
        if s["state"]!="running":
            assert s["state"]=="done",s
            return s
        time.sleep(.01)
    pytest.fail("Scan did not finish")


def pair(root,captions=True):
    sample(root/"a.png")
    shutil.copyfile(root/"a.png",root/"b.png")
    if captions:
        (root/"a.txt").write_text("blue eyes, smile",encoding="utf-8")
        (root/"b.TXT").write_text("blue eyes, smile",encoding="utf-8")


def test_exact_renamed_file(dataset):
    pair(dataset)
    r=df.scan(dataset,None,options())
    assert len(r["groups"])==1
    assert r["groups"][0]["kind"]=="exact"
    assert r["matched"]==2


def test_pixel_duplicate_and_visual_resize(dataset):
    sample(dataset/"a.png")
    with Image.open(dataset/"a.png") as im:
        im.save(dataset/"b.bmp")
        im.resize((192,256)).save(dataset/"c.png")
    result=df.scan(dataset,None,options(mode="visual"))
    assert any(g["kind"]=="pixel" for g in result["groups"])
    assert any(g["kind"]=="visual" and "0:c.png" in g["members"] for g in result["groups"])


def test_caption_conflict_not_batch_marked(dataset):
    pair(dataset)
    (dataset/"b.TXT").write_text("different tag",encoding="utf-8")
    job=df.start(dataset,None,options())
    wait(job)
    assert df.batch_mark(job)["pending"]==0


def test_quarantine_restore_and_uppercase_sidecar(dataset):
    pair(dataset)
    job=df.start(dataset,None,options())
    wait(job)
    assert df.batch_mark(job)["pending"]==1
    plan=df.plan(job)
    assert plan["captions"]==1
    assert (dataset/"a.png").exists() and (dataset/"b.png").exists()
    result=df.apply(job,plan["plan_id"])
    assert result["results"][0]["state"]=="moved"
    wait(result["job_id"])
    assert len(list(dataset.glob("*.png")))==1
    restored=df.restore(dataset,result["operation"])
    assert restored["results"][0]["state"]=="restored"
    wait(restored["job_id"])
    assert (dataset/"b.TXT").read_text(encoding="utf-8")=="blue eyes, smile"
    assert len(list(dataset.glob("*.png")))==2


def test_stale_plan_refused(dataset):
    pair(dataset)
    job=df.start(dataset,None,options())
    wait(job)
    df.batch_mark(job)
    p=df.plan(job)
    target=dataset/p["paths"][0]
    target.write_bytes(b"new image")
    with pytest.raises(ValueError):
        df.apply(job,p["plan_id"])
    assert target.read_bytes()==b"new image"


def test_cannot_remove_all_matches(dataset):
    pair(dataset)
    job=df.start(dataset,None,options())
    wait(job)
    g=df.list_groups(job)["groups"][0]
    df.decide(job,g["id"],{i:"quarantine" for i in g["members"]},True)
    with pytest.raises(ValueError):
        df.plan(job)


def test_reference_readonly(dataset,tmp_path):
    ref=tmp_path/"reference"
    ref.mkdir()
    sample(ref/"original.png")
    shutil.copyfile(ref/"original.png",dataset/"copy.png")
    before=fp.sha256_file(ref/"original.png")
    job=df.start(dataset,ref,options())
    wait(job)
    g=df.list_groups(job)["groups"][0]
    with pytest.raises(ValueError):
        df.decide(job,g["id"],{"1:original.png":"quarantine"},True)
    df.batch_mark(job)
    result=df.apply(job,df.plan(job)["plan_id"])
    wait(result["job_id"])
    assert fp.sha256_file(ref/"original.png")==before
    assert not (dataset/"copy.png").exists()


def test_restore_refuses_new_file(dataset):
    pair(dataset)
    job=df.start(dataset,None,options())
    wait(job)
    df.batch_mark(job)
    p=df.plan(job)
    result=df.apply(job,p["plan_id"])
    wait(result["job_id"])
    dest=dataset/p["paths"][0]
    dest.write_bytes(b"new file")
    restored=df.restore(dataset,result["operation"])
    wait(restored["job_id"])
    assert restored["results"][0]["state"]=="restore_failed"
    assert dest.read_bytes()==b"new file"


def test_caption_copy_and_recovery(dataset):
    pair(dataset,captions=False)
    (dataset/"a.txt").write_text("blue eyes",encoding="utf-8")
    job=df.start(dataset,None,options())
    wait(job)
    preview=df.copy_preview(job,"0:a.png","0:b.png")
    assert not (dataset/"b.txt").exists()
    result=df.copy_apply(job,preview["token"])
    wait(result["job_id"])
    assert (dataset/"b.txt").read_text(encoding="utf-8")=="blue eyes"
    restored=df.restore(dataset,result["operation"])
    wait(restored["job_id"])
    assert restored["results"][0]["state"]=="restored"
    assert not (dataset/"b.txt").exists()


def test_cache_and_review_resume(dataset):
    pair(dataset)
    opt=options(cache=True)
    job=df.start(dataset,None,opt)
    wait(job)
    df.batch_mark(job)
    new=df.start(dataset,None,opt)
    r=wait(new)
    assert r["hits"]==2 and r["pending"]==1 and r["reviewed"]==1


def test_skip_oversized_visual_but_exact_still_matches(dataset,monkeypatch):
    pair(dataset)
    monkeypatch.setattr(fp,"MAX_PIXELS",10)
    result=df.scan(dataset,None,options(mode="visual"))
    assert result["groups"][0]["kind"]=="exact"
    assert len(result["errors"])==2


def test_cancellation_and_overlap(dataset):
    pair(dataset)
    with pytest.raises(InterruptedError):
        df.scan(dataset,None,options(),cancelled=lambda:True)
    with pytest.raises(ValueError):
        df.start(dataset,dataset,options())


def test_ambiguous_stem_blocks_pair_move(dataset):
    sample(dataset/"a.png")
    sample(dataset/"a.bmp")
    (dataset/"a.txt").write_text("tag",encoding="utf-8")
    with pytest.raises(ValueError):
        q.pair_members(dataset,"a.png")


def test_no_overwrite_move(dataset,tmp_path):
    src=dataset/"a.png"
    sample(src)
    dest=tmp_path/"existing.png"
    dest.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        q._move_no_replace(src,dest,fp.sha256_file(src))
    assert src.exists() and dest.read_bytes()==b"keep me"


def test_case_or_stem_collision_blocks_restore(dataset):
    pair(dataset)
    job=df.start(dataset,None,options())
    wait(job)
    df.batch_mark(job)
    p=df.plan(job)
    result=df.apply(job,p["plan_id"])
    wait(result["job_id"])
    conflict=(dataset/p["paths"][0]).with_suffix(".jpg")
    sample(conflict)
    restored=df.restore(dataset,result["operation"])
    wait(restored["job_id"])
    assert restored["results"][0]["state"]=="restore_failed"
    assert conflict.exists()


def test_visual_groups_are_direct_pairs(dataset):
    sample(dataset/"a.png")
    for i in range(2):
        with Image.open(dataset/"a.png") as im:
            im.resize((100+i*8,132+i*8)).save(dataset/f"candidate{i}.png")
    result=df.scan(dataset,None,options(mode="visual"))
    assert all(len(g["members"])==2 for g in result["groups"] if g["kind"]=="visual")
