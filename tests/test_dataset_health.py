"""BB-01 regression tests: small generated fixtures, no network or models."""
import time
from pathlib import Path

import pytest
from PIL import Image
from services import dataset_inspection as engine
from services import dataset_health as health


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    cache = tmp_path / "local"
    monkeypatch.setattr(engine,"user_path",lambda *p: cache.joinpath(*p))
    monkeypatch.setattr(health,"user_path",lambda *p: cache.joinpath(*p))
    monkeypatch.setattr(health,"JOB",None)
    monkeypatch.setattr(health,"PLAN",None)
    return root


def image(root,name="a.png"):
    Image.new("RGB",(32,48),(1,2,3)).save(root/name)


def codes(report, severity):
    return {g["code"] for g in report[severity]}


def opts(**kw):
    return engine.options({"cache":False,"min_short_edge":1,"trigger_mode":"off",**kw})


def wait(job):
    for _ in range(500):
        result = health.status(job)
        if result["state"] != "running":
            assert result["state"] == "done", result
            return result["report"]
        time.sleep(.01)
    pytest.fail("Inspection did not finish")


def test_canonical_caption_and_actual_token_estimate(dataset):
    image(dataset)
    (dataset/"a.txt").write_text("long hair, blue eyes, white shirt",encoding="utf-8")
    report=engine.scan(dataset,opts(profile="final",token_limit=5))
    assert "malformed_tags" not in codes(report,"warnings")
    assert "token_limit" in codes(report,"warnings")
    assert report["summary"]["valid_pairs"]==1
    assert report["estimated_count"]==1


@pytest.mark.parametrize("profile,severity",[("raw","info"),("wip","warnings"),("final","errors")])
def test_missing_caption_policy(dataset,profile,severity):
    image(dataset)
    assert "missing_captions" in codes(engine.scan(dataset,opts(profile=profile)),severity)


def test_ambiguous_pair_counts_and_uppercase_sidecar(dataset):
    image(dataset)
    image(dataset,"a.jpg")
    (dataset/"a.txt").write_text("tag",encoding="utf-8")
    image(dataset,"b.png")
    (dataset/"b.TXT").write_text("tag",encoding="utf-8")
    report=engine.scan(dataset,opts())
    assert report["summary"]["total_images"]==3
    assert report["summary"]["valid_pairs"]==1
    assert "ambiguous_pair" in codes(report,"errors")
    assert report["summary"]["missing_txt"]==0


def test_staging_and_scope(dataset):
    (dataset/"_temp").mkdir()
    image(dataset/"_temp")
    (dataset/"_temp"/"state.json").write_text("{}")
    (dataset/"child").mkdir()
    (dataset/"child"/"test.bak").write_text("backup")
    image(dataset)
    result=engine.scan(dataset,opts(recursive=False))
    assert result["summary"]["total_images"]==1
    assert result["summary"]["temp_files"]==1
    assert result["summary"]["bak_files"]==0
    assert "staged_pairs" in codes(result,"info")


def test_invalid_image_and_empty_delimiters(dataset):
    (dataset/"a.png").write_bytes(b"not an image")
    (dataset/"a.txt").write_text(", ,",encoding="utf-8")
    result=engine.scan(dataset,opts(profile="final"))
    assert {"invalid_image","empty_captions"} <= codes(result,"errors")


def test_deep_skip_and_cancel(dataset,monkeypatch):
    image(dataset)
    monkeypatch.setattr(engine,"MAX_PIXELS",100)
    report=engine.scan(dataset,opts(depth="deep"))
    assert not report["complete"]
    assert "skipped_verification" in codes(report,"warnings")
    assert not engine.scan(dataset,opts(),cancelled=lambda:True)["complete"]


def test_incremental_cache_and_force(dataset):
    image(dataset)
    caption=dataset/"a.txt"
    caption.write_text("blue eyes",encoding="utf-8")
    config=opts(cache=True)
    first=engine.scan(dataset,config)
    assert first["cache_hits"]==0
    assert engine.scan(dataset,config)["cache_hits"]==2
    caption.write_text("blue eyes, smile",encoding="utf-8")
    assert engine.scan(dataset,config)["cache_hits"]==1
    assert engine.scan(dataset,{**config,"force":True})["cache_hits"]==0


def test_cache_corruption_is_a_miss(dataset):
    image(dataset)
    cache=engine.cache_path(dataset.resolve())
    cache.parent.mkdir(parents=True)
    cache.write_text("bad JSON",encoding="utf-8")
    assert engine.scan(dataset,opts(cache=True))["complete"]


def test_quick_fix_preserves_trigger_blocks_and_revalidates(dataset):
    image(dataset)
    caption=dataset/"a.txt"
    original=b"character_x, long hair, long_hair, blue eyes\r\n#optional: smile\r\n#warning: review\r\n"
    caption.write_bytes(original)
    job=health.start(dataset,opts(trigger_mode="manual",trigger="character_x"))
    wait(job)
    plan=health.preview(job,"duplicate_tags",["a.txt"])
    assert health.preview_item(plan["plan_id"],0)["after"]=="character_x, long hair, blue eyes\r\n#optional: smile\r\n#warning: review\r\n"
    assert caption.read_bytes()==original
    result=health.apply(plan["plan_id"])
    report=wait(result["job_id"])
    assert report["cache_hits"]>=1
    assert "duplicate_tags" not in codes(report,"warnings")
    assert caption.read_bytes()!=original
    recovered=health.recover(result["job_id"])
    wait(recovered["job_id"])
    assert caption.read_bytes()==original


def test_stale_preview_rejected_before_any_write(dataset):
    image(dataset)
    caption=dataset/"a.txt"
    caption.write_text("blue eyes, blue eyes",encoding="utf-8")
    job=health.start(dataset,opts())
    wait(job)
    plan=health.preview(job,"duplicate_tags",["a.txt"])
    caption.write_text("new edit",encoding="utf-8")
    with pytest.raises(ValueError):
        health.apply(plan["plan_id"])
    assert caption.read_text(encoding="utf-8")=="new edit"


def test_no_traversal_or_unsupported_caption_path(dataset):
    with pytest.raises(ValueError):
        health.inspect_caption(dataset,"../outside.txt")
    with pytest.raises(ValueError):
        health.inspect_caption(dataset,"a.txt.bak")


def test_full_issue_list_pagination_and_export(dataset):
    for i in range(55):
        image(dataset,f"{i:03}.png")
    job=health.start(dataset,opts(profile="final"))
    report=wait(job)
    assert report["summary"]["missing_txt"]==55
    assert health.page(job,"missing_captions",page_number=1)["total"]==55
    assert len(health.page(job,"missing_captions",page_number=2)["rows"])==5
    assert "054.png" in health.export_report(job,"txt")


def test_workflow_compatibility_staging_blocks_export(dataset):
    from services.pipeline import _scan_dataset_quality
    image(dataset)
    (dataset/"a.txt").write_text("long hair, blue eyes",encoding="utf-8")
    (dataset/"_temp").mkdir()
    (dataset/"_temp"/"state.json").write_text("{}")
    report=_scan_dataset_quality(dataset,[".png"],True,True,True,77)
    assert "temp_files" in codes(report,"errors")
    assert "malformed_tags" not in codes(report,"warnings")


def test_manual_caption_save_revalidates_without_persistent_cache(dataset):
    image(dataset)
    job=health.start(dataset,opts())
    wait(job)
    opened=health.inspect_caption(dataset,"a.png")
    result=health.save_and_revalidate(dataset,"a.png","blue eyes",opened["fingerprint"],job)
    report=wait(result["job_id"])
    assert report["cache_hits"]>=1
    assert report["summary"]["valid_pairs"]==1
    assert report["summary"]["missing_txt"]==0


def test_recovery_skips_newer_edits(dataset):
    image(dataset)
    caption=dataset/"a.txt"
    caption.write_text("blue eyes, blue eyes",encoding="utf-8")
    job=health.start(dataset,opts())
    wait(job)
    plan=health.preview(job,"duplicate_tags",["a.txt"])
    result=health.apply(plan["plan_id"])
    wait(result["job_id"])
    caption.write_text("newer caption",encoding="utf-8")
    result=health.recover(result["job_id"])
    wait(result["job_id"])
    assert result["results"][0]["status"]=="skipped"
    assert caption.read_text(encoding="utf-8")=="newer caption"


def test_symlink_outside_is_not_scanned(dataset,tmp_path):
    outside=tmp_path/"outside"
    outside.mkdir()
    image(outside)
    try:
        (dataset/"link").symlink_to(outside,target_is_directory=True)
    except OSError:
        pytest.skip("Symlink permission unavailable")
    report=engine.scan(dataset,opts())
    assert report["summary"]["total_images"]==0
    assert "unsafe_path" in codes(report,"warnings")
    with pytest.raises(ValueError):
        engine.safe_path(dataset,"link/a.png")
