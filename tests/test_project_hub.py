"""BB-07 regression fixtures; never touch a real dataset."""
import json
from pathlib import Path
from collections import Counter
import pytest
from services import project_manager as pm, project_summary as ps

@pytest.fixture
def workspace(tmp_path,monkeypatch):
    storage=tmp_path/"state"/"registry.json"
    monkeypatch.setattr(pm,"registry_path",lambda:storage)
    root=tmp_path/"Character A";root.mkdir()
    (root/"database").mkdir();(root/"dataset").mkdir()
    (root/"prompt.txt").write_text("trigger: character_x",encoding="utf-8")
    (root/"dataset"/"a.png").write_bytes(b"fixture image")
    (root/"dataset"/"a.txt").write_bytes(b"character_x, solo")
    return root,storage

def allow(path):return True

def snapshot(root):
    return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob("*") if p.is_file()}

def test_structured_and_dataset_alias(workspace):
    root,_=workspace;before=snapshot(root)
    a=pm.open_project(str(root),allow)
    b=pm.open_project(str(root/"dataset"),allow)
    assert a["id"]==b["id"] and b["type"]=="structured"
    assert b["dataset"]==str(root/"dataset")
    assert len(pm.library())==1 and snapshot(root)==before

def test_empty_standalone_remains_unchanged(workspace):
    root,_=workspace;other=root.parent/"empty";other.mkdir()
    a=pm.open_project(str(other),allow)
    assert a["root"]==a["dataset"] and a["type"]=="standalone"
    assert list(other.iterdir())==[]

def test_display_name_pin_notes_persist(workspace):
    root,_=workspace;a=pm.open_project(str(root),allow)
    pm.edit(a["id"],{"name":"Renamed display","pinned":True,"notes":"Test"},allow)
    b=pm.activate(a["id"],allow)
    assert b["name"]=="Renamed display" and b["pinned"] and b["notes"]=="Test"
    assert root.is_dir()

def test_forget_preserves_sources(workspace):
    root,_=workspace;before=snapshot(root)
    a=pm.open_project(str(root),allow)
    pm.forget(a["id"])
    assert not pm.library() and snapshot(root)==before

def test_protected_paths_and_permissions(workspace):
    root,_=workspace
    for p in [root/"database",root.parent/"absent"]:
        with pytest.raises((ValueError,OSError)):pm.open_project(str(p),allow)
    with pytest.raises(ValueError):pm.open_project(str(root),lambda p:False)
    with pytest.raises(ValueError):pm.open_project("relative",allow)
    assert not pm.library()

def test_incomplete_project_not_assumed_standalone(workspace):
    root,_=workspace
    other=root.parent/"incomplete";other.mkdir();(other/"database").mkdir()
    with pytest.raises(ValueError,match="Incomplete"):pm.open_project(str(other),allow)

def test_relocation_changes_context_revision_not_files(workspace):
    root,_=workspace;a=pm.open_project(str(root),allow)
    before=snapshot(root);other=root.parent/"other";other.mkdir()
    b=pm.edit(a["id"],{"root":str(other)},allow)
    assert b["root"]==str(other) and b["context_revision"]==1
    assert snapshot(root)==before and not list(other.iterdir())

def test_missing_folder_does_not_remove_entry(workspace):
    root,_=workspace;other=root.parent/"other";other.mkdir()
    a=pm.open_project(str(other),allow);other.rmdir()
    with pytest.raises((ValueError,OSError)):pm.activate(a["id"],allow)
    assert len(pm.library())==1

def test_activity_bounded_and_root_checked(workspace):
    root,_=workspace;a=pm.open_project(str(root),allow)
    for i in range(25):pm.record(a["id"],"crop" if i%2 else "culling","opened",str(root/"dataset"))
    assert len(pm.library()[0]["activity"])==20
    with pytest.raises(ValueError):pm.record(a["id"],"crop","opened",str(root.parent/"other"))

def test_corrupt_registry_not_overwritten(workspace):
    root,storage=workspace;storage.parent.mkdir()
    storage.write_text("{invalid",encoding="utf-8")
    with pytest.raises(ValueError):pm.open_project(str(root),allow)
    assert storage.read_text()=="{invalid"

def test_summary_never_reconciles_or_scans(workspace,monkeypatch):
    root,_=workspace;a=pm.open_project(str(root),allow)
    folder=root/"dataset"
    files={
        "tags":root/"tagging.json",
        "culling":root.parent/"culling.json",
        "crop":root.parent/"crop.json",
        "duplicates":root.parent/"duplicates.json",
        "webtoon":root.parent/"webtoon.json",
    }
    values={
      "tags":{"project_root":str(root),"images":{"a":{"status":"completed"},"b":{"status":"active"},"c":{"missing":True}}},
      "culling":{"root":str(folder),"decisions":{"a":{"state":"keep","crop":True},"b":{"state":"unreviewed","crop":False}}},
      "crop":{"root":str(folder),"records":{"a":{"state":"cropped"},"b":{"state":"failed"}}},
      "duplicates":{"reviewed":{"group":[]}, "settings":{},"reference":""},
      "webtoon":{"root":str(folder),"chapters":{".":{"state":"approved"}},"form":{},"cursor":"."},
    }
    for k,path in files.items():path.write_text(json.dumps(values[k]),encoding="utf-8")
    monkeypatch.setattr(ps.tag_editor,"tagging_session_path",lambda r:files["tags"])
    monkeypatch.setattr(ps.ic,"session_path",lambda r:files["culling"])
    monkeypatch.setattr(ps.cw,"session_path",lambda r:files["crop"])
    monkeypatch.setattr(ps.df,"cache_file",lambda *a:files["duplicates"])
    monkeypatch.setattr(ps.wr,"store_path",lambda r:files["webtoon"])
    def prohibited(*a,**kw):pytest.fail("Home must not scan or reconcile")
    monkeypatch.setattr(ps.tag_editor,"load_tagging_session",prohibited)
    monkeypatch.setattr(ps.ic,"inventory",prohibited)
    monkeypatch.setattr(ps.df,"scan",prohibited)
    before={k:p.read_bytes() for k,p in files.items()}
    summary=ps.summarize(a["id"],allow)
    by={p["tool"]:p for p in summary["activities"]}
    assert by["tags"]["completed"]==1 and by["tags"]["total"]==2
    assert by["culling"]["marked"]==1 and by["crop"]["state"]=="attention"
    assert by["duplicates"]["resume"] and by["webtoon"]["approved"]==1
    assert summary["trigger"]=="character_x"
    assert {k:p.read_bytes() for k,p in files.items()}==before

def test_corrupt_session_isolated(workspace,monkeypatch):
    root,_=workspace;a=pm.open_project(str(root),allow)
    broken=root.parent/"broken.json";broken.write_text("bad",encoding="utf-8")
    monkeypatch.setattr(ps.ic,"session_path",lambda r:broken)
    result=ps.summarize(a["id"],allow)
    assert next(x for x in result["activities"] if x["tool"]=="culling")["state"]=="attention"
    assert len(result["activities"])==6
