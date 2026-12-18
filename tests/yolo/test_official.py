import json
from zipfile import BadZipFile, ZipFile, ZipInfo

import pytest

from src.yolo import official as o


def raw_member(name):
    # Windows normalizes separators in ZipInfo.__init__ before writing.
    member = ZipInfo()
    member.filename = name
    return member


def test_windows_members_keep_bytes(tmp_path):
    archive = tmp_path / "original.zip"
    payload = b"test_path\r\nshift3/images/test.png\r\n"
    with ZipFile(archive, "x") as bundle:
        bundle.writestr(raw_member(r"shift3\manifest.csv"), payload)
    original = archive.read_bytes()
    assert o.extract(archive, tmp_path / "out") == 1
    assert (tmp_path / "out/shift3/manifest.csv").read_bytes() == payload
    assert archive.read_bytes() == original
    with pytest.raises(FileExistsError):
        o.extract(archive, tmp_path / "out")


@pytest.mark.parametrize("names", [
    ["../x.csv"], [r"..\x.csv"], ["/x.csv"], [r"C:\x.csv"], ["D:x.csv"],
    [r"\\server\x.csv"], ["x.exe"], ["NUL.txt"], ["a./x.csv"],
    [r"a\x.csv", "a/x.csv"], ["a/x.csv", "A/X.csv"], ["x.csv:evil.csv"],
])
def test_unsafe_members(tmp_path, names):
    with ZipFile(tmp_path / "a.zip", "x") as bundle:
        for name in names:
            bundle.writestr(raw_member(name), b"x")
    with pytest.raises(ValueError):
        o.extract(tmp_path / "a.zip", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_symlink_and_corruption(tmp_path):
    archive = tmp_path / "archive.zip"
    with ZipFile(archive, "x") as bundle:
        link = ZipInfo("link.txt")
        link.external_attr = 0o120777 << 16
        bundle.writestr(link, "../target")
    with pytest.raises(ValueError):
        o.extract(archive, tmp_path / "out")
    archive.write_bytes(b"broken")
    with pytest.raises(BadZipFile):
        o.extract(archive, tmp_path / "out")


def test_missing_changed_and_existing(tmp_path):
    dest = tmp_path / "inputs"
    with pytest.raises(FileNotFoundError):
        o.prepare(tmp_path, dest)
    (tmp_path / "DefectVision_YOLO_full_frozen.zip").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="SHA256"):
        o.prepare(tmp_path, dest)
    assert not dest.exists()
    dest.mkdir()
    with pytest.raises(FileExistsError):
        o.prepare(tmp_path, dest)


@pytest.mark.parametrize("split", ["train", "val"])
def test_archived_ids_cannot_move_to_test(split):
    with pytest.raises(ValueError):
        o.check_splits({"board": {"split": "test"}}, {"board": {"split": split}})


def test_package_checks_all_conditions(tmp_path, monkeypatch):
    monkeypatch.setattr(o, "ROOT", tmp_path)
    decision = tmp_path / "decision.json"
    decision.write_bytes(b"{}")
    monkeypatch.setattr(o, "DECISION", decision)
    digest = o.sha(decision)
    monkeypatch.setattr(o, "METHOD", digest)
    run = tmp_path / "run"
    conditions = {}
    for name in o.rob.CONDITIONS:
        folder = run / name
        folder.mkdir(parents=True)
        source = tmp_path / "robustness" / name
        source.mkdir(parents=True)
        manifest = source / "manifest.csv"
        manifest.write_text("sample_id,split,width,height\n" + "".join(
            f"{i},test,640,640\n" for i in range(50)))
        conditions[name] = dict(manifest_sha256=o.sha(manifest), condition_sha256=digest,
                                ground_truth_sha256=digest)
        spec = dict(condition=name, experiment_id=f"run-{name}", split="test", method="yolo",
                    prediction_kind="yolo", is_mock=False, model_sha256=o.MODEL, method_config_sha256=digest,
                    decision_sha256=digest, official_manifest_sha256=digest, manifest_sha256=o.sha(manifest),
                    confidence=0.5, expected_ground_truth_sha256=digest)
        meta = dict(spec, complete=True, n_expected=50, n_processed=50, n_errors=0, **conditions[name])
        (folder / "experiment.json").write_text(json.dumps(spec))
        (folder / "run_meta.json").write_text(json.dumps(meta))
        (folder / "method_config.json").write_bytes(b"{}")
        (folder / "errors.jsonl").touch()
        (folder / "predictions.jsonl").write_text("".join(json.dumps(dict(
            sample_id=str(i), split="test", width=640, height=640, is_mock=False, schema_version="1.0",
            boxes=[], method="yolo", condition=name, status="ok", elapsed_ms=1.0,
        )) + "\n" for i in range(50)))
    (tmp_path / "verification.json").write_text(json.dumps(dict(conditions=conditions, manifest_sha256=digest)))
    dest = tmp_path / "delivery.zip"
    assert o.package(run, dest) == o.sha(dest)
    with ZipFile(dest) as archive:
        assert len(archive.namelist()) == 15 and archive.testzip() is None
    with pytest.raises(FileExistsError):
        o.package(run, dest)
    (folder / "errors.jsonl").write_bytes(b"error")
    with pytest.raises(ValueError):
        o.package(run, tmp_path / "bad.zip")
