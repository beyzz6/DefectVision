from pathlib import Path

from src.yolo.preflight import run_preflight


def test_pilot_requires_explicit_approval(tmp_path):
    report = run_preflight(
        "pilot",
        tmp_path,
        tmp_path / "out",
        "pilot-1",
        weight_path=tmp_path / "missing.pt",
    )
    assert report.passed is False
    assert any("pilot usage approval" in issue for issue in report.issues)


def test_full_requires_training_ready(tmp_path):
    report = run_preflight(
        "full",
        tmp_path,
        tmp_path / "out",
        "full-1",
        weight_path=tmp_path / "missing.pt",
        teacher_approved=True,
    )
    assert report.passed is False
    assert any("full" in issue.lower() for issue in report.issues)


def test_duplicate_run_id(tmp_path):
    report = run_preflight(
        "pilot",
        tmp_path,
        tmp_path / "out",
        "repeat",
        pilot_approved=True,
        used_run_ids={"repeat"},
    )
    assert any("Run ID" in issue for issue in report.issues)
