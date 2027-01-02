import ast
import json
from pathlib import Path


def test_notebook_json():
    path = Path("notebooks/yolo_train.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["cells"]


def test_notebook_clean_outputs():
    notebook = json.loads(
        Path("notebooks/yolo_train.ipynb").read_text(encoding="utf-8")
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
            assert cell["outputs"] == []
            ast.parse("".join(cell["source"]))


def test_notebook_defaults_closed():
    notebook = json.loads(
        Path("notebooks/yolo_train.ipynb").read_text(encoding="utf-8")
    )
    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "TRAINING_APPROVED = False" in source
    assert "RUN_PILOT = False" in source
    assert "RUN_FULL = False" in source
    assert "RESUME_RUN = False" in source
    assert "PILOT_APPROVED = False" in source
    assert "PILOT_VISUAL_REVIEW_PASSED = False" in source
    assert "run_training(" in source


def test_idle_and_conflicting_modes():
    import pytest

    from src.yolo.training import select_action

    assert select_action(False, False, False) == "idle"
    with pytest.raises(ValueError):
        select_action(True, False, True)
    with pytest.raises(ValueError):
        select_action(False, True, True)
