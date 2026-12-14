import sys

from src.yolo.environment import collect_environment


def test_environment_contains_expected_keys():
    result = collect_environment()
    assert result["python_version"]
    assert result["interpreter"]
    assert isinstance(result["cpu_only"], bool)


def test_environment_cpu_only(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = collect_environment()
    assert result["cuda_available"] is False
    assert result["cpu_only"] is True


def test_environment_missing_dependency(monkeypatch):
    import builtins

    original = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("missing torch")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    result = collect_environment()
    assert result["torch_version"] is None
    assert result["cpu_only"] is True


def test_interpreter_is_venv(monkeypatch):
    result = collect_environment()
    assert result["interpreter"] == sys.executable
