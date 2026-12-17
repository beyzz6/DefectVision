import pytest

from src.evaluation import evaluate
from src.yolo import error_analysis as ea


def box(x, label=0):
    return dict(bbox=[x, 1, x + 4, 7], class_id=label)


def test_common_matching_and_examples():
    gt = {"a": {"boxes": [box(1), box(10), box(20)]}}
    pred = {"a": {"boxes": [box(1), box(10, 1), box(50)], "elapsed_ms": 1}}
    spec = dict(method="yolo", condition="clean", split="val", is_mock=False)
    summary, _, _ = evaluate.score_images(["a"], gt, pred, .5, True, spec, "complete")
    limits = ea.validation_limits(gt)
    assert limits == [24, 24]
    events, classes, sizes = ea.analyze(gt, pred, limits, summary)
    assert [r["status"] for r in events] == ["correct", "confusion", "fn", "fp"]
    assert classes[0]["tp"] == 2 and classes[0]["class_mismatch"] == 1
    assert classes[0]["fn"] == classes[0]["fp_by_predicted_class"] == 1
    assert classes[0]["mean_missed_area_px2"] == 24
    assert sizes[0]["n_gt"] == 3 and sizes[1]["recall"] is None
    selected = list(ea.examples(events))
    assert selected == list(ea.examples(events))
    assert {"fp", "fn", "confusion", "small"} <= {i[0] for i in selected}
    with pytest.raises(ValueError, match="common evaluator"):
        ea.analyze(gt, pred, limits, dict(summary, tp=1))


def test_area_and_frozen_limits():
    assert ea.area(box(2)) == 24
    gt = {"b": {"boxes": [box(2)]}}
    events, _, sizes = ea.analyze(gt, {"b": {"boxes": []}}, [10, 23], dict(tp=0, fp=0, fn=1))
    assert sizes[2]["fn"] == 1
    assert not any(k == "fp" for k, *_ in ea.examples(events))
    with pytest.raises(ValueError):
        ea.validation_limits({})
