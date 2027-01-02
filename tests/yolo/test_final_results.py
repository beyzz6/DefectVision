import json

import pytest

from src.yolo import final_results as f


def test_manifest_detects_changed_output(tmp_path):
    output = tmp_path / "table.csv"
    output.write_bytes(b"counts")
    meta = tmp_path / "run_meta.json"
    meta.write_text(json.dumps({"outputs": [output.name]}))
    index = tmp_path / "output_manifest.json"
    index.write_text(json.dumps({p.name: f.sha(p) for p in (output, meta)}))
    assert f.verify_outputs(tmp_path)["outputs"] == [output.name]
    output.write_bytes(b"changed")
    with pytest.raises(ValueError):
        f.verify_outputs(tmp_path)


@pytest.mark.parametrize("key", ["n_gt", "n_pred", "precision", "recall", "f1"])
def test_consistency(key):
    row = dict(tp=2, fp=1, fn=2, n_gt=4, n_pred=3, precision=2/3, recall=0.5, f1=4/7)
    groups = [dict(n_gt=4, tp=2, fn=2, fp_by_predicted_class=1)]
    f.check_counts(row, groups, groups)
    with pytest.raises(ValueError):
        f.check_counts({**row, key: 0}, groups, groups)
    with pytest.raises(ValueError):
        f.check_counts(row, groups, [dict(groups[0], fn=1)])


def test_protocol_and_signed_difference():
    score = dict(operator=">", iou_threshold=0.33, n_images=1, n_gt=1, n_pred=1, tp=1, fp=0,
                 fn=0, precision=1, recall=1, f1=1, mean_matched_iou=0.9)
    classified = dict(map50=1, map50_95=0.75, precision=1, recall=1, pr_confidence=0.4)
    val = dict(common=[score], classified=classified)
    test = dict(common=[score], classified=dict(classified, map50=0.75))
    rows = f.comparison(val, test)
    assert rows[0]["protocol"] == "common_iou>0.33"
    assert next(x for x in rows if x["metric"] == "map50")["test_minus_val"] == -0.25
    with pytest.raises(ValueError):
        f.comparison(val, dict(test, common=[dict(score, operator=">=")]))


def test_roi_deltas_use_matching_baselines():
    groups = {}
    for name in f.official.rob.CONDITIONS:
        groups[name] = []
        for op, threshold, tp in ((">=", 0.5, 6), (">", 0.33, 9)):
            if name == "shift3" and op == ">=":
                tp -= 1
            groups[name].append(dict(condition=name, operator=op, iou_threshold=threshold,
                                     n_gt=10, n_pred=10, tp=tp, fp=10-tp, fn=10-tp,
                                     precision=tp/10, recall=tp/10, f1=tp/10))
    assert [row["f1_delta_pp"] for row in f.roi_scores(groups)] == pytest.approx([0, 0, -10, 0, 0, 0])
    groups["shift3"][0]["f1"] = 0.9
    with pytest.raises(ValueError, match="f1"):
        f.roi_scores(groups)
    groups["shift3"].reverse()
    with pytest.raises(ValueError, match="operator"):
        f.roi_scores(groups)


def test_roi_rejects_unknown_archive_and_preserves_chart(tmp_path):
    archive = tmp_path / "untrusted.zip"
    archive.write_bytes(b"invalid")
    chart = tmp_path / "chart.png"
    with pytest.raises(ValueError, match="SHA256"):
        f.export_roi(archive, tmp_path, chart)
    chart.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        f.export_roi(archive, tmp_path, chart)
    assert chart.read_bytes() == b"existing"


@pytest.mark.parametrize("change", [
    {"mean_ms": 0}, {"median_ms": 3}, {"n_measurements": 5},
    {"fps_from_mean": 50}, {"method": "K1"}, {"median_ms": float("nan")},
])
def test_cpu_consistency(change):
    rows = [dict(method=name, n_images=2, n_measurements=6, mean_ms=4.0,
                 median_ms=4.0, fps_from_mean=250.0)
            for name in ("K1", "K2", "K3-Closing", "YOLO11n")]
    stats = dict(mean_ms=4.0, median_ms=4.0, min_ms=2, max_ms=6, p95_ms=5,
                 std_ms=1, fps=250.0)
    assert f.check_cpu_rows(rows, stats, 2, 6) == 1
    rows[-1].update(change)
    with pytest.raises(ValueError):
        f.check_cpu_rows(rows, stats, 2, 6)


def test_missing_roi_protocol():
    with pytest.raises(ValueError, match="protocols"):
        f.roi_scores({"clean_subset": []})
