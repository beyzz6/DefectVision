import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from src.yolo import plots


def test_column_normalization():
    actual = plots.normalize([[1, 0, 4], [3, 0, 1]])
    np.testing.assert_allclose(actual, [[.25, 0, .8], [.75, 0, .2]])


def test_turkish_output(tmp_path):
    fig = plots._figure("Küçük kusurlar", "Doğrulama · ölçüm")
    plots._bars(fig, ["İlk", "Son"], {"Adet": [2, 4]})
    path = tmp_path / "ölçüm.png"
    plots._save(fig, path)
    with Image.open(path) as image:
        assert image.info["dpi"][0] >= 299
        image.verify()
    svg = path.with_suffix(".svg")
    ET.parse(svg)
    assert "Küçük kusurlar" in svg.read_text(encoding="utf-8")
    assert not fig.axes
