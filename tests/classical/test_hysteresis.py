import unittest
import numpy as np

from src.classical.detector import _hysteresis_binary


class TestHysteresis(unittest.TestCase):

    def test_connected_weak_pixels(self):
        d = np.zeros((20, 20), dtype=np.uint8)
        d[5, 5] = 100
        d[5, 6:10] = 20

        result = _hysteresis_binary(d, 10, 40, 8)

        self.assertEqual(np.count_nonzero(result), 5)

    def test_isolated_weak_pixels_removed(self):
        d = np.zeros((20, 20), dtype=np.uint8)
        d[5, 5] = 100
        d[15, 15] = 20

        result = _hysteresis_binary(d, 10, 40, 8)

        self.assertEqual(result[15, 15], 0)
        self.assertEqual(result[5, 5], 255)

    def test_empty_difference(self):
        d = np.zeros((20, 20), dtype=np.uint8)
        result = _hysteresis_binary(d, 10, 40, 8)

        self.assertEqual(np.count_nonzero(result), 0)

    def test_no_strong_pixels(self):
        d = np.full((20, 20), 20, dtype=np.uint8)
        result = _hysteresis_binary(d, 10, 40, 8)

        self.assertEqual(np.count_nonzero(result), 0)

    def test_threshold_boundaries(self):
        d = np.array([[10, 11, 40, 41]], dtype=np.uint8)
        result = _hysteresis_binary(d, 10, 40, 8)

        np.testing.assert_array_equal(
            result,
            np.array([[0, 255, 255, 255]], dtype=np.uint8)
        )

    def test_deterministic(self):
        rng = np.random.default_rng(42)
        d = rng.integers(0, 256, (40, 40), dtype=np.uint8)

        np.testing.assert_array_equal(
            _hysteresis_binary(d, 10, 40, 8),
            _hysteresis_binary(d, 10, 40, 8)
        )


if __name__ == "__main__":
    unittest.main()
