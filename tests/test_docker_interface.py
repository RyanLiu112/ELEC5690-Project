"""Interface contract test for docker/src/Model.py (no GPU or nnunetv2 required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np

DOCKER_SRC = Path(__file__).resolve().parents[1] / "docker" / "src"
if str(DOCKER_SRC) not in sys.path:
    sys.path.insert(0, str(DOCKER_SRC))

from Model import MySegmentation  # noqa: E402


class _MockPredictor:
    """Verifies received channel count/bounds and returns a realistic probability volume."""

    def __init__(self, expected_channels: int = 3) -> None:
        self.expected_channels = expected_channels
        self.last_input_shape = None
        self.last_input_range = None

    def predict_single_npy_array(self, image_np, properties, prev_seg, out_file, return_probs):
        self.last_input_shape = image_np.shape
        self.last_input_range = (float(image_np.min()), float(image_np.max()))
        assert image_np.shape[0] == self.expected_channels, f"Expected {self.expected_channels} channels, got {image_np.shape}"
        spatial = image_np.shape[1:]
        probs = np.zeros((2, *spatial), dtype=np.float32)
        probs[0] = 0.95
        probs[1] = 0.05
        # True lesion core + boundary
        probs[1, 6:12, 6:12, 6:12] = 0.45
        probs[1, 7:11, 7:11, 7:11] = 0.85
        probs[0] = 1.0 - probs[1]
        # Low-conf stray FP speckle (should be removed by hysteresis)
        probs[1, 0:2, 0:2, 0:2] = 0.52
        probs[0, 0:2, 0:2, 0:2] = 0.48
        pred = (probs[1] >= 0.5).astype(np.uint8)
        return (pred, probs) if return_probs else pred


class TestDockerModelInterface(unittest.TestCase):
    def test_multiwindow_and_hysteresis_contract(self) -> None:
        mock = _MockPredictor(expected_channels=3)
        model = MySegmentation(predictor=mock)

        # Simulate SimpleITKIO input: (1, Z, Y, X) in raw HU with vendor padding & metal outlier
        raw_ct = np.full((1, 20, 24, 24), 60.0, dtype=np.float32)
        raw_ct[0, 0, 0, 0] = -3024.0
        raw_ct[0, -1, -1, -1] = 13117.0
        props = {"spacing": (1.0, 0.85, 0.85)}

        mask = model.process_image(raw_ct, props)
        self.assertEqual(mock.last_input_shape, (3, 20, 24, 24))
        self.assertGreaterEqual(mock.last_input_range[0], 0.0)
        self.assertLessEqual(mock.last_input_range[1], 1.0)
        self.assertEqual(mask.shape, (20, 24, 24))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(mask).tolist()), {0, 1})
        # Genuine lesion (6x6x6 = 216 voxels) kept; stray FP at (0:2, 0:2, 0:2) suppressed!
        self.assertEqual(int(mask[6:12, 6:12, 6:12].sum()), 216)
        self.assertEqual(int(mask[0:2, 0:2, 0:2].sum()), 0)


if __name__ == "__main__":
    unittest.main()
