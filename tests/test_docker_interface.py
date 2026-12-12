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

    def test_multimodel_ensemble_hybrid_and_hyst_v3_contract(self) -> None:
        import json
        import tempfile

        class _SingleFP( _MockPredictor ):
            def __init__(self, expected_channels: int, has_fp: bool) -> None:
                super().__init__(expected_channels=expected_channels)
                self.has_fp = has_fp

            def predict_single_npy_array(self, image_np, properties, prev_seg, out_file, return_probs):
                pred, probs = super().predict_single_npy_array(
                    image_np, properties, prev_seg, out_file, True
                )
                # Put a confident single-model-only FP that geometric/hybrid consensus rejects
                probs[1, 14:18, 14:18, 14:18] = 0.96 if self.has_fp else 0.01
                probs[0] = 1.0 - probs[1]
                return (pred, probs) if return_probs else pred

        cfg = {
            "fusion": "hybrid",
            "use_hysteresis": True,
            "hysteresis": {
                "tau_seed": 0.70,
                "tau_grow": 0.35,
                "min_z_span": 2,
                "min_volume_mm3": 20.0,
                "high_conf_rescue": 0.90,
                "rescue_min_vol_mm3": 20.0,
                "rescue_min_z_span": 2,
                "min_rel_vol_ratio": 0.003,
                "dominant_vol_mm3": 50000.0,
            },
            "models": [
                {"dataset_name": "Dataset501_TriALS_Venous", "trainer_plans_cfg": "B2L", "input_mode": "raw", "weight": 1.0},
                {"dataset_name": "Dataset502_TriALS_Venous_MW", "trainer_plans_cfg": "M3", "input_mode": "multiwindow", "weight": 1.0},
            ],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(cfg, tf)
            cfg_path = tf.name

        try:
            m_raw = _SingleFP(expected_channels=1, has_fp=False)
            m_mw = _SingleFP(expected_channels=3, has_fp=True)
            model = MySegmentation(config_path=cfg_path, predictors=[m_raw, m_mw])
            raw_ct = np.full((1, 20, 24, 24), 70.0, dtype=np.float32)
            mask = model.process_image(raw_ct, {"spacing": (1.0, 1.0, 1.0)})
            self.assertEqual(m_raw.last_input_shape, (1, 20, 24, 24))
            self.assertEqual(m_mw.last_input_shape, (3, 20, 24, 24))
            self.assertEqual(mask.dtype, np.uint8)
            self.assertEqual(set(np.unique(mask).tolist()), {0, 1})
            # Consensus lesion kept (both=0.85 -> hybrid=0.85 >= 0.70)
            self.assertEqual(int(mask[6:12, 6:12, 6:12].sum()), 216)
            # Single-model-only FP rejected (0.96 & 0.01 -> arith=0.485, geom=0.098, hybrid=0.291 < 0.70)
            self.assertEqual(int(mask[14:18, 14:18, 14:18].sum()), 0)
        finally:
            Path(cfg_path).unlink(missing_ok=True)

    def test_champion_production_inference_config_pure_scratch(self) -> None:
        """Verify docker/src/inference_config.json uses strictly pure from-scratch models and Hyst v3."""
        import json

        cfg_path = DOCKER_SRC / "inference_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["fusion"], "arith")
        self.assertTrue(cfg["low_vram"])
        self.assertTrue(cfg["use_hysteresis"])
        self.assertEqual(len(cfg["models"]), 3)

        allowed_datasets = {"Dataset501_TriALS_Venous", "Dataset502_TriALS_Venous_MW"}
        expected_ch = []
        for m in cfg["models"]:
            self.assertIn(m["dataset_name"], allowed_datasets)
            self.assertNotIn("Foundation", m["trainer_plans_cfg"])
            self.assertNotIn("TotalSeg", m["trainer_plans_cfg"])
            expected_ch.append(1 if m["input_mode"] == "raw" else 3)

        mocks = [_MockPredictor(expected_channels=c) for c in expected_ch]
        model = MySegmentation(config_path=str(cfg_path), predictors=mocks)
        raw_ct = np.full((1, 20, 24, 24), 65.0, dtype=np.float32)
        mask = model.process_image(raw_ct, {"spacing": (1.0, 0.85, 0.85)})
        self.assertEqual(mask.shape, (20, 24, 24))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(mask).tolist()), {0, 1})
        self.assertEqual(int(mask[6:12, 6:12, 6:12].sum()), 216)
        self.assertEqual(int(mask[0:2, 0:2, 0:2].sum()), 0)

    def test_docker_build_files_sync_and_compliance(self) -> None:
        """Verify root/docker Dockerfile sync, .dockerignore safety, clean requirements & verify_bundle."""
        repo_root = DOCKER_SRC.parents[1]
        root_df = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        sub_df = (repo_root / "docker" / "Dockerfile").read_text(encoding="utf-8")
        self.assertEqual(root_df, sub_df, "Root Dockerfile and docker/Dockerfile must stay identical.")
        self.assertIn("ENTRYPOINT [ \"/bin/bash\", \"/user/run.sh\" ]", root_df)
        self.assertIn("verify_bundle.py", root_df)
        self.assertIn("torch_constraint.txt", root_df)

        dockerignore = (repo_root / ".dockerignore").read_text(encoding="utf-8")
        ignore_lines = {ln.strip() for ln in dockerignore.splitlines() if ln.strip() and not ln.strip().startswith("#")}
        self.assertIn("weights_hf", ignore_lines)
        self.assertNotIn("docker/src", ignore_lines)
        self.assertNotIn("docker/src/nnUNet_results", ignore_lines)
        self.assertNotIn("src/trials_g02", ignore_lines)
        self.assertNotIn("docker/requirements.txt", ignore_lines)

        # Ensure zero banned pretrained references or leaked HF tokens in build/dependency files
        for rel in (
            "Dockerfile",
            "docker/Dockerfile",
            "requirements.txt",
            "docker/requirements.txt",
            "pyproject.toml",
            "docker/build_for_submission.sh",
            "docker/DOCKER_BUILD_GUIDE.md",
            "README.md",
        ):
            txt = (repo_root / rel).read_text(encoding="utf-8")
            low = txt.lower()
            self.assertNotIn("totalsegmentator", low, f"Banned pretrained ref in {rel}")
            self.assertNotIn("nnfoundation", low, f"Banned pretrained ref in {rel}")
            self.assertNotRegex(txt, r"hf_[A-Za-z0-9]{15,}", f"Potential HF token leak in {rel}")

        # Verify verify_bundle.py passes dry-run compliance & synthetic contract check
        import verify_bundle  # noqa: E402

        rc = verify_bundle.main(["--config", str(DOCKER_SRC / "inference_config.json"), "--skip-weights", "--skip-env-checks"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
