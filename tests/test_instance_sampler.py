"""Unit tests for lesion-instance foreground patch sampler."""

from __future__ import annotations

import unittest
import numpy as np

from trials_g02.nnunet_ext.instance_sampler import (
    CaseInstanceIndex,
    compute_instance_probs,
    extract_lesion_instances,
)


class TestInstanceSampler(unittest.TestCase):
    def test_dust_filtering_and_weight_clipping(self) -> None:
        seg = np.zeros((40, 40, 40), dtype=np.uint8)
        seg[0, 0, 0] = 1  # 1-voxel dust (1 mm^3 < 10 mm^3) -> should be filtered out
        seg[5:8, 5:8, 5:8] = 1  # small real lesion: 27 mm^3
        seg[20:36, 20:36, 20:36] = 1  # large lesion: 4096 mm^3

        insts = extract_lesion_instances(seg, spacing_zyx=(1.0, 1.0, 1.0), min_volume_mm3=10.0)
        self.assertEqual(len(insts), 2)
        vols = sorted(i.volume_mm3 for i in insts)
        self.assertEqual(vols, [27.0, 4096.0])

        p_unif = compute_instance_probs(vols, mode="uniform")
        np.testing.assert_allclose(p_unif, [0.5, 0.5])

        p_vol = compute_instance_probs(vols, mode="inv_sqrt_vol", v_median_mm3=1532.0, clip_range=(1.0 / 3.0, 3.0))
        self.assertAlmostEqual(float(p_vol.sum()), 1.0)
        # Small lesion must get strictly higher sampling probability than large lesion (up to 9x max ratio)
        self.assertGreater(p_vol[0], p_vol[1])

    def test_case_index_samples_small_lesion_frequently(self) -> None:
        seg = np.zeros((40, 40, 40), dtype=np.uint8)
        seg[4:7, 4:7, 4:7] = 1  # 27 mm^3 (<100)
        seg[18:34, 18:34, 18:34] = 1  # 4096 mm^3 (1k-10k)

        idx = CaseInstanceIndex(mode="inv_sqrt_vol", v_median_mm3=1532.0)
        n = idx.register_case("case_0", seg, spacing_zyx=(1.0, 1.0, 1.0))
        self.assertEqual(n, 2)

        rng = np.random.default_rng(123)
        for _ in range(500):
            coord = idx.sample_voxel("case_0", rng=rng)
            self.assertIsNotNone(coord)
            assert coord is not None
            self.assertEqual(int(seg[coord[0], coord[1], coord[2]]), 1)

        # Under voxel-uniform sampling, 27/(27+4096)=0.65% hits; under inv_sqrt_vol > 75% hits!
        self.assertGreater(idx.bucket_hits["<100"], 350)


if __name__ == "__main__":
    unittest.main()
