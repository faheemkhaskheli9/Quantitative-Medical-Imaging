import unittest

import numpy as np

from qmi.geometry import Volume
from qmi.phantoms import phantom
from qmi.preprocessing import resample, threshold_largest
from qmi.quantification import centroid_mm, compare_masks, volume_ml


class GeometryTests(unittest.TestCase):
    def test_voxel_volume_and_centroid(self):
        mask = np.zeros((4, 4, 4), bool)
        mask[1, 2, 3] = True
        a = np.diag([-2., 3., 4., 1.])
        a[:3, 3] = [5, 1, -2]
        v = Volume(mask, a)
        self.assertAlmostEqual(volume_ml(v), .024)
        np.testing.assert_allclose(centroid_mm(v), [3, 7, 10])

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            Volume(np.zeros((2, 2, 2)), np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            Volume(np.zeros((2, 2, 2)), np.eye(4), units="unknown")

    def test_empty_masks_are_flagged(self):
        v = Volume(np.zeros((3, 3, 3)), np.eye(4))
        self.assertIsNone(centroid_mm(v))
        self.assertIsNone(compare_masks(v, v)["dice"])
        self.assertIsNone(compare_masks(v, v)["relative_error"])

    def test_identity_resample_and_threshold(self):
        image, mask, analytic = phantom("sphere", (20, 20, 20), (1, 1, 1),
                                       "identity", (4, 4, 4))
        restored = resample(mask, mask.data.shape, mask.affine, is_mask=True)
        result = compare_masks(mask, restored)
        self.assertEqual(result["dice"], 1.0)
        self.assertEqual(result["hd95_boundary_centers_mm"], 0.0)
        self.assertAlmostEqual(analytic, 4 * np.pi * 64 / 3000)
        self.assertEqual(compare_masks(mask, threshold_largest(image))["dice"], 1.0)

    def test_world_flip_resampling(self):
        mask = np.zeros((4, 4, 4), bool)
        mask[0, 1, 2] = True
        v = Volume(mask, np.eye(4))
        target = np.eye(4)
        target[0, 0], target[0, 3] = -1, 3
        out = resample(v, mask.shape, target, is_mask=True)
        self.assertTrue(out.data[3, 1, 2])
        np.testing.assert_allclose(centroid_mm(v), centroid_mm(out))
        with self.assertRaises(ValueError):
            compare_masks(v, out)

    def test_exact_equal_dice_different_measurement_error(self):
        a = np.zeros((6, 6, 6), bool)
        a[1:3, 1:3, 1:4] = True
        b, c = a.copy(), a.copy()
        b[1, 1:3, 1:3] = False
        c[3, 1:3, 1:4] = True
        v = Volume(a, np.eye(4))
        rb, rc = compare_masks(v, Volume(b, v.affine)), compare_masks(v, Volume(c, v.affine))
        self.assertAlmostEqual(rb["dice"], rc["dice"])
        self.assertLess(rb["signed_error_ml"], 0)
        self.assertGreater(rc["signed_error_ml"], 0)
