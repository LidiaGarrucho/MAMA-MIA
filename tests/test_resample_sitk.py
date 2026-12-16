"""Synthetic in-memory SimpleITK unit tests for resample_sitk."""

import sys
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing import resample_sitk


def _make_synthetic_image(
    size: tuple[int, int, int], spacing: tuple[float, float, float]
) -> sitk.Image:
    """Create an in-memory 3D SimpleITK image with known size and spacing."""
    image = sitk.Image(size, sitk.sitkFloat32)
    image.SetSpacing(spacing)
    return image


class ResampleSitkAxisSpacingTest(unittest.TestCase):
    """Verify both resample_sitk branches use second-axis spacing for axis 1."""

    def test_resample_new_spacing_preserves_second_axis_extent(self) -> None:
        img = _make_synthetic_image((100, 100, 10), (0.5, 1.0, 2.0))

        out = resample_sitk(img, new_spacing=(1.0, 1.0, 1.0))

        self.assertEqual(out.GetSize(), (50, 100, 20))
        self.assertEqual(out.GetSpacing(), (1.0, 1.0, 1.0))

    def test_resample_new_size_preserves_second_axis_spacing(self) -> None:
        img = _make_synthetic_image((100, 100, 10), (0.5, 1.0, 2.0))

        out = resample_sitk(img, new_size=(100, 100, 10))

        self.assertEqual(out.GetSize(), (100, 100, 10))
        np.testing.assert_allclose(out.GetSpacing(), (0.5, 1.0, 2.0))

    def test_resample_equal_inplane_spacing_unaffected(self) -> None:
        img = _make_synthetic_image((100, 100, 10), (0.5, 0.5, 2.0))

        out_from_spacing = resample_sitk(img, new_spacing=(1.0, 1.0, 1.0))
        self.assertEqual(out_from_spacing.GetSize(), (50, 50, 20))
        self.assertEqual(out_from_spacing.GetSpacing(), (1.0, 1.0, 1.0))

        out_from_size = resample_sitk(img, new_size=(100, 100, 10))
        self.assertEqual(out_from_size.GetSize(), (100, 100, 10))
        np.testing.assert_allclose(out_from_size.GetSpacing(), (0.5, 0.5, 2.0))


if __name__ == "__main__":
    unittest.main()
