"""Regression checks against the original disk-model inference workflow."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

import disk_models
from disk_models import DiskModels, DiskParameters


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("reference_cells.json")
        cls.reference = json.loads(path.read_text(encoding="utf-8"))
        cls.disk = DiskParameters(**cls.reference["disk"])
        cls.models = DiskModels(device="cpu")

    def test_bundled_weights(self):
        assets = Path(disk_models.__file__).parent / "assets"
        manifest = json.loads((assets / "manifest.json").read_text("utf-8"))
        for spec in manifest["models"].values():
            with (assets / spec["checkpoint"]).open("rb") as source:
                self.assertEqual(
                    hashlib.file_digest(source, "sha256").hexdigest(),
                    spec["sha256"],
                )

    def test_time_conversion_and_sequence(self):
        orbits = self.disk.percent_to_orbits(2.0)
        self.assertAlmostEqual(orbits, 56.588424210451684)
        self.assertAlmostEqual(self.disk.orbits_to_percent(orbits), 2.0)
        with patch.object(self.models, "predict") as predict:
            frames = self.models.sequence(
                self.disk, start=10, end=40, num_snapshots=4, unit="orbits"
            )
            predict.assert_not_called()
            self.assertEqual(len(list(frames)), 4)
            expected_times = (10, 20, 30, 40)
            for call, expected in zip(predict.call_args_list, expected_times):
                self.assertEqual(call.args, (self.disk, expected))
                self.assertEqual(call.kwargs, {"unit": "orbits"})
        for start, end, count in ((2, 1, 2), (1, 2, 1), (1, 2, 0)):
            with self.assertRaises(ValueError):
                list(self.models.sequence(
                    self.disk, start=start, end=end, num_snapshots=count
                ))

    def test_maps_and_fits(self):
        percent = self.reference["viscous_percent"]
        snap = self.models.predict(self.disk, percent)
        rows, cols = np.array(self.reference["indices"]).T
        with tempfile.TemporaryDirectory() as directory:
            path = snap.write_fits(Path(directory) / "snapshot.fits")
            with fits.open(path, checksum=True) as hdus:
                hdus.verify("exception")
                for hdu in hdus:
                    self.assertEqual(hdu.verify_checksum(), 1)
                self.assertEqual(hdus[0].header["Q"], self.disk.planet_mass)
                self.assertAlmostEqual(hdus[0].header["ORBITS"], snap.orbits)
                self.assertEqual(hdus["VA"].header["VAFRAME"], "corrected")
                for name in ("log10_sigma", "vr", "va"):
                    values = snap.maps[name]
                    self.assertEqual(values.shape, (381, 1143))
                    self.assertTrue(np.isfinite(values).all())
                    np.testing.assert_allclose(
                        values[rows, cols], self.reference[name],
                        rtol=2e-5, atol=2e-6,
                    )
                    np.testing.assert_array_equal(hdus[name].data, values)
                for name, axis in (("RADIUS", snap.radius),
                                   ("R_CENTER", snap.radius_center),
                                   ("THETA", snap.theta)):
                    np.testing.assert_array_equal(hdus[name].data, axis)
            with self.assertRaises(FileExistsError):
                snap.write_fits(path)
            snap.write_fits(path, overwrite=True)

    def test_native_rotating_velocity(self):
        models = DiskModels(fields="va", device="cpu", va_frame="rotating")
        orbits = self.disk.percent_to_orbits(self.reference["viscous_percent"])
        snap = models.predict(self.disk, orbits, unit="orbits")
        self.assertEqual(list(snap.maps), ["va"])
        rows, cols = np.array(self.reference["indices"]).T
        np.testing.assert_allclose(
            snap.maps["va"][rows, cols], self.reference["va_rotating"],
            rtol=2e-5, atol=2e-6,
        )


if __name__ == "__main__":
    unittest.main()
