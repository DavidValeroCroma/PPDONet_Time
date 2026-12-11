"""A full polar-grid snapshot and its FITS representation."""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from .physics import DiskParameters


@dataclass
class Snapshot:
    """Selected float32 maps indexed as [radius, theta], in code units."""

    disk: DiskParameters
    viscous_percent: float
    orbits: float
    va_frame: str
    radius: np.ndarray
    radius_center: np.ndarray
    theta: np.ndarray
    maps: dict[str, np.ndarray]
    source_runs: dict[str, str]

    def write_fits(self, path, *, overwrite=False):
        """Save one multi-extension FITS file and return its path."""
        path = Path(path)
        if path.suffix.lower() != ".fits":
            raise ValueError("Use the .fits extension for a snapshot.")
        path.parent.mkdir(parents=True, exist_ok=True)
        primary = fits.PrimaryHDU()
        primary.header["ALPHA"] = (self.disk.alpha, "Viscosity parameter")
        primary.header["H0"] = (self.disk.h0, "Disk aspect ratio")
        primary.header["Q"] = (self.disk.planet_mass, "Planet/star mass ratio")
        primary.header["VISCPCT"] = (self.viscous_percent, "100 * t / t_nu")
        primary.header["ORBITS"] = (self.orbits, "Planetary orbital periods")
        hdus = [primary]
        for name, values in self.maps.items():
            image = fits.ImageHDU(values, name=name.upper())
            image.header["BUNIT"] = (
                "dex" if name == "log10_sigma" else "code_velocity"
            )
            image.header["MODEL"] = self.source_runs[name]
            image.header["AXIS1"] = ("THETA", "Coordinate extension, radians")
            image.header["AXIS2"] = ("RADIUS", "Stored grid, in planet radii")
            if name == "va":
                image.header["VAFRAME"] = self.va_frame
                image.header["VAFORM"] = (
                    "v_rot + r" if self.va_frame == "corrected" else "v_rot"
                )
            hdus.append(image)
        for name, values, unit in (
            ("RADIUS", self.radius, "r_p"),
            ("R_CENTER", self.radius_center, "r_p"),
            ("THETA", self.theta, "rad"),
        ):
            axis = fits.ImageHDU(values, name=name)
            axis.header["BUNIT"] = unit
            hdus.append(axis)

        # Publish only complete files, even if two writers choose one name.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary_path = Path(tmp.name)
        try:
            fits.HDUList(hdus).writeto(
                temporary_path, checksum=True, overwrite=True
            )
            if overwrite:
                os.replace(temporary_path, path)
            else:
                os.link(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return path
