"""Disk parameters, time conventions and analytic initial velocities."""

import math
from dataclasses import dataclass

import numpy as np


def validate_time(value):
    """Require a finite, nonnegative time in either supported unit."""
    if not math.isfinite(value) or value < 0:
        raise ValueError("Time must be finite and nonnegative.")


@dataclass(frozen=True)
class DiskParameters:
    """Dimensionless viscosity, aspect ratio and planet/star mass ratio."""

    alpha: float
    h0: float
    planet_mass: float

    def __post_init__(self):
        for name in ("alpha", "h0", "planet_mass"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

    def orbits_to_percent(self, orbits):
        """Convert planetary orbits to percent of the viscous time."""
        validate_time(orbits)
        return orbits * (200.0 * math.pi * self.alpha * self.h0**2)

    def percent_to_orbits(self, percent):
        """Convert percent of the viscous time to planetary orbits."""
        validate_time(percent)
        return percent / (200.0 * math.pi * self.alpha * self.h0**2)

    def initial_vr(self, radius):
        """Fung radial velocity at the stored radial interfaces."""
        alpha, h0, mass = np.float32([self.alpha, self.h0, self.planet_mass])
        return -1.5 * alpha * h0**2 * np.sqrt((1.0 + mass) / radius)

    def initial_va(self, radius_center):
        """Fung azimuthal velocity at cell centers in the rotating frame."""
        h0, mass = np.float32([self.h0, self.planet_mass])
        pressure = np.maximum(1.0 - 1.5 * h0**2, 0.0)
        return np.sqrt(1.0 + mass) * (
            np.sqrt(pressure / radius_center) - radius_center
        )
