"""Inference on the bundled FARGO3D polar grid."""

import json
import operator
import warnings
from pathlib import Path

import numpy as np
import torch

from .network import TriDeepONet
from .physics import DiskParameters, validate_time
from .snapshot import Snapshot


_ASSETS = Path(__file__).resolve().parent / "assets"
_FIELDS = ("log10_sigma", "vr", "va")


def _scaled(values, lower, upper):
    """Use the midpoint and arithmetic order used during training."""
    return (values - (lower + upper) / 2.0) / (upper - lower) * 2.0


def _positive_count(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer.")
    count = operator.index(value)
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return count


class DiskModels:
    """Load the selected best checkpoints once for one or more disks."""

    def __init__(
        self, fields=_FIELDS, *, device=None, chunk_size=8192,
        va_frame="corrected",
    ):
        if isinstance(fields, str):
            fields = (fields,)
        fields = tuple(fields)
        if not fields or len(set(fields)) != len(fields):
            raise ValueError("Select at least one field, each only once.")
        if set(fields).difference(_FIELDS):
            raise ValueError(f"Supported fields are {_FIELDS}.")
        if va_frame not in ("corrected", "rotating"):
            raise ValueError("va_frame must be 'corrected' or 'rotating'.")
        self.va_frame = va_frame
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.chunk_size = _positive_count(chunk_size, "chunk_size")
        manifest = json.loads((_ASSETS / "manifest.json").read_text("utf-8"))
        self.parameter_ranges = manifest["parameter_ranges"]
        self.time_fraction_range = manifest["time_fraction_range"]
        with np.load(_ASSETS / "polar_grid.npz", allow_pickle=False) as grid:
            self.radius = grid["radius"]
            self.radius_center = grid["radius_center"]
            self.theta = grid["theta"]
        for axis in (self.radius, self.radius_center, self.theta):
            axis.setflags(write=False)

        radius = torch.tensor(self.radius)
        angle = torch.tensor(self.theta)
        radial, azimuth = torch.meshgrid(radius, angle, indexing="ij")
        spatial = torch.stack(
            (
                _scaled(radial, float(radius[0]), float(radius[-1])),
                azimuth.sin(), azimuth.cos(),
            ),
            dim=-1,
        )
        self._spatial = spatial.reshape(-1, 3).to(self.device)
        self._models = {}
        self._source_runs = {}
        for field in fields:
            spec = manifest["models"][field]
            model = TriDeepONet(**spec["architecture"])
            weights = torch.load(
                _ASSETS / spec["checkpoint"], weights_only=True,
                map_location="cpu",
            )
            model.load_state_dict(weights)
            self._models[field] = model.eval().to(self.device)
            self._source_runs[field] = spec["source_run"]

    @torch.inference_mode()
    def predict(self, disk: DiskParameters, time, *, unit="viscous_percent"):
        """Predict a full snapshot at a percent viscous time or orbit count."""
        validate_time(time)
        if unit == "viscous_percent":
            percent, orbits = float(time), disk.percent_to_orbits(time)
        elif unit == "orbits":
            percent, orbits = disk.orbits_to_percent(time), float(time)
        else:
            raise ValueError("unit must be 'viscous_percent' or 'orbits'.")
        fraction = percent / 100.0
        domain = dict(self.parameter_ranges)
        domain["time_fraction"] = self.time_fraction_range
        for name, (low, high) in domain.items():
            value = getattr(disk, name, fraction)
            if not low <= value <= high:
                warnings.warn(
                    f"{name}={value:g} outside [{low:g}, {high:g}]; "
                    "the prediction is an extrapolation.", stacklevel=2,
                )

        branch = torch.tensor(
            [[disk.alpha, disk.h0, disk.planet_mass]],
            dtype=torch.float32, device=self.device,
        )
        features = {
            name: model.branch_net(branch)
            for name, model in self._models.items()
        }
        scaled_time = _scaled(
            torch.tensor(fraction, dtype=torch.float32),
            *self.time_fraction_range,
        ).item()
        shape = (len(self.radius), len(self.theta))
        maps = {
            name: np.empty(shape, dtype=np.float32) for name in self._models
        }
        for offset in range(0, len(self._spatial), self.chunk_size):
            spatial = self._spatial[offset:offset + self.chunk_size]
            time_column = spatial.new_full((len(spatial), 1), scaled_time)
            coords = torch.cat((spatial, time_column), dim=1)
            for name, model in self._models.items():
                values = model(features[name], coords)
                maps[name].reshape(-1)[offset:offset + len(spatial)] = (
                    values.cpu().numpy()
                )
        if "vr" in maps:
            maps["vr"] += disk.initial_vr(self.radius)[:, None]
        if "va" in maps:
            maps["va"] += disk.initial_va(self.radius_center)[:, None]
            if self.va_frame == "corrected":
                maps["va"] += self.radius[:, None]
        return Snapshot(
            disk, percent, orbits, self.va_frame, self.radius,
            self.radius_center, self.theta, maps, self._source_runs.copy(),
        )

    def sequence(
        self, disk: DiskParameters, *, start, end, num_snapshots,
        unit="viscous_percent",
    ):
        """Yield equally spaced snapshots, including both time endpoints."""
        count = _positive_count(num_snapshots, "num_snapshots")
        validate_time(start)
        validate_time(end)
        if end < start:
            raise ValueError("end must be greater than or equal to start.")
        if count == 1 and start != end:
            raise ValueError("For one snapshot set start equal to end.")
        for time in np.linspace(start, end, count):
            yield self.predict(disk, float(time), unit=unit)
