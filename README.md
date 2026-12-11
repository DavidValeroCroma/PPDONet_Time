# Temporal PPDONet disk models

Predict how a planet shapes the gas in a two-dimensional protoplanetary disk.
Three pretrained neural operators return a surface-density map and both
velocity components on the original FARGO3D polar grid. A disk is specified by
its viscosity, aspect ratio and planet-to-star mass ratio. Query any supported
time directly, or generate a sequence for the same disk.

The package includes the **Sigma**, **Vr_Vr0** and **Va_Va0** best checkpoints,
their network architectures, the exact spatial coordinates and the time
normalization used for inference. After installation, predictions run offline
on a CPU or a CUDA GPU. The training dataset is unnecessary for inference.

## Install

From the directory containing this README, run

```bash
conda env create -f environment.yml
conda activate ppdonet-disk-models
python -m pip install --no-build-isolation -e .
jupyter lab disk_model_examples.ipynb
```

With an existing Python 3.11+ environment, `python -m pip install ".[notebook]"`
installs the library and tutorial dependencies. Use `python -m pip install .`
for the inference library alone.

## Predict one snapshot

```python
from disk_models import DiskModels, DiskParameters

disk = DiskParameters(alpha=0.01, h0=0.075, planet_mass=0.001)
models = DiskModels()
snapshot = models.predict(disk, time=2.0, unit="viscous_percent")
print(snapshot.orbits, snapshot.maps["vr"].shape)
snapshot.write_fits("outputs/single.fits")
```

Here `2.0` means **2%** of the viscous time. It corresponds to about **56.6
planetary orbits** for this disk. Each float32 map has shape
`(381, 1143)` in NumPy, indexed by radial row and azimuthal column.
To load a single checkpoint, for example, use
`DiskModels(fields=("va",), va_frame="rotating")`. To force CPU inference
use `device="cpu"`. Reduce `chunk_size` from its default of 8192 to lower
peak inference memory while retaining the full resolution.

## Generate a time series

```python
frames = models.sequence(
    disk, start=1.0, end=3.0, num_snapshots=5, unit="viscous_percent"
)
for index, frame in enumerate(frames):
    frame.write_fits(f"outputs/series/snapshot_{index:03d}.fits")
```

This generates 1, 1.5, 2, 2.5 and 3% for the same disk. Frames are yielded
one at a time. Set `unit="orbits"` to specify both endpoints in orbits. Both
endpoints are included. For a one-frame sequence use equal endpoints, or
call `predict` directly. Existing FITS files are protected by default. Pass
`overwrite=True` to replace a file.

The training convention relates viscous fraction $f_\nu$ and orbit count
$N$ through $f_\nu=2\pi\alpha h_0^2 N$. For example, these times identify
the same snapshot (up to floating-point precision).

```python
orbits = disk.percent_to_orbits(2.0)
percent = disk.orbits_to_percent(orbits)
snapshot = models.predict(disk, time=orbits, unit="orbits")
```

## Fields and velocity conventions

| Python key / FITS extension | Quantity in simulation code units |
| --- | --- |
| `log10_sigma` / `LOG10_SIGMA` | Base-10 logarithm of surface density. Use `10.0 ** snapshot.maps["log10_sigma"]` for linear density. |
| `vr` / `VR` | Full radial velocity. The Vr_Vr0 prediction is added to the analytic initial radial velocity at each stored radius. The inner-boundary velocity is retained. |
| `va` / `VA` | Full azimuthal velocity. The Va_Va0 prediction is added to the initial rotating-frame profile. The default `va_frame="corrected"` then adds the stored radius, following the project's reporting convention. The Keplerian component is retained. |

For direct comparison to a native FARGO3D azimuthal velocity map, choose
`va_frame="rotating"` when constructing `DiskModels`. Both frame choices
restore the initial profile. With $q=M_p/M_\star$, the initial profiles are

$$
v_{r,0}(r)=-\tfrac32\alpha h_0^2\sqrt{(1+q)/r},
\qquad
v_{\theta,0}(r_c)=\sqrt{1+q}\left[\sqrt{(1-1.5h_0^2)/r_c}-r_c\right].
$$

Here $r$ is the stored left radial interface and $r_c$ the midpoint of
neighboring interfaces. The azimuthal baseline uses $r_c$. The optional
frame correction uses $+r$ exactly as in the evaluation notebook. Velocities
are in simulation code units and radii are in units of the planet's orbital
radius. The azimuthal grid is the simulation grid in both velocity conventions.

## Read a FITS snapshot

```python
from astropy.io import fits

with fits.open("outputs/single.fits", checksum=True) as hdus:
    print(hdus[0].header["ORBITS"], hdus["VA"].header["VAFRAME"])
    log_density = hdus["LOG10_SIGMA"].data.copy()
    radius = hdus["RADIUS"].data.copy()
    theta = hdus["THETA"].data.copy()
```

The primary header records `ALPHA`, `H0`, `Q`, `VISCPCT` and `ORBITS`.
Each selected map has its own named image extension and model run identifier.
`RADIUS`, `R_CENTER` and `THETA` store the exact one-dimensional coordinates.
FITS axis 1 is azimuth in radians and axis 2 is radial index. Use the radius
vector when plotting or integrating because the radial spacing is logarithmic.
The tutorial plots all three fields and reads a time series back from disk.

## Training domain and interpretation

| Input | Meaning | Range in the source training partition, rounded |
| --- | --- | --- |
| `alpha` | Shakura–Sunyaev viscosity | 0.0004131–0.09998 |
| `h0` | Disk aspect ratio | 0.05004–0.09997 |
| `planet_mass` | Dimensionless planet/star mass ratio $q$ | 0.00005270–0.0019997 |
| `time` with `unit="viscous_percent"` | Percent of viscous time, global normalization interval | 0.007747–31.67345 |

The models were developed using 1,024 FARGO3D runs, with 717 runs for fitting,
102 for validation and 205 for testing. Each run samples its own times. The
table gives marginal limits and does not imply uniform coverage of every disk
and time combination. The library warns when inputs cross the bundled limits.
Orbit zero lies outside the time domain. The analytical initial profiles above
are part of the velocity reconstruction at every time.

On the 13,090 held-out snapshots, the mean of the full-grid, per-snapshot
absolute errors (MAE) was 0.00469 dex for log density and 0.000448 in code
velocity units for reconstructed radial velocity. The corresponding azimuthal
MAE was 0.000483 in the frame-corrected, Keplerian-subtracted evaluation
space. Subtracting the same known radial profile from truth and prediction
preserves their pointwise differences.

The design builds on Mao et al.'s steady-state PPDONet. These temporal
checkpoints add a time coordinate to the operator so that snapshots can be
queried independently. [PPDONet paper](https://arxiv.org/abs/2305.11111)

## Verify the release

The [asset manifest](disk_models/assets/manifest.json) lists the original run
names, learned targets, architecture settings and SHA-256 hashes. Run
`python -m unittest discover -s tests -v` to check the bundled weights, time
conversions, field reconstruction and FITS output. The regression check uses
reference cells from the original inference workflow, including the inner
boundary and outer disk.

## License

The MIT License covers the source code, documentation and all three bundled
pretrained model checkpoints (Sigma, Vr_Vr0 and Va_Va0). [License](LICENSE)
