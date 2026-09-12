#!/usr/bin/env python3
"""Write the netCDF fixtures that test_netcdf_state_source.cpp reads.

The C++ test cannot write a netCDF file -- the reader opens NC_NOWRITE and
there is no writer in the component -- so the fixtures are generated at build
time by whatever interpreter on this machine has netCDF4 (see
EMULATOR_NETCDF_PYTHON in emulatorocn/tests/CMakeLists.txt).  If no such
interpreter turns up the test is simply not registered: a missing fixture
generator must not break somebody's build.

    make_netcdf_fixture.py OUTDIR

writes, into OUTDIR:

  ic_good.nc       a 3x4 (lat x lon) initial condition carrying one variable
                   per case the reader has to get right: float64, float32, an
                   integer mask, NaN, a singleton leading `time`, a singleton
                   `sample` *and* `time`, a transposed (lon, lat) variable, a
                   two-sample `time`, a 1-D variable and a char variable
  ic_xy.nc         the same grid on dimensions named y/x, written in netCDF-3
                   classic format, to check the alternate spellings are
                   recognised and that the reader copes with a classic file
  ic_nodimnames.nc the same grid on dimensions named nothing recognisable, to
                   check the trailing-two-dimensions fallback

Every value is chosen so a wrong answer is unmistakable rather than plausible:
`sst` is 100*j + i, so a transposed read or an off-by-one row is visible in the
first element, and `ssh` is in halves, which float32 holds exactly -- the point
of the float case is the float -> double plumbing, not rounding.
"""

import os
import sys

import numpy as np
from netCDF4 import Dataset

# The fixture grid: deliberately not square, so a transpose cannot pass.
NY = 3  # lat, the slow index
NX = 4  # lon, the fast index

# Where the NaNs go in `with_nan`, as (j, i).  Three of them, in three
# different rows, so a count of 3 cannot be arrived at by accident.
NAN_CELLS = [(0, 0), (1, 2), (2, 3)]


def ramp():
    """100*j + i: the value says which cell it came from."""
    j, i = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")
    return (100.0 * j + i).astype("f8")


def write_good(path):
    nc = Dataset(path, "w", format="NETCDF4")
    nc.createDimension("lat", NY)
    nc.createDimension("lon", NX)
    nc.createDimension("time", 1)
    nc.createDimension("sample", 1)
    nc.createDimension("twotimes", 2)

    lat = nc.createVariable("lat", "f8", ("lat",))
    lat[:] = np.linspace(-60.0, 60.0, NY)
    lon = nc.createVariable("lon", "f8", ("lon",))
    lon[:] = np.linspace(0.0, 270.0, NX)

    # float64, the reference case, and the memory-order probe.
    nc.createVariable("sst", "f8", ("lat", "lon"))[:] = ramp()

    # float32, which is what the real checkpoints' fields are.  Halves are
    # exact in float32, so the test can compare without a tolerance.
    ssh = np.arange(NY * NX, dtype="f8").reshape(NY, NX) * 0.5
    nc.createVariable("ssh", "f4", ("lat", "lon"))[:] = ssh

    # An integer mask: a legitimate way to write one, and it has no NaN, so it
    # is also how the test checks the fill policy is a no-op for integers.
    mask = np.ones((NY, NX), dtype="i4")
    mask[0, :] = 0
    nc.createVariable("mask_int", "i4", ("lat", "lon"))[:] = mask

    # float64 0/1, as mask_2d actually appears in the SamudrACE files.
    nc.createVariable("mask_2d", "f8", ("lat", "lon"))[:] = mask.astype("f8")

    # NaN over "land", which is how these checkpoints spell "no ocean here".
    with_nan = ramp()
    for j, i in NAN_CELLS:
        with_nan[j, i] = np.nan
    v = nc.createVariable("with_nan", "f8", ("lat", "lon"))
    v[:] = with_nan
    # Turn off netCDF4-python's auto-masking on the way in as well: we want the
    # raw NaN on disk, not a _FillValue-substituted one.
    v.set_auto_mask(False)

    # A singleton leading `time`, which is what xarray writes for a single
    # snapshot, and a singleton `sample` on top of it.
    nc.createVariable("timed", "f4", ("time", "lat", "lon"))[:] = ramp()[None, ...]
    nc.createVariable("sampled", "f8", ("sample", "time", "lat", "lon"))[:] = (
        ramp()[None, None, ...]
    )

    # The cases that must throw.
    nc.createVariable("transposed", "f8", ("lon", "lat"))[:] = ramp().T
    nc.createVariable("manytimes", "f8", ("twotimes", "lat", "lon"))[:] = np.stack(
        [ramp(), ramp() + 1000.0]
    )
    nc.createVariable("just_lat", "f8", ("lat",))[:] = np.arange(NY, dtype="f8")
    # A char variable on the right dimensions: the shape is fine, the type is
    # not, and the reader has to say so rather than read the bytes as numbers.
    nc.createVariable("label", "S1", ("lat", "lon"))

    nc.close()


def write_alt_dim_names(path, yname, xname, fmt="NETCDF4"):
    """The same grid, with the horizontal axes named something else."""
    nc = Dataset(path, "w", format=fmt)
    nc.createDimension(yname, NY)
    nc.createDimension(xname, NX)
    nc.createVariable("sst", "f8", (yname, xname))[:] = ramp()
    nc.close()


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    outdir = argv[1]
    os.makedirs(outdir, exist_ok=True)

    write_good(os.path.join(outdir, "ic_good.nc"))
    # Classic format on purpose: the reader uses the netCDF-4 inquiry calls
    # (nc_inq_dimids) and those have to work on a netCDF-3 file too, which is
    # what a lot of E3SM input data still is.
    write_alt_dim_names(
        os.path.join(outdir, "ic_xy.nc"), "y", "x", fmt="NETCDF3_CLASSIC"
    )
    # Nothing in the candidate list, so the reader has to fall back to the
    # trailing two dimensions of the first multi-dimensional variable.
    write_alt_dim_names(
        os.path.join(outdir, "ic_nodimnames.nc"), "rows_of_it", "cols_of_it"
    )

    print(f"wrote the netCDF fixtures ({NY}x{NX}) to {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
