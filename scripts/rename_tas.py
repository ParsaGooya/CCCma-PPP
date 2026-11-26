from pathlib import Path
import xarray as xr
import tempfile
import os

# rename tas instances to tas_std and use tas_std instead of height

root_dir = Path(
    "/space/hall7/sitestore/eccc/crd/cccma/users/rpg002/data/tas_std/forecast_data"
)

output_dir = Path

for nc_file in root_dir.rglob("*.nc"):
    try:
        ds = xr.open_dataset(nc_file)

        if "tas" not in ds:
            print(f"Skipping {nc_file}: no 'tas' variable")
            ds.close()
            continue

        # Preserve original encodings (compression, chunksizes, dtype, fill values, etc.)
        encoding = {name: dict(var.encoding) for name, var in ds.variables.items()}

        ds_out = ds.rename({"tas": "tas_std"})

        with tempfile.NamedTemporaryFile(
            suffix=".nc",
            dir=nc_file.parent,
            delete=False,
        ) as tmp:
            tmp_path = tmp.name

        ds_out.to_netcdf(
            tmp_path,
            engine="netcdf4",
            encoding=encoding,
        )

        ds.close()
        os.replace(tmp_path, nc_file)

        print(f"Updated {nc_file}")

    except Exception as e:
        print(f"Failed for {nc_file}: {e}")
