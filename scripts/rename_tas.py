from pathlib import Path

import xarray as xr

ROOT_DIR = Path(
    "/space/hall7/sitestore/eccc/crd/cccma/users/rpg002/data/tas_std/forecast_data"
)

OUTPUT_DIR = Path("/fs/site7/eccc/crd/cccma/users/rna002/output/inference_test_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_ENCODING_KEYS = {
    "zlib",
    "complevel",
    "shuffle",
    "fletcher32",
    "contiguous",
    "chunksizes",
    "dtype",
    "_FillValue",
    "endian",
    "szip",
    "szip_coding",
    "szip_pixels_per_block",
    "blosc",
    "blosc_shuffle",
    "zstd",
    "bzip2",
    "least_significant_digit",
    "significant_digits",
    "quantize_mode",
}

for nc_file in ROOT_DIR.rglob("*.nc"):
    try:
        with xr.open_dataset(nc_file) as ds:
            if "tas" not in ds.data_vars:
                print(f"Skipping {nc_file}: no 'tas' variable")
                continue

            ds_out = ds.rename({"tas": "tas_std"})

            encoding = {}
            for name, var in ds.variables.items():
                out_name = "tas_std" if name == "tas" else name
                encoding[out_name] = {
                    k: v for k, v in var.encoding.items() if k in VALID_ENCODING_KEYS
                }

            out_file = OUTPUT_DIR / nc_file.relative_to(ROOT_DIR)
            out_file.parent.mkdir(parents=True, exist_ok=True)

            ds_out.to_netcdf(
                out_file,
                engine="netcdf4",
                encoding=encoding,
            )

        print(f"Wrote {out_file}")

    except Exception as e:
        print(f"Failed for {nc_file}: {e}")
