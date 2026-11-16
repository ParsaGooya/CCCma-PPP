import copy
import json
import logging
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path

import dacite
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from S2D4P.generic.distributed import Distributed
from S2D4P.train.dataloader import TrainDataloaderConfig
from S2D4P.inference.dataloader import InferenceDataloaderConfig

BASE_CONFIG = "scripts/integration_suite_train_config.yaml"
CONFIGS_YAML = Path(
    "/fs/site7/eccc/crd/cccma/users/rna002/S2D4P/S2D4P/configs/configs.yaml"
)

MODEL_VAR = "tas"  # must match the YAML forecast "names" entry
N_LAT, N_LON = 4, 4
INFERENCE_BATCH_SIZE = 4
MAX_BATCHES = 5  # batches actually loaded per case, to check shapes
DEFAULT_CONDITION_METHOD = "ensemble_mean"  # used if the YAML does not set one

# Each case: (name, model_start, model_end, cond_start, cond_end, expectation)
#   cond_start/cond_end = None  -> no separate condition data (model is reused)
#   expectation: "model"     -> inference inits must equal the model inits
#                "condition" -> inference inits must equal the condition inits
#                "error"     -> building the config must raise ValueError
CASES = [
    ("model_only", "1980-01-01", "2000-01-01", None, None, "model"),
    ("cond_same", "1980-01-01", "2000-01-01", "1980-01-01", "2000-01-01", "condition"),
    (
        "cond_longer",
        "1980-01-01",
        "2000-01-01",
        "1975-01-01",
        "2005-01-01",
        "condition",
    ),
    ("cond_shorter", "1980-01-01", "2000-01-01", "1985-01-01", "1995-01-01", "error"),
    ("cond_partial", "1980-01-01", "2000-01-01", "1990-01-01", "2010-01-01", "error"),
]

# [0] init frequency (model and condition), a pandas offset alias
# [1] exclusive upper bound for leads in the data; must equal profile[3] + 1
# [2] unused here (obs frequency in the training-time script); kept for parity
# [3] lead_times.end written into the config
# [4] lead unit used as lead_time_resolution
profile = ["MS", 366, "D", 365, "day"]

# ["YS", 121, "MS", 120, "month"]
# ["MS", 13, "MS", 12, "month"]
# ["MS", 366, "D", 365, "day"]

FREQ_NAMES = {"YS": "annual", "MS": "monthly", "D": "daily"}
OUTPUT_PARENT = Path("/fs/site7/eccc/crd/cccma/users/rna002/output")
BASE_DIR = OUTPUT_PARENT / (
    f"inference_time_validation_model_condition_"
    f"{FREQ_NAMES[profile[0]]}_init_{profile[3]}"
)
DATA_DIR = BASE_DIR / "data"  # dummy netCDF files
OUTPUT_ROOT = BASE_DIR / "cases"  # one output folder per case


def expected_init_times(start: str, end: str) -> pd.DatetimeIndex:
    """Init times a dataset with these dates contains. Independent of the library."""
    return pd.date_range(start, end, freq=profile[0])


def make_forecast_like(start: str, end: str, seed: int) -> xr.Dataset:
    """Build dummy data with dims (time, lead_time, lat, lon)."""
    init_times = expected_init_times(start, end)
    lead_times = np.arange(1, profile[1])
    data = np.random.default_rng(seed).normal(
        size=(len(init_times), len(lead_times), N_LAT, N_LON)
    )
    return xr.Dataset(
        {MODEL_VAR: (("time", "lead_time", "lat", "lon"), data)},
        coords={
            "time": init_times,
            "lead_time": lead_times,
            "lat": np.linspace(-45, 45, N_LAT),
            "lon": np.linspace(0, 90, N_LON),
        },
    )


def generate_cases() -> dict:
    """Write the model and (where configured) condition netCDF files for every case."""
    case_dirs = {}
    for name, m_start, m_end, c_start, c_end, _ in CASES:
        case_dir = DATA_DIR / name
        if case_dir.exists():
            shutil.rmtree(case_dir)  # the library globs *.nc, so no stale files
        model_dir = case_dir / "forecast"
        model_dir.mkdir(parents=True)
        model_ds = make_forecast_like(m_start, m_end, seed=0)
        model_ds.to_netcdf(model_dir / f"{name}_model.nc")
        msg = f"[{name}] model: {len(model_ds.time)} init steps"

        if c_start is not None:
            cond_dir = case_dir / "condition"
            cond_dir.mkdir(parents=True)
            cond_ds = make_forecast_like(c_start, c_end, seed=2)
            cond_ds.to_netcdf(cond_dir / f"{name}_condition.nc")
            msg += f", condition: {len(cond_ds.time)} init steps"
        else:
            msg += ", condition: none (model reused)"

        print(msg)
        case_dirs[name] = case_dir
    return case_dirs


def set_lead_time_resolution(value: str) -> None:
    """Override the library's lead_time_resolution in every loaded S2D4P module."""
    for mod in list(sys.modules.values()):
        name = getattr(mod, "__name__", "") or ""
        if not name.startswith("S2D4P"):
            continue
        if hasattr(mod, "lead_time_resolution"):
            mod.lead_time_resolution = value
        for obj in list(vars(mod).values()):
            if isinstance(obj, type) and hasattr(obj, "lead_time_resolution"):
                obj.lead_time_resolution = value


def write_case_config(case_dir: Path, out_dir: Path, has_condition: bool) -> Path:
    """Write the per-case config: model + optional condition, no reference (obs)."""
    with open(BASE_CONFIG) as f:
        cfg = yaml.safe_load(f)
    dataset = cfg["train_loader"]["dataset"]

    dataset["forecast"]["paths"] = str(case_dir / "forecast")
    dataset["forecast"]["rename_dict"] = {}  # dummy data already uses 'time'
    dataset["lead_times"]["end"] = profile[3]

    dataset.pop("reference", None)  # no observations in these cases
    if not dataset.get("condition_method"):
        dataset["condition_method"] = DEFAULT_CONDITION_METHOD

    if has_condition:
        # Same layout as the forecast section, pointing at the condition files.
        condition = copy.deepcopy(dataset["forecast"])
        condition["paths"] = str(case_dir / "condition")
        condition["ensemble_mean"] = True  # required for ensemble_mean conditioning
        dataset["condition"] = condition
    else:
        dataset.pop("condition", None)

    cfg_path = out_dir / "config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg_path


def setup_logging(log_file: Path) -> logging.Logger:
    """Send logs to a per-case file and to the console."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    for h in (logging.FileHandler(log_file, mode="w"), logging.StreamHandler()):
        h.setFormatter(fmt)
        root.addHandler(h)
    root.setLevel(logging.INFO)
    return logging.getLogger(__name__)


def _time_range(index: pd.DatetimeIndex) -> list:
    return [str(index[0]), str(index[-1])] if len(index) else []


def validate_inference_case(
    case: tuple, cfg_path: Path, out_dir: Path, distributed: Distributed
) -> dict:
    """Build the inference loader for one case and compare it with the expectation."""
    name, m_start, m_end, c_start, c_end, expectation = case
    set_lead_time_resolution(profile[4])

    # Copy of the library config with the lead_time_resolution this run used
    with open(CONFIGS_YAML) as f:
        lib_config = yaml.safe_load(f)
    lib_config["lead_time_resolution"] = profile[4]
    with open(out_dir / "configs.yaml", "w") as f:
        yaml.safe_dump(lib_config, f, sort_keys=False)

    logger = setup_logging(out_dir / "inference_validation.log")
    logger.info(f"INFERENCE TIME VALIDATION: {name}")
    logger.info(f"Model: {m_start} to {m_end}")
    logger.info(
        f"Condition: {f'{c_start} to {c_end}' if c_start else 'none (model reused)'}"
    )
    logger.info(f"Expectation: {expectation}")

    report = {
        "timestamp": datetime.now().isoformat(),
        "case": name,
        "model_range": [m_start, m_end],
        "condition_range": [c_start, c_end] if c_start else None,
        "expectation": expectation,
    }

    with open(cfg_path) as f:
        cfg_dict = yaml.safe_load(f)

    # build the configs; for "error" cases this is where it must fail
    try:
        train_loader = dacite.from_dict(
            data_class=TrainDataloaderConfig,
            data=cfg_dict["train_loader"],
            config=dacite.Config(strict=False),
        )
        inf = InferenceDataloaderConfig(batch_size=INFERENCE_BATCH_SIZE)
        inf.read_configs_from_train(train_loader)
    except Exception as e:
        if expectation != "error":
            raise
        rejected_correctly = isinstance(e, ValueError) and "Condition data" in str(e)
        report.update(
            {
                "config_rejected": True,
                "error": f"{type(e).__name__}: {e}",
                "checks": {"rejected_for_condition_coverage": rejected_correctly},
                "passed": rejected_correctly,
            }
        )
        logger.info(f"Config rejected: {type(e).__name__}: {e}")
        return _finish(report, out_dir, logger)

    if expectation == "error":
        report.update(
            {
                "config_rejected": False,
                "checks": {"rejected_for_condition_coverage": False},
                "passed": False,
            }
        )
        logger.error("Config was accepted but should have been rejected")
        return _finish(report, out_dir, logger)

    # build the loader
    prep_dir = out_dir / "preprocessing_pipeline"
    if prep_dir.exists():
        shutil.rmtree(prep_dir)  # never reuse preprocessors fitted on older data
    inf.setup_distributed(train_loader, distributed, load_path=prep_dir)
    loader = inf.build_inference_loader(return_spatial_mask=False)
    logger.info("Inference loader built")

    # expectation, computed from the case dates only
    if expectation == "condition":
        expected_inits = expected_init_times(c_start, c_end)
    else:
        expected_inits = expected_init_times(m_start, m_end)
    expected_leads = list(range(1, profile[3] + 1))
    expected_samples = len(expected_inits) * len(expected_leads)

    # what the library does
    ds_cfg = inf.dataset_config
    coords = loader.dataset.sample_coords  # one entry per (init, lead) sample
    sample_inits = pd.DatetimeIndex(np.unique(coords[ds_cfg.init_time_dim]))
    sample_leads = [int(x) for x in np.unique(coords[ds_cfg.lead_time_dim])]
    available_inits = pd.DatetimeIndex(inf.available_times).sort_values()
    n_samples = len(loader.dataset)

    # load a few batches to check tensor shapes
    n_batches = 0
    input_shapes = set()
    for batch in loader:
        n_batches += 1
        input_shapes.add(tuple(batch.input.shape[1:]))
        if n_batches >= MAX_BATCHES:
            break

    uses_condition_only = ds_cfg.forecast is None and ds_cfg.condition is not None
    checks = {
        "available_times_match_expected": available_inits.equals(expected_inits),
        "sampled_inits_match_expected": sample_inits.equals(expected_inits),
        "sampled_leads_match_expected": sample_leads == expected_leads,
        "sample_count_is_inits_times_leads": n_samples == expected_samples,
        "input_source_as_expected": uses_condition_only == (expectation == "condition"),
        "single_input_shape": len(input_shapes) == 1,
    }

    missing = expected_inits.difference(sample_inits)
    extra = sample_inits.difference(expected_inits)
    report.update(
        {
            "inference_input_source": "condition" if uses_condition_only else "model",
            "expected_init_count": len(expected_inits),
            "expected_init_range": _time_range(expected_inits),
            "actual_init_count": len(sample_inits),
            "actual_init_range": _time_range(sample_inits),
            "missing_inits": [str(t) for t in missing[:10]],
            "unexpected_inits": [str(t) for t in extra[:10]],
            "lead_times_count": len(sample_leads),
            "lead_times_range": [sample_leads[0], sample_leads[-1]]
            if sample_leads
            else [],
            "expected_samples": expected_samples,
            "samples": n_samples,
            "batches_checked": n_batches,
            "input_shape": [list(s) for s in sorted(input_shapes)],
            "checks": checks,
            "passed": all(checks.values()),
        }
    )

    logger.info(f"Inference input source: {report['inference_input_source']}")
    logger.info(f"Expected inits: {len(expected_inits)} {_time_range(expected_inits)}")
    logger.info(f"Actual inits:   {len(sample_inits)} {_time_range(sample_inits)}")
    logger.info(f"Samples: {n_samples} (expected {expected_samples})")
    return _finish(report, out_dir, logger)


def _finish(report: dict, out_dir: Path, logger: logging.Logger) -> dict:
    """Log the checks and write the per-case report."""
    for check, ok in report["checks"].items():
        logger.info(f"   {'ok  ' if ok else 'FAIL'} {check}")
    logger.info("PASSED" if report["passed"] else "FAILED")
    with open(out_dir / "inference_validation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    """Generate all dummy cases, then validate the inference loader for each."""
    case_dirs = generate_cases()
    distributed = Distributed.get_instance()
    summary = {}
    try:
        for case in CASES:
            name = case[0]
            out_dir = OUTPUT_ROOT / name
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== {name} ===")
            try:
                cfg_path = write_case_config(
                    case_dirs[name], out_dir, has_condition=case[3] is not None
                )
                summary[name] = validate_inference_case(
                    case, cfg_path, out_dir, distributed
                )
            except Exception as e:
                print(f"[{name}] failed: {type(e).__name__}: {e}")
                traceback.print_exc()
                summary[name] = {
                    "expectation": case[5],
                    "passed": False,
                    "error": f"{type(e).__name__}: {e}",
                }
    finally:
        distributed.cleanup()

    print("\n=== summary ===")
    for name, r in summary.items():
        line = f"{name:14s} {'PASS' if r.get('passed') else 'FAIL'}  expect={r['expectation']}"
        if "actual_init_range" in r:
            line += f"  inits={r['actual_init_count']} {r['actual_init_range']}"
        elif r.get("config_rejected"):
            line += "  config rejected"
        elif "error" in r:
            line += f"  {r['error']}"
        print(line)

    all_passed = all(r.get("passed") for r in summary.values())
    print(f"all cases passed: {'yes' if all_passed else 'NO'}")
    with open(BASE_DIR / "summary.json", "w") as f:
        json.dump({"all_passed": all_passed, "cases": summary}, f, indent=2)


if __name__ == "__main__":
    main()
