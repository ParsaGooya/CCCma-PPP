import csv
import logging
import shutil
import traceback
import warnings
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime
from importlib import import_module
from pathlib import Path

import yaml
from S2D4P.architectures.mlp import cvae as _mlp_cvae  # noqa: F401
from S2D4P.generic import registry_imports  # noqa: F401
from S2D4P.loss import kld as _loss_kld  # noqa: F401
from S2D4P.loss import loss as _loss_pipeline  # noqa: F401
from S2D4P.loss import utils_loss as _loss_utils  # noqa: F401
from S2D4P.train.train import main as train_main

warnings.filterwarnings("ignore")
logging.raiseExceptions = False


PROJECT_ROOT = Path(".").resolve()
BASE_TRAIN_CONFIG = PROJECT_ROOT / "scripts" / "integration_suite_train_config.yaml"
BASE_INFERENCE_CONFIG = (
    PROJECT_ROOT / "scripts" / "integration_suite_inference_config.yaml"
)

OUTPUT_DIR = (PROJECT_ROOT / "../output" / "inference_test_results_2").resolve()
CASE_DIR = OUTPUT_DIR / "cases"
RESULTS_CSV = OUTPUT_DIR / "inference_results.csv"

TRAIN_CASE = "train_base"
# SOURCES = ("forecast", "reference", "condition")
SOURCES = ("forecast", "condition")
NEW_VARIABLE = "tas_std"


INFERENCE_CASES = [
    ("infer_height_forecast", "forecast"),
    # ("infer_height_reference", "reference"),
    ("infer_height_condition", "condition"),
]

CSV_COLUMNS = [
    "timestamp",
    "case_name",
    "result",
    "error",
    "case_dir",
    "config_path",
    "log_path",
    "model_dir",
    "forecast_names",
    "reference_names",
    "condition_names",
]


def read_yaml(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def write_yaml(config, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(deepcopy(config), file, sort_keys=False)

    return output_path


def cleanup_logging_handlers():
    logger_names = ["", "training", "inference", "prediction", "writer"]

    for logger_name in list(logging.Logger.manager.loggerDict):
        if logger_name.startswith("S2D4P"):
            logger_names.append(logger_name)

    for logger_name in dict.fromkeys(logger_names):
        logger = logging.getLogger(logger_name)

        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

        logger.propagate = False


def run_silenced(function, log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cleanup_logging_handlers()

    with log_path.open("w", encoding="utf-8") as log_file:
        try:
            with redirect_stdout(log_file), redirect_stderr(log_file):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return function()
        finally:
            cleanup_logging_handlers()


def append_exception_to_log(log_path):
    with Path(log_path).open("a", encoding="utf-8") as log_file:
        traceback.print_exc(file=log_file)


def base_inference_config():
    config = read_yaml(BASE_INFERENCE_CONFIG)

    predictor = config["writer"]["predictor"]
    nested = predictor.pop("config", None)

    if nested is not None:
        predictor.update(nested)

    train_loader = read_yaml(BASE_TRAIN_CONFIG)["train_loader"]
    inference_loader = config["inference_loader"]
    inference_loader["dataset"].pop("reference", None)
    # inference_loader["dataset"] = deepcopy(train_loader["dataset"])

    if train_loader.get("time_features") is not None:
        inference_loader["time_features"] = deepcopy(train_loader["time_features"])

    return config


def variable_names(dataset):
    return {source: dataset[source]["names"] for source in SOURCES}


def get_inference_main():
    candidates = [
        "S2D4P.inference.inference",
        "S2D4P.inference.main",
        "S2D4P.inference.predict",
    ]

    for module_name in candidates:
        try:
            module = import_module(module_name)
        except ImportError:
            continue

        function = getattr(module, "main", None)

        if callable(function):
            return function

    raise ImportError(f"No inference main function found in: {candidates}")


def train_base(case_dir):
    config = read_yaml(BASE_TRAIN_CONFIG)
    config["experiment_dir"] = str((case_dir / "model").resolve())

    config_path = write_yaml(config, case_dir / "training_config.yaml")
    run_silenced(lambda: train_main(str(config_path)), case_dir / "training.log")


def run_inference(inference_main, model_dir, changed_source, case_dir):
    config = base_inference_config()
    config["experiment_dir"] = str(Path(model_dir).resolve())

    dataset = config["inference_loader"]["dataset"]
    dataset[changed_source]["names"] = [NEW_VARIABLE]

    config_path = write_yaml(config, case_dir / "inference_config.yaml")
    run_silenced(lambda: inference_main(str(config_path)), case_dir / "inference.log")


def record(row):
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writerow(row)


def run_case(case_name, run, case_dir, names, model_dir):
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    error = "none"
    passed = True

    try:
        run(case_dir)
    except Exception as exc:
        passed = False
        error = f"{type(exc).__name__}: {exc}"
        append_exception_to_log(
            case_dir / ("training.log" if case_name == TRAIN_CASE else "inference.log")
        )

    config_name = (
        "training_config.yaml" if case_name == TRAIN_CASE else "inference_config.yaml"
    )
    log_name = "training.log" if case_name == TRAIN_CASE else "inference.log"

    record(
        {
            "timestamp": datetime.now().isoformat(),
            "case_name": case_name,
            "result": "PASS" if passed else "FAIL",
            "error": error,
            "case_dir": str(case_dir),
            "config_path": str(case_dir / config_name),
            "log_path": str(case_dir / log_name),
            "model_dir": str(model_dir),
            **{f"{source}_names": names[source] for source in SOURCES},
        }
    )

    return passed


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CASE_DIR.mkdir(parents=True, exist_ok=True)

    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n").writeheader()

    train_dir = CASE_DIR / TRAIN_CASE
    model_dir = train_dir / "model"

    base_names = variable_names(read_yaml(BASE_TRAIN_CONFIG)["train_loader"]["dataset"])
    run_case(TRAIN_CASE, train_base, train_dir, base_names, model_dir)

    inference_main = get_inference_main()

    for case_name, changed_source in INFERENCE_CASES:
        names = dict(base_names)
        names[changed_source] = [NEW_VARIABLE]

        run_case(
            case_name,
            lambda case_dir, source=changed_source: run_inference(
                inference_main, model_dir, source, case_dir
            ),
            CASE_DIR / case_name,
            names,
            model_dir,
        )

    print(f"Results CSV: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
