import csv
import shutil
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

import yaml
from S2D4P.architectures.mlp import cvae as _mlp_cvae  # noqa: F401
from S2D4P.generic import registry_imports  # noqa: F401
from S2D4P.inference.predict import main as inference_main
from S2D4P.loss import kld as _loss_kld  # noqa: F401
from S2D4P.loss import loss as _loss_pipeline  # noqa: F401
from S2D4P.loss import utils_loss as _loss_utils  # noqa: F401
from S2D4P.train.train import main as train_main


ROOT = Path(".").resolve()
TRAIN_CONFIG = ROOT / "scripts" / "integration_suite_train_config.yaml"
INFERENCE_CONFIG = ROOT / "scripts" / "integration_suite_inference_config.yaml"
OUT = (ROOT / "../output" / "inference_test_results_2").resolve()
CASES = OUT / "cases"
CSV_PATH = OUT / "inference_results.csv"

TRAIN_CASE = "train_base"
NEW_VARIABLE = "tas_std"

ALL_SOURCES = ["forecast", "reference", "condition"]

INFERENCE_CASES = [
    ("infer_height_forecast", "forecast"),
    ("infer_height_condition", "condition"),
]

COLUMNS = [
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
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def write_yaml(config, path):
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def train(case_dir):
    config = read_yaml(TRAIN_CONFIG)
    config["experiment_dir"] = str((case_dir / "model").resolve())

    write_yaml(config, case_dir / "config.yaml")
    print(config["train_loader"]["train_years_slice"])
    train_main(str(case_dir / "config.yaml"))


def infer(model_dir, changed_source, case_dir):
    config = read_yaml(INFERENCE_CONFIG)

    predictor = config["writer"]["predictor"]
    nested = predictor.pop("config", None)
    if nested:
        predictor.update(nested)

    inference_loader = config["inference_loader"]
    inference_loader["dataset"].pop("reference", None)

    train_loader = read_yaml(TRAIN_CONFIG)["train_loader"]
    if train_loader.get("time_features") is not None:
        inference_loader["time_features"] = train_loader["time_features"]

    inference_loader["dataset"][changed_source]["names"] = [NEW_VARIABLE]

    config["experiment_dir"] = str(model_dir.resolve())
    write_yaml(config, case_dir / "config.yaml")
    inference_main(str(case_dir / "config.yaml"))


def run_case(name, action, names, model_dir):
    case_dir = CASES / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    log_path = case_dir / "log.log"
    result, error = "PASS", "none"

    with (
        log_path.open("w", encoding="utf-8") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        try:
            action(case_dir)
        except Exception as exc:
            result, error = "FAIL", f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    row = {
        "timestamp": datetime.now().isoformat(),
        "case_name": name,
        "result": result,
        "error": error,
        "case_dir": str(case_dir),
        "config_path": str(case_dir / "config.yaml"),
        "log_path": str(log_path),
        "model_dir": str(model_dir),
        **{f"{source}_names": names[source] for source in ALL_SOURCES},
    }

    with CSV_PATH.open("a", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n").writerow(row)


def main():
    CASES.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n").writeheader()

    model_dir = CASES / TRAIN_CASE / "model"
    dataset = read_yaml(TRAIN_CONFIG)["train_loader"]["dataset"]
    base_names = {source: dataset[source]["names"] for source in ALL_SOURCES}

    run_case(TRAIN_CASE, train, base_names, model_dir)

    for case_name, changed_source in INFERENCE_CASES:
        names = dict(base_names)
        names[changed_source] = [NEW_VARIABLE]

        run_case(
            case_name,
            lambda case_dir: infer(model_dir, changed_source, case_dir),
            names,
            model_dir,
        )

    print(f"Results CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
