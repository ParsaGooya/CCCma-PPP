import csv
import shutil
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from itertools import combinations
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
OUT = (ROOT / "../output" / "inference_test_results").resolve()
CASES = OUT / "cases"
CSV_PATH = OUT / "inference_results.csv"

COLUMNS = [
    "timestamp",
    "case",
    "result",
    "error",
    "case_dir",
    "config_path",
    "log_path",
    "model_dir",
    "training_sources",
    "inference_sources",
]

ALL_SOURCES = ["forecast", "condition", "reference"]

TRAIN_SOURCES = {
    "forecast_condition_reference": ["forecast", "condition", "reference"],
    "forecast_reference": ["forecast", "reference"],
}

INFERENCE_SOURCES = [
    list(inputs) for size in (1, 2, 3) for inputs in combinations(ALL_SOURCES, size)
]


def read_yaml(path):
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def write_yaml(config, path):
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def keep_sources(dataset, sources):
    for name in ALL_SOURCES:
        if name not in sources:
            dataset.pop(name, None)


def train(sources, case_dir):
    config = read_yaml(TRAIN_CONFIG)
    # config.pop("resume_dir", None)
    config["experiment_dir"] = str((case_dir / "model").resolve())

    dataset = config["train_loader"]["dataset"]
    keep_sources(dataset, sources)
    if "condition" not in sources:
        dataset.pop("condition_method", None)

    write_yaml(config, case_dir / "config.yaml")
    train_main(str(case_dir / "config.yaml"))


def infer(model_dir, inputs, case_dir):
    config = read_yaml(INFERENCE_CONFIG)

    predictor = config["writer"]["predictor"]
    nested = predictor.pop("config", None)
    if nested:
        predictor.update(nested)

    train_loader = read_yaml(TRAIN_CONFIG)["train_loader"]
    loader = config["inference_loader"]
    loader["dataset"] = train_loader["dataset"]
    if train_loader.get("time_features") is not None:
        loader["time_features"] = train_loader["time_features"]

    keep_sources(loader["dataset"], inputs)

    config["experiment_dir"] = str(model_dir.resolve())
    write_yaml(config, case_dir / "config.yaml")
    inference_main(str(case_dir / "config.yaml"))


def run_case(name, action, fields):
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
        "case": name,
        "result": result,
        "error": error,
        "case_dir": str(case_dir),
        "config_path": str(case_dir / "config.yaml"),
        "log_path": str(log_path),
        **fields,
    }

    with CSV_PATH.open("a", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n").writerow(row)


def main():
    CASES.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n").writeheader()

    for model, sources in TRAIN_SOURCES.items():
        name = f"train_{model}"
        run_case(
            name,
            lambda case_dir: train(sources, case_dir),
            {
                "model_dir": str(CASES / name / "model"),
                "training_sources": "+".join(sources),
                "inference_sources": "not_applicable",
            },
        )

    for model, sources in TRAIN_SOURCES.items():
        model_dir = CASES / f"train_{model}" / "model"

        for inputs in INFERENCE_SOURCES:
            name = f"infer_{model}__{'_'.join(inputs)}"
            run_case(
                name,
                lambda case_dir: infer(model_dir, inputs, case_dir),
                {
                    "model_dir": str(model_dir),
                    "training_sources": "+".join(sources),
                    "inference_sources": "+".join(inputs),
                },
            )

    print(f"Results CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
