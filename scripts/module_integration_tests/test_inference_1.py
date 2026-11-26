import csv
import json
import logging
import re
import shutil
import traceback
import warnings
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from importlib import import_module
from itertools import combinations
from pathlib import Path
import yaml
from tqdm import tqdm
from S2D4P.architectures.mlp import cvae as _mlp_cvae  # noqa: F401
from S2D4P.configs import required_sample_dimensions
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


OUTPUT_DIR = (PROJECT_ROOT / "../output" / "inference_test_results").resolve()


CASE_DIR = OUTPUT_DIR / "cases"


RESULTS_CSV = OUTPUT_DIR / "inference_results.csv"


SUMMARY_PATH = OUTPUT_DIR / "summary.txt"


INIT_TIME_DIM, LEAD_TIME_DIM = required_sample_dimensions


RUN_TRAINING = True


RUN_INFERENCE = True


REQUIRE_OUTPUT_ARTIFACT = False


SUPPORTED_SOURCES = ("forecast", "condition", "reference")


REQUIRED_SOURCE = "forecast"


TRAINING_SOURCE_COMBOS = {
    "forecast_condition_reference": ("forecast", "condition", "reference"),
    "forecast_reference": ("forecast", "reference"),
}


def keep_pipeline(steps):
    return steps


def append_flattener(steps):
    return [*steps, {"name": "flattener"}]


def remove_flattener(steps):
    return [
        step
        for step in steps
        if not (isinstance(step, dict) and step.get("name") == "flattener")
    ]


def repeat_flattener(steps):
    return [*steps, {"name": "flattener"}, {"name": "flattener"}]


VALID_TIME_FEATURES = {
    INIT_TIME_DIM,
    LEAD_TIME_DIM,
    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",
}


CSV_COLUMNS = [
    "timestamp",
    "category",
    "case_name",
    "result",
    "error",
    "case_dir",
    "config_path",
    "log_path",
    "model",
    "training_sources",
    "inference_sources",
    "preprocessing",
    "num_latent_samples",
    "num_output_sampling",
    "batch_size",
    "inference_years_slice",
    "num_data_workers",
    "load",
]


@dataclass
class TestCase:
    name: str
    category: str
    run: Callable[[Path], object]
    expected_result: str = "PASS"
    expected_failure_reason: str = ""
    params: dict = field(default_factory=dict)


@dataclass
class Tally:
    completed: int = 0
    actual_passes: int = 0
    categories: dict = field(default_factory=dict)
    unexpected_failures: list = field(default_factory=list)
    expected_failures: list = field(default_factory=list)
    unexpected_passes: list = field(default_factory=list)

    def add(self, case, passed):
        self.completed += 1
        self.actual_passes += int(passed)
        self.categories[case.category] = self.categories.get(case.category, 0) + 1

        if case.expected_result == "FAIL":
            target = self.unexpected_passes if passed else self.expected_failures
        else:
            target = None if passed else self.unexpected_failures

        if target is not None:
            target.append(case.name)


def prepare_output_directories():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CASE_DIR.mkdir(parents=True, exist_ok=True)


def init_csv():
    prepare_output_directories()

    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()


INFERENCE_COLUMNS = (
    "num_latent_samples",
    "num_output_sampling",
    "batch_size",
    "inference_years_slice",
    "num_data_workers",
    "load",
)


TRAINING_DEFAULTS = {
    "model": "forecast_condition_reference",
    "training_sources": "forecast+condition+reference",
    "preprocessing": "base_pipeline",
}


def inference_values_from_config(config_file):
    config = read_yaml(config_file)
    loader = config.get("inference_loader") or {}
    writer = config.get("writer") or {}
    predictor = writer.get("predictor") or {}

    return {
        "num_latent_samples": predictor.get("num_latent_samples"),
        "num_output_sampling": writer.get("num_output_sampling"),
        "batch_size": loader.get("batch_size"),
        "inference_years_slice": loader.get("inference_years_slice"),
        "num_data_workers": loader.get("num_data_workers"),
        "load": loader.get("load"),
    }


def clean_name(value):
    value = str(value).replace("None", "none")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def read_yaml(path):
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def write_yaml(config, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(deepcopy(config), file, sort_keys=False)

    return output_path


def append_message_to_log(log_path, message):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n{message}\n")


def append_exception_to_log(log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8") as log_file:
        traceback.print_exc(file=log_file)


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
                handler.flush()
            except Exception:
                pass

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


def apply_source_combo(dataset, sources):
    for name in SUPPORTED_SOURCES:
        if name not in sources:
            dataset.pop(name, None)


def apply_inference_sources(config, sources):
    apply_source_combo(config["inference_loader"]["dataset"], sources)


def normalize_inference_config(config):
    config = deepcopy(config)

    predictor = config["writer"]["predictor"]
    nested_config = predictor.pop("config", None)

    if nested_config is not None:
        predictor.update(nested_config)

    return config


def load_base_inference_config():
    config = normalize_inference_config(read_yaml(BASE_INFERENCE_CONFIG))

    train_loader = read_yaml(BASE_TRAIN_CONFIG).get("train_loader")

    inference_loader = config.setdefault("inference_loader", {})
    inference_loader["dataset"] = deepcopy(train_loader.get("dataset"))

    if train_loader.get("time_features") is not None:
        inference_loader["time_features"] = deepcopy(train_loader["time_features"])

    config["experiment_dir"] = str(CASE_DIR)

    return config


def apply_inference_case(base_config, parameters):
    config = deepcopy(base_config)

    writer = config.setdefault("writer", {})
    predictor = writer.setdefault("predictor", {})
    inference_loader = config.setdefault("inference_loader", {})

    predictor.pop("config", None)
    predictor["num_latent_samples"] = parameters["num_latent_samples"]

    writer["num_output_sampling"] = parameters["num_output_sampling"]
    writer.pop("num_output_covariance_sampling", None)

    inference_loader["batch_size"] = parameters["batch_size"]
    inference_loader["inference_years_slice"] = deepcopy(
        parameters["inference_years_slice"]
    )
    inference_loader["num_data_workers"] = parameters["num_data_workers"]
    inference_loader["load"] = parameters["load"]

    return config


def build_training_fixture_config(
    sources=TRAINING_SOURCE_COMBOS["forecast_condition_reference"],
    *,
    preprocessing_transform=None,
    experiment_dir,
):
    config = read_yaml(BASE_TRAIN_CONFIG)

    config.pop("resume_dir", None)

    config["experiment_dir"] = str(Path(experiment_dir).resolve())

    train_loader = config.get("train_loader")

    dataset = train_loader.get("dataset")

    apply_source_combo(dataset, sources)

    if "condition" not in sources:
        dataset.pop("condition_method", None)

    if preprocessing_transform is not None:
        for name in sources:
            pipeline = dataset[name].setdefault("preprocessing_pipeline", {})
            existing = pipeline.get("preprocessors_list", [])
            pipeline["preprocessors_list"] = preprocessing_transform(deepcopy(existing))

    return config


def training_case_name(model_name):
    return clean_name(f"train_{model_name}")


def model_dir_for(model_name):
    return CASE_DIR / training_case_name(model_name) / "model"


def train_model(model_name, sources, preprocessing_transform, case_dir):
    case_dir = Path(case_dir)
    experiment_dir = case_dir / "model"

    config = build_training_fixture_config(
        sources,
        preprocessing_transform=preprocessing_transform,
        experiment_dir=experiment_dir,
    )

    config_path = write_yaml(config, case_dir / "training_config.yaml")
    log_path = case_dir / "training.log"

    try:
        run_silenced(lambda: train_main(str(config_path)), log_path)
    except KeyboardInterrupt:
        append_message_to_log(log_path, "Training interrupted by the user.")
        raise
    except Exception:
        append_exception_to_log(log_path)
        raise


def baseline_case_from_config(config):
    inference_loader = config["inference_loader"]
    writer = config["writer"]
    predictor = writer["predictor"]

    return {
        "name": "inference_baseline",
        "num_latent_samples": predictor["num_latent_samples"],
        "num_output_sampling": writer["num_output_sampling"],
        "batch_size": inference_loader["batch_size"],
        "inference_years_slice": deepcopy(inference_loader["inference_years_slice"]),
        "num_data_workers": inference_loader["num_data_workers"],
        "load": inference_loader["load"],
    }


def apply_inference_preprocessing(config, sources, transform):
    if transform is keep_pipeline:
        return

    dataset = config["inference_loader"]["dataset"]

    for name in sources:
        pipeline = dataset[name].setdefault("preprocessing_pipeline", {})
        existing = pipeline.get("preprocessors_list", [])
        pipeline["preprocessors_list"] = transform(deepcopy(existing))


def run_inference_case(
    inference_main, model_dir, base_config, sources, parameters, case_dir
):
    case_dir = Path(case_dir)
    config_path = case_dir / "inference_config.yaml"
    log_path = case_dir / "inference.log"

    config = apply_inference_case(base_config, parameters)
    apply_inference_sources(config, sources)
    apply_inference_preprocessing(
        config, sources, parameters["preprocessing_transform"]
    )
    config["experiment_dir"] = str(Path(model_dir).resolve())

    write_yaml(config, config_path)

    try:
        run_silenced(lambda: inference_main(str(config_path)), log_path)
    except Exception:
        append_exception_to_log(log_path)
        raise


def save_rejected_input(case_dir, payload):
    return write_yaml(payload, Path(case_dir) / "rejected_input.yaml")


def make_training_case(
    model_name, sources, transform=None, transform_name="base_pipeline"
):
    case_name = training_case_name(model_name)
    case_dir = CASE_DIR / case_name

    return TestCase(
        name=case_name,
        category="training",
        run=partial(train_model, model_name, sources, transform),
        params={
            "model": model_name,
            "training_sources": "+".join(sources),
            "preprocessing": transform_name,
            "config_path": str(case_dir / "training_config.yaml"),
            "log_path": str(case_dir / "training.log"),
        },
    )


def build_training_cases():
    cases = []

    for model_name, sources in TRAINING_SOURCE_COMBOS.items():
        cases.append(
            make_training_case(
                model_name,
                sources,
                transform=keep_pipeline,
                transform_name="base_pipeline",
            )
        )

    return cases


def get_inference_main():
    candidates = [
        "S2D4P.inference.inference",
        "S2D4P.inference.main",
        "S2D4P.inference.predict",
    ]

    errors = []

    for module_name in candidates:
        try:
            module = import_module(module_name)
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")
            continue

        function = getattr(module, "main", None)

        if callable(function):
            return function

        errors.append(f"{module_name}: no callable main")

    raise ImportError(
        "Could not locate the inference main function. Tried:\n- " + "\n- ".join(errors)
    )


TRAINED_MODELS_JSON = OUTPUT_DIR / "trained_models.json"


def record_trained_model(case, passed):
    models = {}

    if TRAINED_MODELS_JSON.exists():
        models = json.loads(TRAINED_MODELS_JSON.read_text(encoding="utf-8"))

    models[case.params["model"]] = {
        "model_dir": str(model_dir_for(case.params["model"])),
        "training_sources": case.params["training_sources"],
        "trained": passed,
        "case_dir": str(CASE_DIR / clean_name(case.name)),
    }

    TRAINED_MODELS_JSON.write_text(json.dumps(models, indent=2), encoding="utf-8")


# All 7 non-empty subsets of forecast, condition, reference.
INFERENCE_SOURCE_COMBOS = [
    combination
    for size in (1, 2, 3)
    for combination in combinations(("forecast", "condition", "reference"), size)
]


def build_inference_cases():
    inference_main = get_inference_main()
    base_config = load_base_inference_config()

    cases = []

    for model_name, model_sources in TRAINING_SOURCE_COMBOS.items():
        model_dir = model_dir_for(model_name)

        for sources in INFERENCE_SOURCE_COMBOS:
            parameters = {
                **baseline_case_from_config(base_config),
                "preprocessing": "base_pipeline",
                "preprocessing_transform": keep_pipeline,
            }

            case_name = clean_name(f"infer_{model_name}__inputs_{'_'.join(sources)}")
            case_dir = CASE_DIR / case_name

            cases.append(
                TestCase(
                    name=case_name,
                    category="inference",
                    run=partial(
                        run_inference_case,
                        inference_main,
                        model_dir,
                        base_config,
                        sources,
                        parameters,
                    ),
                    params={
                        "model": model_name,
                        "training_sources": "+".join(model_sources),
                        "inference_sources": "+".join(sources),
                        "preprocessing": parameters["preprocessing"],
                        **{key: parameters[key] for key in GRID_KEYS_BASE},
                        "config_path": str(case_dir / "inference_config.yaml"),
                        "log_path": str(case_dir / "inference.log"),
                    },
                )
            )

    return cases


GRID_KEYS_BASE = (
    "num_latent_samples",
    "num_output_sampling",
    "batch_size",
    "inference_years_slice",
    "num_data_workers",
    "load",
)


def record_result(case, passed, error, case_dir):
    row = {column: "" for column in CSV_COLUMNS}

    for key, value in case.params.items():
        if key in row:
            row[key] = json.dumps(value) if isinstance(value, (list, dict)) else value

    is_training = case.category == "training"
    config_file = Path(case_dir) / "inference_config.yaml"

    if config_file.exists():
        try:
            written = inference_values_from_config(config_file)
        except Exception:
            written = {}
        for column in INFERENCE_COLUMNS:
            if row[column] == "" and written.get(column) is not None:
                row[column] = written[column]

    for column in INFERENCE_COLUMNS:
        if row[column] == "":
            row[column] = "not_applicable" if is_training else "not_set"

    for column, default in TRAINING_DEFAULTS.items():
        if row[column] == "":
            row[column] = default

    if row["inference_sources"] == "":
        row["inference_sources"] = "not_applicable"

    row.update(
        timestamp=datetime.now().isoformat(),
        category=case.category,
        case_name=case.name,
        result="PASS" if passed else "FAIL",
        error=error if error else "none",
        case_dir=str(case_dir),
    )

    for column, value in row.items():
        if value is None or value == "":
            row[column] = "not_applicable"

    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writerow(row)


def run_case(case):
    case_dir = CASE_DIR / clean_name(case.name)

    if case_dir.exists():
        shutil.rmtree(case_dir)

    case_dir.mkdir(parents=True, exist_ok=True)

    if not case.params.get("log_path"):
        case.params["log_path"] = str(case_dir / "validation.log")

    log_file = Path(case.params["log_path"])
    error = ""

    try:
        case.run(case_dir)
        passed = True
    except KeyboardInterrupt:
        error = "KeyboardInterrupt: case was interrupted by the user."
        append_message_to_log(log_file, error)
        record_result(case, False, error, case_dir)
        raise
    except Exception as exc:
        passed = False
        error = f"{type(exc).__name__}: {exc}"
        append_exception_to_log(log_file)

    if not case.params.get("config_path"):
        for name in (
            "training_config.yaml",
            "inference_config.yaml",
            "rejected_input.yaml",
        ):
            if (case_dir / name).exists():
                case.params["config_path"] = str(case_dir / name)
                break
        else:
            stub = save_rejected_input(
                case_dir,
                {"note": "no config was built for this case; see the log_path file"},
            )
            case.params["config_path"] = str(stub)

    record_result(case, passed, error, case_dir)

    if case.category == "training":
        record_trained_model(case, passed)

    return passed


def write_summary(total, tally, interrupted_case=None):
    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        file.write(f"base_train_config: {BASE_TRAIN_CONFIG}\n")
        file.write(f"base_inference_config: {BASE_INFERENCE_CONFIG}\n")
        file.write(f"case_dir: {CASE_DIR}\n")
        file.write(f"total_cases: {total}\n")
        file.write(f"completed_cases: {tally.completed}\n")
        file.write(f"actual_passes: {tally.actual_passes}\n")
        file.write(f"unexpected_failures: {len(tally.unexpected_failures)}\n")
        file.write(f"expected_failures: {len(tally.expected_failures)}\n")
        file.write(f"unexpected_passes: {len(tally.unexpected_passes)}\n")
        file.write(f"interrupted_case: {interrupted_case or ''}\n")
        file.write(f"results_csv: {RESULTS_CSV}\n")

        file.write("\ncases_by_category:\n")
        for category, count in tally.categories.items():
            file.write(f"- {category}: {count}\n")

        groups = [
            ("unexpected_failures", tally.unexpected_failures),
            ("expected_failures", tally.expected_failures),
            ("unexpected_passes", tally.unexpected_passes),
        ]

        for title, values in groups:
            if not values:
                continue

            file.write(f"\n{title}:\n")

            for value in values:
                file.write(f"- {value}\n")


def main():
    prepare_output_directories()
    cleanup_logging_handlers()
    init_csv()

    cases = []

    if RUN_TRAINING:
        cases += build_training_cases()

    if RUN_INFERENCE:
        cases += build_inference_cases()

    tally = Tally()
    interrupted_case = None

    print(f"Running {len(cases)} integration cases...")

    try:
        with tqdm(
            total=len(cases),
            desc="integration",
            unit="case",
            dynamic_ncols=True,
            leave=True,
        ) as progress:
            for case in cases:
                progress.set_postfix_str(case.name[:80])

                try:
                    passed = run_case(case)
                except KeyboardInterrupt:
                    interrupted_case = case.name
                    tally.completed += 1
                    raise

                tally.add(case, passed)

                progress.set_postfix_str(
                    f"unexpected_failures={len(tally.unexpected_failures)} "
                    f"expected_failures={len(tally.expected_failures)} "
                    f"unexpected_passes={len(tally.unexpected_passes)}"
                )
                progress.update(1)

    except KeyboardInterrupt:
        cleanup_logging_handlers()
        write_summary(len(cases), tally, interrupted_case=interrupted_case)

        print("\nIntegration suite interrupted.")
        print(f"Interrupted case: {interrupted_case}")
        print(f"Partial results: {RESULTS_CSV}")
        print(f"Summary: {SUMMARY_PATH}")
        raise

    cleanup_logging_handlers()
    write_summary(len(cases), tally)

    print(f"Results CSV: {RESULTS_CSV}")
    print(f"Summary: {SUMMARY_PATH}")

    print("Integration suite completed successfully.")


if __name__ == "__main__":
    main()
