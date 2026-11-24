import csv
import json
import logging
import re
import shutil
import traceback
import warnings
from collections import namedtuple
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from importlib import import_module
from itertools import combinations, product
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


PROJECT_ROOT = Path(".")

BASE_TRAIN_CONFIG = PROJECT_ROOT / "scripts" / "integration_suite_train_config.yaml"
BASE_INFERENCE_CONFIG = (
    PROJECT_ROOT / "scripts" / "integration_suite_inference_config.yaml"
)

OUTPUT_DIR = PROJECT_ROOT / "../output" / "inference_test_results"
CASE_DIR = OUTPUT_DIR / "cases"
RESULTS_CSV = OUTPUT_DIR / "inference_results.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.txt"

INIT_TIME_DIM, LEAD_TIME_DIM = required_sample_dimensions


RUN_ERROR_VALIDATION = True
RUN_WRONG_VARIABLES = True
RUN_TRAINING = True
RUN_INFERENCE = True


RUN_INFERENCE_GRID = True
MAX_INFERENCE_CASES = None

TRAINING_MAX_EPOCHS = 1
REQUIRE_OUTPUT_ARTIFACT = False


TEST_ENCODER_HIDDEN_DIMS = [16]
TEST_DECODER_HIDDEN_DIMS = [16]
TEST_CONDITION_EMBEDDING_DIMS = [16]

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


PREPROCESSING_VARIANTS = {
    "base_pipeline": keep_pipeline,
    "flattener_appended": append_flattener,
    "flattener_removed": remove_flattener,
    "flattener_repeated": repeat_flattener,
}


INFERENCE_SOURCE_COMBOS = [
    ("forecast",),
    ("forecast", "condition"),
    ("forecast", "reference"),
    ("forecast", "condition", "reference"),
]

VALID_TIME_FEATURES = {
    INIT_TIME_DIM,
    LEAD_TIME_DIM,
    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",
}

INFERENCE_GRID = {
    "num_latent_samples": [1, 10],
    "num_output_sampling": [1, 2],
    "batch_size": [1, 12],
    "inference_years_slice": [[2020, 2020]],
    "num_data_workers": [0],
    "load": [False, True],
}
GRID_KEYS = tuple(INFERENCE_GRID)

CSV_COLUMNS = [
    "timestamp",
    "category",
    "case_name",
    "outcome",
    "result",
    "expected_result",
    "expected_failure_reason",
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


Mutation = namedtuple("Mutation", "label path value errors")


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


def record_result(case, passed, error, case_dir):
    row = {column: "" for column in CSV_COLUMNS}

    for key, value in case.params.items():
        if key in row:
            row[key] = json.dumps(value) if isinstance(value, (list, dict)) else value

    matches = (case.expected_result == "PASS") == passed

    row.update(
        timestamp=datetime.now().isoformat(),
        category=case.category,
        case_name=case.name,
        outcome="expected" if matches else "unexpected",
        result="PASS" if passed else "FAIL",
        expected_result=case.expected_result,
        expected_failure_reason=case.expected_failure_reason,
        error=error,
        case_dir=str(case_dir),
    )

    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writerow(row)


def clean_name(value):
    value = str(value).replace("None", "none")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def read_yaml(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config is None:
        raise ValueError(f"Configuration file is empty: {path}")

    if not isinstance(config, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")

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


def set_path(config, dotted_path, value):
    *parents, key = dotted_path.split(".")
    node = config

    for parent in parents:
        node = node[parent]

    node[key] = value


def expect_rejection(function, error_types, case_dir):
    expected = ", ".join(error.__name__ for error in error_types)

    try:
        function()
    except error_types as exc:
        append_message_to_log(
            Path(case_dir) / "validation.log",
            f"Rejected as expected: {type(exc).__name__}: {exc}",
        )
        return
    except Exception as exc:
        raise AssertionError(
            f"Expected {expected}, got {type(exc).__name__}: {exc}"
        ) from exc

    raise AssertionError(f"Expected {expected}, but no error was raised.")


def validate_time_features(loader_config, *, loader_name):
    dataset = loader_config.get("dataset")

    if "time_features" in dataset:
        raise ValueError(
            "time_features must be configured "
            f"under {loader_name}, not "
            f"{loader_name}.dataset."
        )

    time_features = loader_config.get("time_features")

    if time_features is None:
        return

    if not isinstance(time_features, list):
        raise TypeError(f"{loader_name}.time_features must be a list or null.")

    unsupported = set(time_features) - VALID_TIME_FEATURES

    if unsupported:
        raise ValueError(
            f"Unsupported {loader_name}.time_features: "
            f"{sorted(unsupported)}. "
            "Supported values are "
            f"{sorted(VALID_TIME_FEATURES)}."
        )


def ensure_flattener(data_config):
    if not isinstance(data_config, dict):
        return

    pipeline = data_config.setdefault("preprocessing_pipeline", {})
    preprocessors = pipeline.setdefault("preprocessors_list", [])

    if not isinstance(preprocessors, list):
        raise TypeError("preprocessing_pipeline.preprocessors_list must be a list.")

    has_flattener = any(
        isinstance(step, dict) and step.get("name") == "flattener"
        for step in preprocessors
    )

    if not has_flattener:
        preprocessors.append({"name": "flattener"})


def ensure_mlp_preprocessing(dataset):
    for data_name in SUPPORTED_SOURCES:
        ensure_flattener(dataset.get(data_name))


def apply_source_combo(dataset, sources):
    unknown = sorted(set(sources) - set(SUPPORTED_SOURCES))

    if unknown:
        raise ValueError(
            f"Unsupported data sources: {unknown}. "
            f"Supported sources are {list(SUPPORTED_SOURCES)}."
        )

    if REQUIRED_SOURCE not in sources:
        raise ValueError(
            f"'{REQUIRED_SOURCE}' must be part of every source combination."
        )

    for name in SUPPORTED_SOURCES:
        if name in sources:
            if not isinstance(dataset.get(name), dict):
                raise ValueError(f"The base configuration has no '{name}' data source.")
        else:
            dataset.pop(name, None)


def apply_inference_sources(config, sources):
    inference_loader = config.get("inference_loader")

    if not isinstance(inference_loader, dict):
        raise ValueError("inference_loader must be a mapping.")

    dataset = inference_loader.get("dataset")

    if not isinstance(dataset, dict):
        raise ValueError("inference_loader.dataset must be a mapping.")

    apply_source_combo(dataset, sources)


def normalize_training_config(config):
    train_loader = config.get("train_loader")

    validate_time_features(train_loader, loader_name="train_loader")

    dataset = train_loader.get("dataset")

    if not isinstance(dataset, dict):
        raise ValueError("train_loader.dataset must be a mapping.")

    if "lead_months" in dataset:
        raise ValueError(
            "lead_months is no longer a "
            "DatasetConfig field. Use "
            "train_loader.dataset.lead_times."
        )

    if dataset.get("condition_method") is None:
        dataset.pop("condition_method", None)

    if dataset.get("lead_times") is None:
        dataset.pop("lead_times", None)

    if train_loader.get("time_features") is None:
        train_loader.pop("time_features", None)

    module_config = config.get("module", {}).get("config", {})

    module_config.pop("min_posterior_variance", None)

    if module_config.get("prior_flow_config") is None:
        module_config.pop("prior_flow_config", None)

    model_config = module_config.get("Architecture", {}).get("config", {})

    if model_config.get("dropout_rate") is None:
        model_config.pop("dropout_rate", None)

    return config


def validate_training_config(config):
    if not config.get("experiment_dir"):
        raise ValueError("experiment_dir must be configured.")

    max_epochs = config.get("max_epochs")

    if (
        not isinstance(max_epochs, int)
        or isinstance(max_epochs, bool)
        or max_epochs <= 0
    ):
        raise ValueError("max_epochs must be a positive integer.")

    train_loader = config.get("train_loader")

    validate_time_features(train_loader, loader_name="train_loader")

    dataset = train_loader.get("dataset")

    if "lead_months" in dataset:
        raise ValueError("train_loader.dataset.lead_months is invalid. Use lead_times.")

    lead_times = dataset.get("lead_times")

    if lead_times is not None and not isinstance(lead_times, (dict, list)):
        raise TypeError(
            "train_loader.dataset.lead_times must be a mapping, list, or null."
        )

    num_data_workers = train_loader.get("num_data_workers")

    if (
        not isinstance(num_data_workers, int)
        or isinstance(num_data_workers, bool)
        or num_data_workers < 0
    ):
        raise ValueError(
            "train_loader.num_data_workers must be a non-negative integer."
        )

    module_config = config.get("module").get("config")

    if "min_posterior_variance" in module_config:
        raise ValueError(
            "module.config.min_posterior_variance is not "
            "supported by the current schema."
        )

    model_selector = module_config.get("Architecture")

    if str(model_selector.get("type", "")).lower() != "mlp":
        raise ValueError("The shared inference fixture must use an MLP model.")

    if not isinstance(model_selector.get("config"), dict):
        raise ValueError("module.config.Architecture.config must be a mapping.")

    return config


def validate_inference_config(config):
    if not config.get("experiment_dir"):
        raise ValueError("experiment_dir must be configured.")

    inference_loader = config.get("inference_loader")

    batch_size = inference_loader.get("batch_size")

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError("inference_loader.batch_size must be a positive integer.")

    inference_years = inference_loader.get("inference_years_slice")

    if not isinstance(inference_years, list) or len(inference_years) != 2:
        raise ValueError("inference_loader.inference_years must be a two-element list.")

    if not all(
        isinstance(year, int) and not isinstance(year, bool) for year in inference_years
    ):
        raise TypeError("inference_loader.inference_years must contain integers.")

    if inference_years[0] > inference_years[-1]:
        raise ValueError(
            "The first inference year cannot be greater than the final inference year."
        )

    num_data_workers = inference_loader.get("num_data_workers")

    if (
        not isinstance(num_data_workers, int)
        or isinstance(num_data_workers, bool)
        or num_data_workers < 0
    ):
        raise ValueError(
            "inference_loader.num_data_workers must be a non-negative integer."
        )

    load = inference_loader.get("load")

    if not isinstance(load, bool):
        raise TypeError("inference_loader.load must be a boolean.")

    writer = config.get("writer")

    num_output_sampling = writer.get("num_output_sampling")

    if (
        not isinstance(num_output_sampling, int)
        or isinstance(num_output_sampling, bool)
        or num_output_sampling <= 0
    ):
        raise ValueError("writer.num_output_sampling must be a positive integer.")

    predictor = writer.get("predictor")

    if "config" in predictor:
        raise ValueError("Predictor fields must be directly under writer.predictor.")

    num_latent_samples = predictor.get("num_latent_samples")

    if (
        not isinstance(num_latent_samples, int)
        or isinstance(num_latent_samples, bool)
        or num_latent_samples <= 0
    ):
        raise ValueError(
            "writer.predictor.num_latent_samples must be a positive integer."
        )

    return config


def normalize_inference_config(config):
    config = deepcopy(config)

    writer = config.get("writer")
    predictor = writer.get("predictor")

    nested_config = predictor.pop("config", None)

    if nested_config is not None:
        if not isinstance(nested_config, dict):
            raise ValueError("writer.predictor.config must be a mapping.")

        duplicate_fields = set(predictor) & set(nested_config)

        if duplicate_fields:
            raise ValueError(
                "Predictor fields are duplicated in writer.predictor "
                "and writer.predictor.config: "
                f"{sorted(duplicate_fields)}."
            )

        predictor.update(nested_config)

    return config


def load_base_inference_config():
    config = normalize_inference_config(read_yaml(BASE_INFERENCE_CONFIG))

    train_loader = read_yaml(BASE_TRAIN_CONFIG).get("train_loader")

    if not isinstance(train_loader, dict):
        raise ValueError("The base training configuration must contain train_loader.")

    inference_loader = config.setdefault("inference_loader", {})
    inference_loader["dataset"] = deepcopy(train_loader.get("dataset"))

    if train_loader.get("time_features") is not None:
        inference_loader["time_features"] = deepcopy(train_loader["time_features"])

    config["experiment_dir"] = str(CASE_DIR)

    validate_inference_config(config)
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

    validate_inference_config(config)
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
    config["max_epochs"] = TRAINING_MAX_EPOCHS
    config["save_checkpoint"] = True

    train_loader = config.get("train_loader")

    if not isinstance(train_loader, dict):
        raise ValueError("The base training configuration must contain train_loader.")

    dataset = train_loader.get("dataset")

    if not isinstance(dataset, dict):
        raise ValueError(
            "The base training configuration must contain train_loader.dataset."
        )

    if "time_features" in dataset:
        raise ValueError(
            "Move train_loader.dataset.time_features to train_loader.time_features."
        )

    dataset.pop("lead_months", None)

    apply_source_combo(dataset, sources)

    train_loader["num_data_workers"] = 0
    train_loader["num_validation_years"] = 0
    train_loader["train_years_slice"] = [1961, 1962]

    dataset["forecast"]["ensemble_mean"] = True

    if "condition" in sources:
        dataset["condition_method"] = "ensemble_mean"
    else:
        dataset.pop("condition_method", None)

    if preprocessing_transform is not None:
        for name in sources:
            pipeline = dataset[name].setdefault("preprocessing_pipeline", {})
            existing = pipeline.get("preprocessors_list", [])
            pipeline["preprocessors_list"] = preprocessing_transform(deepcopy(existing))

    ensure_mlp_preprocessing(dataset)

    config["module"] = {
        "type": "cVAE",
        "config": {
            "Architecture": {
                "type": "MLP",
                "config": {
                    "encoder_hidden_dims": deepcopy(TEST_ENCODER_HIDDEN_DIMS),
                    "decoder_hidden_dims": deepcopy(TEST_DECODER_HIDDEN_DIMS),
                    "condition_embedding_dims": deepcopy(TEST_CONDITION_EMBEDDING_DIMS),
                    "latent_size": 10,
                    "condition_embedding_size": 10,
                    "condition_dependant_latent": True,
                    "condemb_to_decoder": True,
                    "batch_normalization": False,
                    "init_method": "xavier",
                },
            },
            "combined_CGCN_weight": 0.0,
        },
    }

    config.setdefault("trainer", {}).setdefault(
        "beta_finder",
        {"beta": 10, "num_epoch_to_warmup": 10},
    )

    normalize_training_config(config)
    validate_training_config(config)

    return config


def training_case_name(model_name):
    return clean_name(f"train_{model_name}")


def model_dir_for(model_name):
    return CASE_DIR / training_case_name(model_name) / "model"


def validate_training_experiment(experiment_dir):
    experiment_dir = Path(experiment_dir)

    if not experiment_dir.is_dir():
        raise FileNotFoundError(
            f"Training experiment directory does not exist: {experiment_dir}"
        )

    checkpoint_dir = experiment_dir / "checkpoints"

    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            f"Training checkpoint directory does not exist: {checkpoint_dir}"
        )

    checkpoint_files = sorted(checkpoint_dir.glob("*.pt"))

    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints were found in {checkpoint_dir}")

    return checkpoint_files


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

    validate_training_experiment(experiment_dir)

    log_text = log_path.read_text(encoding="utf-8", errors="replace")

    if "Training finished" not in log_text:
        raise AssertionError(f"Training did not finish successfully. See {log_path}.")


def make_case_name(case):
    years = case["inference_years_slice"]

    return clean_name(
        "inference"
        f"_latent_{case['num_latent_samples']}"
        "_output_"
        f"{case['num_output_sampling']}"
        f"_batch_{case['batch_size']}"
        f"_years_{years[0]}_{years[1]}"
        f"_workers_{case['num_data_workers']}"
        f"_load_{case['load']}"
    )


def generate_inference_cases():
    keys = list(INFERENCE_GRID)
    values = [INFERENCE_GRID[key] for key in keys]

    cases = []

    for combination in product(*values):
        case = dict(zip(keys, combination))
        case["name"] = make_case_name(case)
        cases.append(case)

    return cases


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


def snapshot_files(root_dir):
    root_dir = Path(root_dir)
    snapshot = {}

    if not root_dir.exists():
        return snapshot

    for path in root_dir.rglob("*"):
        if not path.is_file():
            continue

        try:
            stat = path.stat()
        except OSError:
            continue

        snapshot[str(path)] = (stat.st_mtime_ns, stat.st_size)

    return snapshot


def find_changed_files(before, after):
    return [
        Path(path)
        for path, state in after.items()
        if (path not in before or before[path] != state)
    ]


def assert_inference_completed(*, log_path, changed_files):
    log_path = Path(log_path)

    if not log_path.is_file():
        raise AssertionError(f"Inference log does not exist: {log_path}")

    log_text = log_path.read_text(encoding="utf-8", errors="replace")

    if "Traceback (most recent call last)" in log_text:
        raise AssertionError(f"The inference log contains a traceback: {log_path}")

    if REQUIRE_OUTPUT_ARTIFACT and not changed_files:
        raise AssertionError(
            "Inference completed without creating or modifying an output artifact."
        )


def run_inference_case(
    inference_main, model_dir, base_config, sources, parameters, case_dir
):
    case_dir = Path(case_dir)
    config_path = case_dir / "inference_config.yaml"
    log_path = case_dir / "inference.log"

    validate_training_experiment(model_dir)

    config = apply_inference_case(base_config, parameters)
    apply_inference_sources(config, sources)
    config["experiment_dir"] = str(Path(model_dir).resolve())
    validate_inference_config(config)

    write_yaml(config, config_path)

    before = snapshot_files(model_dir)

    try:
        run_silenced(lambda: inference_main(str(config_path)), log_path)
    except Exception:
        append_exception_to_log(log_path)
        raise

    after = snapshot_files(model_dir)

    assert_inference_completed(
        log_path=log_path,
        changed_files=find_changed_files(before, after),
    )


TRAINING_VALIDATION_CASES = [
    Mutation("max_epochs_zero", "max_epochs", 0, (ValueError,)),
    Mutation("max_epochs_bool", "max_epochs", True, (ValueError,)),
    Mutation("max_epochs_float", "max_epochs", 1.5, (ValueError,)),
    Mutation("experiment_dir_empty", "experiment_dir", "", (ValueError,)),
    Mutation(
        "num_data_workers_negative", "train_loader.num_data_workers", -1, (ValueError,)
    ),
    Mutation(
        "num_data_workers_bool", "train_loader.num_data_workers", True, (ValueError,)
    ),
    Mutation(
        "lead_times_wrong_type", "train_loader.dataset.lead_times", "1-1", (TypeError,)
    ),
    Mutation(
        "lead_months_present", "train_loader.dataset.lead_months", [1], (ValueError,)
    ),
    Mutation(
        "min_posterior_variance_present",
        "module.config.min_posterior_variance",
        0.1,
        (ValueError,),
    ),
    Mutation(
        "architecture_not_mlp", "module.config.Architecture.type", "CNN", (ValueError,)
    ),
    Mutation(
        "architecture_config_not_mapping",
        "module.config.Architecture.config",
        [],
        (ValueError,),
    ),
]

INFERENCE_VALIDATION_CASES = [
    Mutation("batch_size_zero", "inference_loader.batch_size", 0, (ValueError,)),
    Mutation("batch_size_string", "inference_loader.batch_size", "12", (ValueError,)),
    Mutation(
        "years_wrong_length",
        "inference_loader.inference_years_slice",
        [2020],
        (ValueError,),
    ),
    Mutation(
        "years_reversed",
        "inference_loader.inference_years_slice",
        [2021, 2020],
        (ValueError,),
    ),
    Mutation(
        "years_not_integers",
        "inference_loader.inference_years_slice",
        ["2020", "2020"],
        (TypeError,),
    ),
    Mutation(
        "num_data_workers_negative",
        "inference_loader.num_data_workers",
        -1,
        (ValueError,),
    ),
    Mutation("load_not_bool", "inference_loader.load", "yes", (TypeError,)),
    Mutation(
        "num_output_sampling_zero", "writer.num_output_sampling", 0, (ValueError,)
    ),
    Mutation(
        "predictor_nested_config",
        "writer.predictor.config",
        {"num_latent_samples": 1},
        (ValueError,),
    ),
    Mutation(
        "num_latent_samples_bool",
        "writer.predictor.num_latent_samples",
        True,
        (ValueError,),
    ),
]


PREPROCESSING_REJECTION_CASES = [
    ("string_instead_of_list", lambda steps: "flattener"),
    ("mapping_instead_of_list", lambda steps: {"name": "flattener"}),
]

WRONG_TRAINING_VARIABLES = [
    Mutation(
        "time_features_unsupported",
        "train_loader.time_features",
        ["hour_sin"],
        (ValueError,),
    ),
    Mutation(
        "time_features_wrong_type",
        "train_loader.time_features",
        "init_time",
        (TypeError,),
    ),
    Mutation(
        "time_features_in_dataset",
        "train_loader.dataset.time_features",
        [INIT_TIME_DIM],
        (ValueError,),
    ),
    Mutation(
        "lead_months_used", "train_loader.dataset.lead_months", [1], (ValueError,)
    ),
    Mutation(
        "lead_times_wrong_type", "train_loader.dataset.lead_times", "1-1", (TypeError,)
    ),
    Mutation(
        "num_data_workers_negative", "train_loader.num_data_workers", -1, (ValueError,)
    ),
]

WRONG_INFERENCE_VARIABLES = [
    Mutation(
        "years_reversed",
        "inference_loader.inference_years_slice",
        [2021, 2020],
        (ValueError,),
    ),
    Mutation("load_not_bool", "inference_loader.load", "yes", (TypeError,)),
    Mutation("batch_size_zero", "inference_loader.batch_size", 0, (ValueError,)),
    Mutation(
        "num_output_sampling_zero", "writer.num_output_sampling", 0, (ValueError,)
    ),
    Mutation(
        "num_latent_samples_bool",
        "writer.predictor.num_latent_samples",
        True,
        (ValueError,),
    ),
]

WRONG_TRAINING_SOURCES = [
    ("unknown_source", ("forecast", "precipitation")),
    ("missing_forecast", ("condition", "reference")),
    ("missing_forecast_with_unknown", ("reference", "precipitation")),
]

WRONG_INFERENCE_SOURCES = [
    ("unknown_source", ("forecast", "precipitation")),
    ("missing_forecast", ("condition", "reference")),
]


def check_training_rejects(mutations, error_types, case_dir):
    config = build_training_fixture_config(experiment_dir=Path(case_dir) / "model")

    for path, value in mutations:
        set_path(config, path, value)

    write_yaml(config, Path(case_dir) / "training_config.yaml")

    expect_rejection(lambda: validate_training_config(config), error_types, case_dir)


def check_inference_rejects(mutations, error_types, case_dir):
    config = load_base_inference_config()

    for path, value in mutations:
        set_path(config, path, value)

    write_yaml(config, Path(case_dir) / "inference_config.yaml")

    expect_rejection(lambda: validate_inference_config(config), error_types, case_dir)


def check_preprocessing_rejects(transform, case_dir):
    expect_rejection(
        lambda: build_training_fixture_config(
            preprocessing_transform=transform,
            experiment_dir=Path(case_dir) / "model",
        ),
        (TypeError,),
        case_dir,
    )


def check_training_sources_reject(sources, case_dir):
    expect_rejection(
        lambda: build_training_fixture_config(
            sources,
            experiment_dir=Path(case_dir) / "model",
        ),
        (ValueError,),
        case_dir,
    )


def check_inference_sources_reject(sources, case_dir):
    base_config = load_base_inference_config()

    expect_rejection(
        lambda: apply_inference_sources(deepcopy(base_config), sources),
        (ValueError,),
        case_dir,
    )


def raise_setup_error(message, case_dir):
    raise RuntimeError(message)


def build_error_validation_cases():
    cases = []

    for mutation in TRAINING_VALIDATION_CASES:
        cases.append(
            TestCase(
                name=f"validation_training_{mutation.label}",
                category="error_validation",
                run=partial(
                    check_training_rejects,
                    [(mutation.path, mutation.value)],
                    mutation.errors,
                ),
            )
        )

    for mutation in INFERENCE_VALIDATION_CASES:
        cases.append(
            TestCase(
                name=f"validation_inference_{mutation.label}",
                category="error_validation",
                run=partial(
                    check_inference_rejects,
                    [(mutation.path, mutation.value)],
                    mutation.errors,
                ),
            )
        )

    for label, transform in PREPROCESSING_REJECTION_CASES:
        cases.append(
            TestCase(
                name=f"validation_preprocessing_{label}",
                category="error_validation",
                run=partial(check_preprocessing_rejects, transform),
            )
        )

    return cases


def build_wrong_variable_cases():
    cases = []

    for mutation in WRONG_TRAINING_VARIABLES:
        cases.append(
            TestCase(
                name=f"wrong_training_{mutation.label}",
                category="wrong_variables",
                run=partial(
                    check_training_rejects,
                    [(mutation.path, mutation.value)],
                    mutation.errors,
                ),
            )
        )

    for first, second in combinations(WRONG_TRAINING_VARIABLES, 2):
        if first.path == second.path:
            continue

        cases.append(
            TestCase(
                name=f"wrong_training_{first.label}__{second.label}",
                category="wrong_variables",
                run=partial(
                    check_training_rejects,
                    [(first.path, first.value), (second.path, second.value)],
                    tuple(dict.fromkeys(first.errors + second.errors)),
                ),
            )
        )

    for mutation in WRONG_INFERENCE_VARIABLES:
        cases.append(
            TestCase(
                name=f"wrong_inference_{mutation.label}",
                category="wrong_variables",
                run=partial(
                    check_inference_rejects,
                    [(mutation.path, mutation.value)],
                    mutation.errors,
                ),
            )
        )

    for first, second in combinations(WRONG_INFERENCE_VARIABLES, 2):
        if first.path == second.path:
            continue

        cases.append(
            TestCase(
                name=f"wrong_inference_{first.label}__{second.label}",
                category="wrong_variables",
                run=partial(
                    check_inference_rejects,
                    [(first.path, first.value), (second.path, second.value)],
                    tuple(dict.fromkeys(first.errors + second.errors)),
                ),
            )
        )

    for label, sources in WRONG_TRAINING_SOURCES:
        cases.append(
            TestCase(
                name=f"wrong_training_sources_{label}",
                category="wrong_variables",
                run=partial(check_training_sources_reject, sources),
            )
        )

    for label, sources in WRONG_INFERENCE_SOURCES:
        cases.append(
            TestCase(
                name=f"wrong_inference_sources_{label}",
                category="wrong_variables",
                run=partial(check_inference_sources_reject, sources),
            )
        )

    return cases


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
        for variant_name, transform in PREPROCESSING_VARIANTS.items():
            if variant_name == "base_pipeline":
                name = model_name
            else:
                name = f"{model_name}__preprocessing_{variant_name}"

            cases.append(
                make_training_case(
                    name,
                    sources,
                    transform=transform,
                    transform_name=variant_name,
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


def build_inference_cases():
    inference_main = get_inference_main()
    base_config = load_base_inference_config()

    cases = []

    for model_name, model_sources in TRAINING_SOURCE_COMBOS.items():
        model_dir = model_dir_for(model_name)

        for sources in INFERENCE_SOURCE_COMBOS:
            matches = set(sources) == set(model_sources)

            parameter_sets = [baseline_case_from_config(base_config)]

            if matches and RUN_INFERENCE_GRID:
                parameter_sets += generate_inference_cases()

            for parameters in parameter_sets:
                case_name = clean_name(
                    f"infer_{model_name}__inputs_{'_'.join(sources)}__{parameters['name']}"
                )
                case_dir = CASE_DIR / case_name

                reason = ""
                if not matches:
                    reason = (
                        f"Inference inputs {list(sources)} do not match the "
                        f"{model_name} training sources {list(model_sources)}."
                    )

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
                        expected_result="PASS" if matches else "FAIL",
                        expected_failure_reason=reason,
                        params={
                            "model": model_name,
                            "training_sources": "+".join(model_sources),
                            "inference_sources": "+".join(sources),
                            **{key: parameters[key] for key in GRID_KEYS},
                            "config_path": str(case_dir / "inference_config.yaml"),
                            "log_path": str(case_dir / "inference.log"),
                        },
                    )
                )

    if MAX_INFERENCE_CASES is not None:
        cases = cases[:MAX_INFERENCE_CASES]

    return cases


def build_category(label, builder):
    try:
        return builder()
    except Exception as exc:
        message = f"{label} cases could not be built: {type(exc).__name__}: {exc}"
        return [
            TestCase(
                name=f"setup_{label}",
                category="setup",
                run=partial(raise_setup_error, message),
            )
        ]


def run_case(case):
    case_dir = CASE_DIR / clean_name(case.name)

    if case_dir.exists():
        shutil.rmtree(case_dir)

    case_dir.mkdir(parents=True, exist_ok=True)

    case_log = case_dir / "case.log"
    error = ""

    try:
        case.run(case_dir)
        passed = True
    except KeyboardInterrupt:
        error = "KeyboardInterrupt: case was interrupted by the user."
        append_message_to_log(case_log, error)
        record_result(case, False, error, case_dir)
        raise
    except Exception as exc:
        passed = False
        error = f"{type(exc).__name__}: {exc}"
        append_exception_to_log(case_log)

    append_message_to_log(
        case_log,
        f"result={'PASS' if passed else 'FAIL'} expected={case.expected_result} error={error}",
    )

    case.params.setdefault("log_path", str(case_log))

    for name in ("training_config.yaml", "inference_config.yaml"):
        if (case_dir / name).exists():
            case.params.setdefault("config_path", str(case_dir / name))

    record_result(case, passed, error, case_dir)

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

    if RUN_ERROR_VALIDATION:
        cases += build_category("error_validation", build_error_validation_cases)

    if RUN_WRONG_VARIABLES:
        cases += build_category("wrong_variables", build_wrong_variable_cases)

    if RUN_TRAINING:
        cases += build_category("training", build_training_cases)

    if RUN_INFERENCE:
        cases += build_category("inference", build_inference_cases)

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

    if tally.unexpected_failures or tally.unexpected_passes:
        problems = []

        if tally.unexpected_failures:
            problems.append(f"{len(tally.unexpected_failures)} unexpected failure(s)")

        if tally.unexpected_passes:
            problems.append(f"{len(tally.unexpected_passes)} unexpected pass(es)")

        raise RuntimeError(
            "Integration suite completed with "
            + " and ".join(problems)
            + f". See {RESULTS_CSV} (filter outcome == 'unexpected') and {CASE_DIR}."
        )

    print("Integration suite completed successfully.")


if __name__ == "__main__":
    main()
