import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import dacite
import pytest

from S2D4P.loss.registery import Registery


@dataclasses.dataclass
class ExampleDataclass:
    name: str
    count: int = 1


@dataclasses.dataclass
class NestedDataclass:
    enabled: bool


@dataclasses.dataclass
class ExampleNestedDataclass:
    name: str
    nested: NestedDataclass


@dataclasses.dataclass
class DefaultDataclass:
    name: str = "default"
    count: int = 1


class ExampleClass:
    def __init__(
        self,
        name=None,
        count=1,
    ):
        self.name = name
        self.count = count


class VariadicClass:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class PositionalConfigClass:
    def __init__(self, config):
        self.config = config


class NoArgumentClass:
    def __init__(self):
        self.initialized = True


class TestGetErrors:
    def test_unregistered_name_raises_value_error(self):
        registry = Registery()

        with pytest.raises(
            KeyError,
            match="missing not registered",
        ):
            registry.get("missing")

    def test_unregistered_error_lists_available_names(self):
        registry = Registery()
        registry.register("first")(ExampleClass)
        registry.register("second")(ExampleDataclass)

        with pytest.raises(KeyError) as exc_info:
            registry.get("missing")

        message = str(exc_info.value)

        assert "first" in message
        assert "second" in message

    def test_failed_lookup_does_not_modify_registry(self):
        registry = Registery()
        registry.register("example")(ExampleClass)
        original_modules = registry._modules.copy()

        with pytest.raises(KeyError):
            registry.get("missing")

        assert registry._modules == original_modules


class TestGetDataclass:
    def test_dictionary_constructs_dataclass(self):
        registry = Registery()
        registry.register("example")(ExampleDataclass)

        result = registry.get(
            "example",
            {
                "name": "test",
                "count": 3,
            },
        )

        assert result == ExampleDataclass(
            name="test",
            count=3,
        )

    def test_dictionary_uses_dataclass_default_values(self):
        registry = Registery()
        registry.register("example")(ExampleDataclass)

        result = registry.get(
            "example",
            {
                "name": "test",
            },
        )

        assert result == ExampleDataclass(
            name="test",
            count=1,
        )

    def test_empty_dictionary_constructs_default_dataclass(self):
        registry = Registery()
        registry.register("default")(DefaultDataclass)

        result = registry.get(
            "default",
            {},
        )

        assert result == DefaultDataclass()

    def test_nested_dictionary_constructs_nested_dataclass(self):
        registry = Registery()
        registry.register("nested")(ExampleNestedDataclass)

        result = registry.get(
            "nested",
            {
                "name": "outer",
                "nested": {
                    "enabled": True,
                },
            },
        )

        assert result == ExampleNestedDataclass(
            name="outer",
            nested=NestedDataclass(enabled=True),
        )

    def test_unexpected_dataclass_field_is_rejected(self):
        registry = Registery()
        registry.register("example")(ExampleDataclass)

        with pytest.raises(dacite.UnexpectedDataError):
            registry.get(
                "example",
                {
                    "name": "test",
                    "unexpected": "value",
                },
            )

    def test_missing_required_dataclass_field_is_rejected(self):
        registry = Registery()
        registry.register("example")(ExampleDataclass)

        with pytest.raises(dacite.MissingValueError):
            registry.get(
                "example",
                {
                    "count": 3,
                },
            )

    def test_wrong_dataclass_field_type_is_rejected(self):
        registry = Registery()
        registry.register("example")(ExampleDataclass)

        with pytest.raises(dacite.WrongTypeError):
            registry.get(
                "example",
                {
                    "name": "test",
                    "count": "invalid",
                },
            )

    def test_dataclass_uses_strict_dacite_config(self):
        registry = Registery()
        registry.register("example")(ExampleDataclass)
        expected = ExampleDataclass(
            name="constructed",
            count=5,
        )

        with patch.object(
            dacite,
            "from_dict",
            return_value=expected,
        ) as from_dict:
            result = registry.get(
                "example",
                {
                    "name": "test",
                    "count": 2,
                },
            )

        assert result is expected

        from_dict.assert_called_once()
        call = from_dict.call_args

        assert call.kwargs["data_class"] is ExampleDataclass
        assert call.kwargs["data"] == {
            "name": "test",
            "count": 2,
        }
        assert isinstance(
            call.kwargs["config"],
            dacite.Config,
        )
        assert call.kwargs["config"].strict is True

    def test_dataclass_input_dictionary_is_not_modified(self):
        registry = Registery()
        registry.register("example")(ExampleDataclass)

        config = {
            "name": "test",
            "count": 3,
        }
        original = config.copy()

        registry.get(
            "example",
            config,
        )

        assert config == original


class TestGetRegularClass:
    def test_dictionary_is_expanded_as_keyword_arguments(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        result = registry.get(
            "example",
            {
                "name": "test",
                "count": 4,
            },
        )

        assert isinstance(result, ExampleClass)
        assert result.name == "test"
        assert result.count == 4

    def test_dictionary_uses_constructor_defaults(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        result = registry.get(
            "example",
            {
                "name": "test",
            },
        )

        assert result.name == "test"
        assert result.count == 1

    def test_empty_dictionary_constructs_class_without_arguments(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        result = registry.get(
            "example",
            {},
        )

        assert result.name is None
        assert result.count == 1

    def test_unknown_keyword_argument_is_rejected(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        with pytest.raises(
            ValueError,
            match="Unknown arguments",
        ):
            registry.get(
                "example",
                {
                    "unknown": "value",
                },
            )

    def test_input_dictionary_is_not_modified(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        config = {
            "name": "test",
            "count": 3,
        }
        original = config.copy()

        registry.get(
            "example",
            config,
        )

        assert config == original


class TestRegister:
    def test_non_string_name_raises_type_error(self):
        registry = Registery()

        with pytest.raises(TypeError, match="Name must be string"):
            registry.register(1)

    def test_empty_name_raises_value_error(self):
        registry = Registery()

        with pytest.raises(ValueError, match="cannot be empty"):
            registry.register("")

    def test_duplicate_name_raises_value_error(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        with pytest.raises(ValueError, match="already registered"):
            registry.register("example")(ExampleDataclass)

    def test_non_class_raises_type_error(self):
        registry = Registery()

        with pytest.raises(TypeError, match="Can only register classes"):
            registry.register("function")(lambda: None)

    def test_decorator_returns_class_unchanged(self):
        registry = Registery()

        decorated = registry.register("example")(ExampleClass)

        assert decorated is ExampleClass

    def test_registered_class_is_stored_under_name(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        assert registry._modules["example"] is ExampleClass


class TestAvailable:
    def test_empty_registry_has_no_names(self):
        assert Registery().available() == []

    def test_available_lists_names_in_registration_order(self):
        registry = Registery()
        registry.register("first")(ExampleClass)
        registry.register("second")(ExampleDataclass)

        assert registry.available() == ["first", "second"]


class TestGetEdgeCases:
    def test_missing_name_error_includes_requested_name(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        with pytest.raises(KeyError, match="missing not registered"):
            registry.get("missing")

    def test_none_config_constructs_regular_class_with_defaults(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        result = registry.get("example", None)

        assert result.name is None
        assert result.count == 1

    def test_none_config_constructs_dataclass_with_defaults(self):
        registry = Registery()
        registry.register("default")(DefaultDataclass)

        result = registry.get("default", None)

        assert result == DefaultDataclass()

    def test_get_returns_new_instance_each_call(self):
        registry = Registery()
        registry.register("example")(ExampleClass)

        first = registry.get("example", {"name": "a"})
        second = registry.get("example", {"name": "a"})

        assert first is not second
