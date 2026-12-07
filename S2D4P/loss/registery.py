import dacite
import dataclasses
import inspect


class Registery:
    """
    Registry for named classes.

    Registered classes can be retrieved and instantiated by name using optional
    configuration data.
    """

    def __init__(self):
        """
        Initialize an empty class registry.
        """
        self._modules = {}

    def register(self, name: str):
        """
        Create a decorator that registers a class under a unique name.

        Parameters
        ----------
        name : str
            Name used to identify the registered class.

        Returns
        -------
        Callable
            Decorator that registers and returns the supplied class.

        Raises
        ------
        TypeError
            If ``name`` is not a string.
        ValueError
            If ``name`` is empty or has already been registered.
        """
        if not isinstance(name, str):
            raise TypeError(f"Name must be string, got {type(name)}.")

        if not name:
            raise ValueError("Name cannot be empty string.")

        if name in self._modules:
            raise ValueError(
                f"Name {name!r} already registered. Available: {self.available()}"
            )

        def decorator(cls):
            """
            Register a class under the configured name.

            Parameters
            ----------
            cls : type
                Class to register.

            Returns
            -------
            type
                Registered class, returned unchanged.

            Raises
            ------
            TypeError
                If the decorated object is not a class.
            """
            if not inspect.isclass(cls):
                raise TypeError(
                    f"Can only register classes. Got {type(cls).__name__} for {name!r}."
                )

            self._modules[name] = cls
            return cls

        return decorator

    def get(self, name, config=None):
        """
        Retrieve and instantiate a registered class.

        Dictionary configurations are expanded into constructor arguments. Dataclass
        types are constructed using strict field matching, while other dictionary
        configurations are passed as keyword arguments. Non-dictionary configuration
        values are passed as a single positional argument.

        Parameters
        ----------
        name : str
            Name identifying the registered class.
        config : Any
            Configuration used to construct the registered class.

        Returns
        -------
        Any
            Instance of the registered class.

        Raises
        ------
        KeyError
            If ``name`` is not registered.
        """
        if name not in self._modules:
            raise KeyError(f"{name} not registered. should be in {self.available()}")

        config = dict(config or {})
        cls = self._modules[name]

        if isinstance(config, dict):
            if dataclasses.is_dataclass(cls):
                return dacite.from_dict(
                    data_class=cls,
                    data=config,
                    config=dacite.Config(strict=True),
                )
            else:
                allowed = set(inspect.signature(cls).parameters)
                unknown = set(config) - allowed
                if unknown:
                    raise ValueError(
                        f"Unknown arguments for {name!r}: {sorted(unknown)}."
                    )

                return cls(**config)

        else:
            return cls(config)

    def available(self):
        """
        Return the names of all registered classes.

        Returns
        -------
        list[str]
            Names currently available in the registry.
        """
        return list(self._modules.keys())
