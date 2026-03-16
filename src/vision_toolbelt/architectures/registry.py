"""Registry primitives used across `vision_toolbelt`.

The toolbox follows a config-driven instantiation approach (Hydra/OmegaConf). To keep
components discoverable and composable, we register factories (usually functions that
build and return a component) under a string key.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """A string-keyed registry of factories.

    Registries store callables ("factories") that build a component when invoked.

    Example:
        >>> from torch import nn
        >>> MODELS = Registry[nn.Module]("models")
        >>>
        >>> @MODELS.register("identity")
        ... def build_identity() -> nn.Module:
        ...     return nn.Identity()
        >>>
        >>> model = MODELS.build("identity")

    Args:
        name: Human-readable registry name used in error messages.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._registry: dict[str, Callable[..., T]] = {}

    @property
    def name(self) -> str:
        """Registry name."""

        return self._name

    def register(self, key: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Register a factory under `key`.

        Args:
            key: Unique identifier for the factory (e.g., `"resnet18"`).

        Returns:
            A decorator that registers the decorated callable.

        Raises:
            ValueError: If `key` is already registered.
        """

        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if key in self._registry:
                raise ValueError(f"{key!r} is already registered in registry {self._name!r}.")
            self._registry[key] = factory
            return factory

        return decorator

    def get(self, key: str) -> Callable[..., T]:
        """Return a registered factory.

        Args:
            key: Factory key.

        Returns:
            The factory callable.

        Raises:
            KeyError: If `key` is not registered.
        """

        try:
            return self._registry[key]
        except KeyError as exc:
            raise KeyError(self._missing_key_message(key)) from exc

    def build(self, key: str, /, **kwargs: Any) -> T:
        """Build a component by key.

        Args:
            key: Factory key.
            **kwargs: Keyword arguments forwarded to the registered factory.

        Returns:
            The built component.

        Raises:
            KeyError: If `key` is not registered.
        """

        return self.get(key)(**kwargs)

    def keys(self) -> list[str]:
        """List registered keys (stable insertion order)."""

        return list(self._registry.keys())

    def as_mapping(self) -> Mapping[str, Callable[..., T]]:
        """Return a read-only view of the registry."""

        return self._registry

    def __contains__(self, key: object) -> bool:
        """Return True if `key` is registered."""

        return key in self._registry

    def __iter__(self) -> Iterator[str]:
        """Iterate over registered keys."""

        return iter(self._registry)

    def __len__(self) -> int:
        """Number of registered factories."""

        return len(self._registry)

    def __repr__(self) -> str:
        keys_preview = ", ".join(self.keys()[:5])
        suffix = "" if len(self) <= 5 else f", ... (+{len(self) - 5})"
        return f"Registry(name={self._name!r}, keys=[{keys_preview}{suffix}])"

    def _missing_key_message(self, key: str) -> str:
        available = ", ".join(self.keys())
        available = available if available else "<empty>"
        return f"{key!r} not found in registry {self._name!r}. Available: {available}"


# Global registries (public API)
BACKBONES: Registry[tuple[Any, int]] = Registry("backbones")
MODELS: Registry[Any] = Registry("models")

