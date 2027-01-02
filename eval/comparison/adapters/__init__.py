"""Shared interface for model builders."""

from dataclasses import dataclass, field
from typing import Callable


class Unavailable(Exception):
    """A required baseline or provider is unavailable."""


@dataclass
class BuiltModel:
    model: object
    build_time_s: float | str
    rebuild: Callable | None = None
    details: dict = field(default_factory=dict)


@dataclass
class Adapter:
    name: str
    settings: dict
    build: Callable[[], BuiltModel]
