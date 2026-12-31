from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence


_LONG_FLAG = re.compile(r"--[a-zA-Z0-9][a-zA-Z0-9-]*")


def supported_flags(help_text: str) -> frozenset[str]:
    return frozenset(_LONG_FLAG.findall(help_text))


class SearchSpace:
    """Discrete runtime dimensions confirmed by one llama-server build's help."""

    def __init__(self, model_id: str, values: Mapping[str, Sequence[int]]) -> None:
        if not model_id.strip():
            raise ValueError("model_id cannot be empty")
        if not values:
            raise ValueError("search space must include at least one parameter")
        normalized: dict[str, tuple[int, ...]] = {}
        for flag in sorted(values):
            candidates = tuple(values[flag])
            if not candidates:
                raise ValueError(f"{flag} must have at least one allowed value")
            if len(set(candidates)) != len(candidates):
                raise ValueError(f"{flag} contains a duplicate allowed value")
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in candidates):
                raise ValueError(f"{flag} values must be non-negative integers")
            normalized[flag] = candidates
        self.model_id = model_id
        self._values = normalized

    @classmethod
    def from_help(
        cls,
        model_id: str,
        help_text: str,
        values: Mapping[str, Sequence[int]],
    ) -> SearchSpace:
        available = supported_flags(help_text)
        unsupported = sorted(set(values) - available)
        if unsupported:
            raise ValueError(f"parameter flag not supported by installed llama-server: {unsupported}")
        return cls(model_id, values)

    @property
    def flags(self) -> tuple[str, ...]:
        return tuple(self._values)

    @property
    def dimensions(self) -> int:
        return len(self._values)

    @property
    def cardinality(self) -> int:
        total = 1
        for values in self._values.values():
            total *= len(values)
        return total

    @property
    def allowed_values(self) -> dict[str, tuple[int, ...]]:
        return dict(self._values)

    def decode(self, coordinates: Sequence[float]) -> dict[str, int]:
        if len(coordinates) != self.dimensions:
            raise ValueError(f"expected one coordinate per parameter ({self.dimensions})")
        result: dict[str, int] = {}
        for flag, coordinate in zip(self.flags, coordinates, strict=True):
            value = float(coordinate)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("coordinates must be finite values between 0 and 1")
            choices = self._values[flag]
            index = min(int(value * len(choices)), len(choices) - 1)
            result[flag] = choices[index]
        return result

    def encode(self, parameters: Mapping[str, int]) -> tuple[float, ...]:
        self.validate(parameters)
        coordinates: list[float] = []
        for flag in self.flags:
            choices = self._values[flag]
            index = choices.index(parameters[flag])
            coordinates.append(index / (len(choices) - 1) if len(choices) > 1 else 0.5)
        return tuple(coordinates)

    def validate(self, parameters: Mapping[str, int]) -> None:
        if set(parameters) != set(self.flags):
            raise ValueError("configuration parameters must match the discovered search space")
        for flag, value in parameters.items():
            if isinstance(value, bool) or not isinstance(value, int) or value not in self._values[flag]:
                raise ValueError(f"{flag} value is outside the configured allowed values")
