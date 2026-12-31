from __future__ import annotations

from collections.abc import Mapping
from typing import Literal


Method = Literal["sobol", "tpe", "mopso", "nsga2"]
METHOD_ORDER: tuple[Method, ...] = ("sobol", "tpe", "mopso", "nsga2")


class SearchComplete(RuntimeError):
    pass


class SearchBudget:
    """Explicit per-method evaluation allocation with deterministic round-robin use."""

    def __init__(self, allocations: Mapping[str, int]) -> None:
        if set(allocations) != set(METHOD_ORDER):
            raise ValueError("allocations must define exactly the four search methods")
        values: dict[Method, int] = {}
        for method in METHOD_ORDER:
            amount = allocations[method]
            if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
                raise ValueError("method allocations must be non-negative integers")
            values[method] = amount
        if not any(values.values()):
            raise ValueError("search budget must allocate at least one evaluation")
        self._allocations = values
        self._used: dict[Method, int] = {method: 0 for method in METHOD_ORDER}
        self._cursor = 0

    @property
    def allocations(self) -> dict[Method, int]:
        return dict(self._allocations)

    @property
    def used(self) -> dict[Method, int]:
        return dict(self._used)

    @property
    def remaining(self) -> dict[Method, int]:
        return {method: self._allocations[method] - self._used[method] for method in METHOD_ORDER}

    @property
    def total(self) -> int:
        return sum(self._allocations.values())

    def next_method(self) -> Method:
        for offset in range(len(METHOD_ORDER)):
            index = (self._cursor + offset) % len(METHOD_ORDER)
            method = METHOD_ORDER[index]
            if self._used[method] < self._allocations[method]:
                self._used[method] += 1
                self._cursor = (index + 1) % len(METHOD_ORDER)
                return method
        raise SearchComplete("all configured method budgets have been used")

    def snapshot(self) -> dict[str, object]:
        return {"allocations": self.allocations, "used": self.used, "cursor": self._cursor}

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, object]) -> SearchBudget:
        try:
            if set(snapshot) != {"allocations", "used", "cursor"}:
                raise ValueError
            allocations = snapshot["allocations"]
            used = snapshot["used"]
            cursor = snapshot["cursor"]
            if not isinstance(allocations, Mapping) or not isinstance(used, Mapping):
                raise ValueError
            budget = cls(allocations)
            if set(used) != set(METHOD_ORDER):
                raise ValueError
            for method in METHOD_ORDER:
                amount = used[method]
                if isinstance(amount, bool) or not isinstance(amount, int):
                    raise ValueError
                if not 0 <= amount <= budget._allocations[method]:
                    raise ValueError
                budget._used[method] = amount
            if isinstance(cursor, bool) or not isinstance(cursor, int) or not 0 <= cursor < len(METHOD_ORDER):
                raise ValueError
            budget._cursor = cursor
            return budget
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid search budget snapshot") from exc
