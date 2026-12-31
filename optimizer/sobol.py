from __future__ import annotations

import itertools
import math
from collections.abc import MutableSet
from dataclasses import dataclass

from scipy.stats import qmc

from .pareto import configuration_key
from .search_space import SearchSpace


class SearchSpaceExhausted(RuntimeError):
    pass


@dataclass(frozen=True)
class SobolProposal:
    model_id: str
    parameters: dict[str, int]
    configuration_id: str


class SobolSampler:
    """Generate deterministic Sobol coverage over one model's discrete space."""

    def __init__(self, space: SearchSpace, seed: int | None = None) -> None:
        self.space = space
        self.seed = seed

    def sample(self, count: int, seen: MutableSet[str]) -> list[SobolProposal]:
        if count < 1:
            raise ValueError("sample count must be positive")
        if not hasattr(seen, "add"):
            raise TypeError("seen must be a mutable set of configuration IDs")
        allowed = self.space.allowed_values
        capacity = math.prod(len(allowed[flag]) for flag in self.space.flags)
        if count > capacity:
            raise SearchSpaceExhausted("requested Sobol budget exceeds the discrete search space")

        valid_keys: set[str] | None = None
        if capacity <= 65536:
            valid_keys = {
                configuration_key(self.space.model_id, dict(zip(self.space.flags, values, strict=True)))
                for values in itertools.product(*(allowed[flag] for flag in self.space.flags))
            }
            if count > len(valid_keys - seen):
                raise SearchSpaceExhausted("requested Sobol budget exceeds remaining configurations")

        proposals: list[SobolProposal] = []
        exponent = max(1, math.ceil(math.log2(count * 4)))
        while exponent <= 18:
            points = qmc.Sobol(d=self.space.dimensions, scramble=True, rng=self.seed).random_base2(exponent)
            for point in points:
                parameters = self.space.decode(point)
                config_id = configuration_key(self.space.model_id, parameters)
                if config_id in seen:
                    continue
                seen.add(config_id)
                proposals.append(SobolProposal(self.space.model_id, parameters, config_id))
                if len(proposals) == count:
                    return proposals
            if valid_keys is not None and len(valid_keys - seen) < count - len(proposals):
                break
            exponent += 1
        raise SearchSpaceExhausted("Sobol sequence could not produce enough unique configurations")
