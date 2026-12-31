from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, MutableSet
from dataclasses import dataclass
from typing import Any, Literal

import optuna
from optuna.trial import create_trial

from .pareto import configuration_key
from .search_space import SearchSpace


Method = Literal["tpe", "nsga2"]


class SearchSpaceExhausted(RuntimeError):
    pass


@dataclass(frozen=True)
class SamplerProposal:
    method: Method
    model_id: str
    parameters: dict[str, int]
    configuration_id: str


class OptunaSampler:
    """TPE or NSGA-II proposal adapter seeded from the shared evaluation history."""

    def __init__(
        self,
        space: SearchSpace,
        method: Method,
        seed: int | None = None,
        startup_trials: int = 10,
        population_size: int = 12,
    ) -> None:
        if method not in {"tpe", "nsga2"}:
            raise ValueError(f"unsupported Optuna sampler method: {method}")
        if startup_trials < 1 or population_size < 2:
            raise ValueError("startup_trials and population_size are below their minimum")
        self.space = space
        self.method = method
        self.seed = seed
        self.startup_trials = startup_trials
        self.population_size = population_size

    def sample(
        self,
        count: int,
        history: Iterable[dict[str, Any]],
        seen: MutableSet[str],
    ) -> list[SamplerProposal]:
        if count != 1:
            raise ValueError("request one proposal so each method can see the latest shared history")
        if not hasattr(seen, "add"):
            raise TypeError("seen must be a mutable set of configuration IDs")

        study = optuna.create_study(
            directions=("maximize", "minimize"),
            sampler=self._sampler(),
        )
        distributions = {
            flag: optuna.distributions.IntDistribution(0, len(values) - 1)
            for flag, values in self.space.allowed_values.items()
        }
        for item in history:
            if item.get("model_id") != self.space.model_id:
                continue
            parameters = item.get("parameters")
            if not isinstance(parameters, dict) or item.get("status", "ok") != "ok":
                continue
            try:
                self.space.validate(parameters)
                ndcg = float(item["ndcg"])
                latency = float(item["latency_ms"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(ndcg) or not 0 <= ndcg <= 1 or not math.isfinite(latency) or latency <= 0:
                continue
            study.add_trial(create_trial(
                params={flag: self.space.allowed_values[flag].index(value)
                        for flag, value in parameters.items()},
                distributions=distributions,
                values=(ndcg, latency),
                user_attrs={"origin_method": item.get("method", "unknown")},
            ))

        available = self._remaining_configurations(seen)
        if count > available:
            raise SearchSpaceExhausted("requested sampler budget exceeds remaining configurations")

        proposals: list[SamplerProposal] = []
        attempts = max(100, min(self.space.cardinality * 4, 100000))
        while len(proposals) < count and attempts > 0:
            trial = study.ask()
            indices = {
                flag: trial.suggest_int(flag, 0, len(values) - 1)
                for flag, values in self.space.allowed_values.items()
            }
            parameters = {
                flag: self.space.allowed_values[flag][index]
                for flag, index in indices.items()
            }
            config_id = configuration_key(self.space.model_id, parameters)
            if config_id in seen:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                attempts -= 1
                continue
            seen.add(config_id)
            proposals.append(SamplerProposal(self.method, self.space.model_id,
                                             parameters, config_id))
            attempts -= 1
        if len(proposals) != count:
            raise SearchSpaceExhausted("sampler could not find enough unique configurations")
        return proposals

    def _sampler(self) -> optuna.samplers.BaseSampler:
        if self.method == "tpe":
            return optuna.samplers.TPESampler(
                seed=self.seed,
                n_startup_trials=self.startup_trials,
                multivariate=True,
            )
        return optuna.samplers.NSGAIISampler(
            seed=self.seed,
            population_size=self.population_size,
        )

    def _remaining_configurations(self, seen: MutableSet[str]) -> int:
        if self.space.cardinality > 65536:
            return self.space.cardinality
        allowed = self.space.allowed_values
        all_ids = {
            configuration_key(self.space.model_id, dict(zip(self.space.flags, values, strict=True)))
            for values in itertools.product(*(allowed[flag] for flag in self.space.flags))
        }
        return len(all_ids - seen)
