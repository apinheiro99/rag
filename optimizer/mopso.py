from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, MutableSet
from dataclasses import dataclass
from typing import Any

from .pareto import ParetoArchive, configuration_key, dominates
from .search_space import SearchSpace


class SearchSpaceExhausted(RuntimeError):
    pass


@dataclass(frozen=True)
class ParticleProposal:
    particle_id: int
    model_id: str
    parameters: dict[str, int]
    configuration_id: str


@dataclass
class _Particle:
    position: list[float]
    velocity: list[float]
    best_position: list[float] | None = None
    best_metrics: dict[str, float] | None = None


class DiscreteMOPSO:
    """Multi-objective PSO over discrete, build-verified runtime parameters."""

    def __init__(
        self,
        space: SearchSpace,
        population_size: int = 12,
        seed: int | None = None,
        inertia: float = 0.55,
        cognitive: float = 1.4,
        social: float = 1.4,
        max_velocity: float = 0.2,
    ) -> None:
        if population_size < 1:
            raise ValueError("population_size must be positive")
        if not 0 < max_velocity <= 1:
            raise ValueError("max_velocity must be between 0 and 1")
        self.space = space
        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social
        self.max_velocity = max_velocity
        self._random = random.Random(seed)
        self._particles = [self._new_particle() for _ in range(population_size)]
        self._pending: dict[int, ParticleProposal] = {}
        self._cursor = 0
        self.archive = ParetoArchive()

    def seed_history(self, observations: Iterable[Mapping[str, Any]]) -> None:
        """Restore the external leaders from the shared run history."""
        for item in observations:
            if item.get("model_id") != self.space.model_id:
                continue
            if item.get("status") != "ok":
                continue
            parameters = item.get("parameters")
            ndcg = item.get("ndcg", item.get("ndcg_mean"))
            latency = item.get("latency_ms", item.get("latency_ms_mean"))
            if not isinstance(parameters, Mapping) or ndcg is None or latency is None:
                continue
            try:
                self.archive.add(
                    self.space.model_id,
                    parameters,
                    float(ndcg),
                    float(latency),
                    str(item.get("method") or "history"),
                )
            except (TypeError, ValueError):
                continue

    def _new_particle(self) -> _Particle:
        return _Particle(
            position=[self._random.random() for _ in range(self.space.dimensions)],
            velocity=[self._random.uniform(-self.max_velocity, self.max_velocity)
                      for _ in range(self.space.dimensions)],
        )

    def propose(self, seen: MutableSet[str]) -> ParticleProposal:
        if not hasattr(seen, "add"):
            raise TypeError("seen must be a mutable set of configuration IDs")
        available = [index for index in range(len(self._particles)) if index not in self._pending]
        if not available:
            raise RuntimeError("all MOPSO particles already have an outstanding proposal")
        start = self._cursor % len(self._particles)
        particle_ids = sorted(available, key=lambda item: (item - start) % len(self._particles))
        for particle_id in particle_ids:
            particle = self._particles[particle_id]
            for _ in range(64):
                parameters = self.space.decode(particle.position)
                config_id = configuration_key(self.space.model_id, parameters)
                if config_id not in seen:
                    proposal = ParticleProposal(particle_id, self.space.model_id,
                                                parameters, config_id)
                    seen.add(config_id)
                    self._pending[particle_id] = proposal
                    self._cursor = (particle_id + 1) % len(self._particles)
                    return proposal
                self._randomize(particle)
        raise SearchSpaceExhausted("no unevaluated configuration found for MOPSO")

    def observe(
        self,
        particle_id: int,
        ndcg: float | None,
        latency_ms: float | None,
    ) -> None:
        proposal = self._pending.get(particle_id)
        if proposal is None:
            raise ValueError("particle has no outstanding proposal")
        if ndcg is None and latency_ms is None:
            del self._pending[particle_id]
            self._randomize(self._particles[particle_id])
            return
        if ndcg is None or latency_ms is None:
            raise ValueError("ndcg and latency_ms must both be present or both be absent")

        metrics = {"ndcg": float(ndcg), "latency_ms": float(latency_ms)}
        self.archive.add(proposal.model_id, proposal.parameters, metrics["ndcg"],
                         metrics["latency_ms"], "mopso")
        particle = self._particles[particle_id]
        best = particle.best_metrics
        if best is None or dominates(metrics, best) or (
            not dominates(best, metrics) and self._random.random() < 0.5
        ):
            particle.best_position = self.space.encode(proposal.parameters)
            particle.best_metrics = metrics
        del self._pending[particle_id]
        self._move(particle)

    def _move(self, particle: _Particle) -> None:
        leaders = self.archive.for_model(self.space.model_id)
        if not leaders:
            self._randomize(particle)
            return
        leader = self.space.encode(self._random.choice(leaders)["parameters"])
        personal = particle.best_position or particle.position
        for index, position in enumerate(particle.position):
            velocity = (
                self.inertia * particle.velocity[index]
                + self.cognitive * self._random.random() * (personal[index] - position)
                + self.social * self._random.random() * (leader[index] - position)
            )
            velocity = max(-self.max_velocity, min(self.max_velocity, velocity))
            particle.velocity[index] = velocity
            particle.position[index] = max(0.0, min(1.0, position + velocity))

    def _randomize(self, particle: _Particle) -> None:
        particle.position = [self._random.random() for _ in range(self.space.dimensions)]
        particle.velocity = [self._random.uniform(-self.max_velocity, self.max_velocity)
                             for _ in range(self.space.dimensions)]
