import pytest

from optimizer.mopso import DiscreteMOPSO, SearchSpaceExhausted
from optimizer.pareto import configuration_key
from optimizer.search_space import SearchSpace


HELP = "usage: llama-server [options]\n  --ctx-size N\n  --threads N\n"


def make_swarm(seed=7, choices=None):
    choices = choices or [2048, 4096, 8192, 16384]
    space = SearchSpace.from_help("reranker-a", HELP, {"--ctx-size": choices})
    return DiscreteMOPSO(space, population_size=3, seed=seed)


def test_swarm_proposes_only_discovered_discrete_values():
    swarm = make_swarm()
    seen = set()
    proposal = swarm.propose(seen)
    assert proposal.parameters["--ctx-size"] in {2048, 4096, 8192, 16384}
    assert proposal.model_id == "reranker-a"


def test_observation_updates_the_external_per_model_pareto_archive():
    swarm = make_swarm()
    proposal = swarm.propose(set())
    swarm.observe(proposal.particle_id, ndcg=0.9, latency_ms=100)
    assert len(swarm.archive.for_model("reranker-a")) == 1


def test_swarm_uses_seeded_initial_positions_reproducibly():
    first = make_swarm(seed=11).propose(set()).parameters
    second = make_swarm(seed=11).propose(set()).parameters
    assert first == second


def test_swarm_rejects_all_configurations_already_in_shared_cache():
    choices = [2048, 4096]
    swarm = make_swarm(choices=choices)
    seen = {configuration_key("reranker-a", {"--ctx-size": value}) for value in choices}
    with pytest.raises(SearchSpaceExhausted):
        swarm.propose(seen)


def test_failed_evaluation_is_not_added_to_pareto_archive():
    swarm = make_swarm()
    proposal = swarm.propose(set())
    swarm.observe(proposal.particle_id, ndcg=None, latency_ms=None)
    assert swarm.archive.for_model("reranker-a") == []


def test_observation_requires_an_outstanding_particle_proposal():
    swarm = make_swarm()
    with pytest.raises(ValueError, match="no outstanding"):
        swarm.observe(99, ndcg=0.9, latency_ms=100)



def test_seed_history_restores_shared_pareto_leaders_for_the_same_model():
    swarm = make_swarm()
    swarm.seed_history([
        {"model_id": "reranker-a", "parameters": {"--ctx-size": 2048},
         "ndcg_mean": 0.9, "latency_ms_mean": 80.0, "method": "tpe", "status": "ok"},
        {"model_id": "another-model", "parameters": {"--ctx-size": 4096},
         "ndcg_mean": 1.0, "latency_ms_mean": 1.0, "method": "sobol", "status": "ok"},
        {"model_id": "reranker-a", "parameters": {"--ctx-size": 8192},
         "ndcg_mean": 1.0, "latency_ms_mean": 1.0, "method": "sobol", "status": "error"},
    ])

    leaders = swarm.archive.for_model("reranker-a")
    assert len(leaders) == 1
    assert leaders[0]["parameters"] == {"--ctx-size": 2048}
