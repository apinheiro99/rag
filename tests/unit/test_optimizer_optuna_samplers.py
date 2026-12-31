import pytest

from optimizer.optuna_sampler import OptunaSampler, SearchSpaceExhausted
from optimizer.pareto import configuration_key
from optimizer.search_space import SearchSpace


HELP = "usage: llama-server [options]\n  --ctx-size N\n  --threads N\n"


def make_space(values=(2048, 4096, 8192, 16384)):
    return SearchSpace.from_help("reranker-a", HELP, {"--ctx-size": list(values), "--threads": [4, 8, 16]})


@pytest.mark.parametrize("method", ["tpe", "nsga2"])
def test_sampler_proposes_only_valid_discrete_settings(method):
    space = make_space()
    proposals = OptunaSampler(space, method=method, seed=23).sample(1, history=[], seen=set())
    assert len(proposals) == 1
    assert proposals[0].method == method
    assert proposals[0].parameters["--ctx-size"] in space.allowed_values["--ctx-size"]
    assert proposals[0].parameters["--threads"] in space.allowed_values["--threads"]


@pytest.mark.parametrize("method", ["tpe", "nsga2"])
def test_sampler_uses_shared_history_and_skips_cached_configuration(method):
    space = make_space()
    prior = {"model_id": space.model_id, "parameters": {"--ctx-size": 4096, "--threads": 8},
             "ndcg": 0.91, "latency_ms": 100, "method": "sobol"}
    cached = {configuration_key(space.model_id, prior["parameters"])}
    proposal = OptunaSampler(space, method=method, seed=7).sample(1, history=[prior], seen=cached)[0]
    assert proposal.configuration_id not in {configuration_key(space.model_id, prior["parameters"])}
    assert proposal.configuration_id in cached


@pytest.mark.parametrize("method", ["tpe", "nsga2"])
def test_sampler_reports_exhausted_discrete_space(method):
    space = SearchSpace.from_help("reranker-a", HELP, {"--ctx-size": [2048, 4096]})
    seen = {configuration_key(space.model_id, {"--ctx-size": value}) for value in [2048, 4096]}
    with pytest.raises(SearchSpaceExhausted):
        OptunaSampler(space, method=method, seed=1).sample(1, history=[], seen=seen)


@pytest.mark.parametrize("method", ["tpe", "nsga2"])
def test_sampler_requires_one_proposal_so_each_trial_sees_latest_shared_history(method):
    with pytest.raises(ValueError, match="one proposal"):
        OptunaSampler(make_space(), method=method, seed=1).sample(2, history=[], seen=set())


def test_sampler_ignores_invalid_history_metrics():
    space = make_space()
    history = [{"model_id": space.model_id, "parameters": {"--ctx-size": 4096, "--threads": 8},
                "ndcg": float("nan"), "latency_ms": 10, "method": "sobol"}]
    proposal = OptunaSampler(space, method="tpe", seed=1).sample(1, history=history, seen=set())[0]
    assert proposal.model_id == space.model_id
