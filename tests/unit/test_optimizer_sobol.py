import pytest

from optimizer.sobol import SearchSpaceExhausted, SobolSampler
from optimizer.pareto import configuration_key
from optimizer.search_space import SearchSpace


HELP = "usage: llama-server [options]\n  --ctx-size N\n  --threads N\n"


def make_space():
    return SearchSpace.from_help("reranker-a", HELP, {
        "--ctx-size": [2048, 4096, 8192, 16384],
        "--threads": [4, 8, 16],
    })


def test_sobol_produces_unique_discrete_configurations_with_model_separate():
    proposals = SobolSampler(make_space(), seed=13).sample(8, seen=set())
    assert len(proposals) == 8
    assert len({item.configuration_id for item in proposals}) == 8
    assert all(item.model_id == "reranker-a" for item in proposals)
    assert all(item.parameters["--ctx-size"] in {2048, 4096, 8192, 16384} for item in proposals)
    assert all(item.parameters["--threads"] in {4, 8, 16} for item in proposals)


def test_sobol_is_reproducible_for_a_fixed_seed():
    first = SobolSampler(make_space(), seed=9).sample(5, seen=set())
    second = SobolSampler(make_space(), seed=9).sample(5, seen=set())
    assert [item.parameters for item in first] == [item.parameters for item in second]


def test_sobol_skips_configurations_in_shared_cache():
    space = make_space()
    cached_id = configuration_key(space.model_id, {"--ctx-size": 2048, "--threads": 4})
    cached = {cached_id}
    proposals = SobolSampler(space, seed=4).sample(6, seen=cached)
    assert len(proposals) == 6
    assert all(item.configuration_id != cached_id for item in proposals)
    assert len(cached) == 7


def test_sobol_rejects_budget_larger_than_discrete_space():
    space = SearchSpace.from_help("reranker-a", HELP, {"--threads": [4, 8]})
    with pytest.raises(SearchSpaceExhausted):
        SobolSampler(space, seed=1).sample(3, seen=set())


def test_sobol_rejects_invalid_sample_count():
    with pytest.raises(ValueError, match="positive"):
        SobolSampler(make_space()).sample(0, seen=set())
