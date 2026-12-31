import pytest

from optimizer.search_space import SearchSpace


HELP = """
usage: llama-server [options]
  -c, --ctx-size N              context size
  -b, --batch-size N            logical batch
  -t, --threads N               CPU threads
"""


def test_space_accepts_only_flags_reported_by_installed_help():
    space = SearchSpace.from_help(
        "reranker-a",
        HELP,
        {"--ctx-size": [2048, 4096], "--batch-size": [128, 256]},
    )
    assert space.flags == ("--batch-size", "--ctx-size")


def test_space_rejects_parameter_not_supported_by_build_help():
    with pytest.raises(ValueError, match="not supported"):
        SearchSpace.from_help("reranker-a", HELP, {"--ubatch-size": [64, 128]})


def test_space_maps_unit_coordinates_to_permitted_discrete_values():
    space = SearchSpace.from_help("reranker-a", HELP, {"--ctx-size": [2048, 4096, 8192]})
    assert space.decode([0.0]) == {"--ctx-size": 2048}
    assert space.decode([0.5]) == {"--ctx-size": 4096}
    assert space.decode([1.0]) == {"--ctx-size": 8192}


def test_space_requires_one_coordinate_per_parameter():
    space = SearchSpace.from_help("reranker-a", HELP, {"--ctx-size": [2048], "--threads": [4, 8]})
    with pytest.raises(ValueError, match="coordinate"):
        space.decode([0.4])


def test_space_rejects_empty_or_duplicate_allowed_values():
    with pytest.raises(ValueError, match="at least one"):
        SearchSpace.from_help("reranker-a", HELP, {"--ctx-size": []})
    with pytest.raises(ValueError, match="duplicate"):
        SearchSpace.from_help("reranker-a", HELP, {"--ctx-size": [2048, 2048]})


def test_space_model_identity_is_not_encoded_as_a_numeric_dimension():
    space = SearchSpace.from_help("model-name-is-categorical", HELP, {"--threads": [4, 8]})
    assert space.model_id == "model-name-is-categorical"
    assert space.dimensions == 1


def test_space_encodes_permitted_values_to_unit_coordinates():
    space = SearchSpace.from_help("reranker-a", HELP, {"--ctx-size": [2048, 4096, 8192]})
    assert space.encode({"--ctx-size": 2048}) == (0.0,)
    assert space.encode({"--ctx-size": 4096}) == (0.5,)
    assert space.encode({"--ctx-size": 8192}) == (1.0,)
    assert space.decode(space.encode({"--ctx-size": 8192})) == {"--ctx-size": 8192}
