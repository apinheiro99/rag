from optimizer.pareto import ParetoArchive, configuration_key, dominates


def test_dominance_maximizes_ndcg_and_minimizes_latency():
    assert dominates({"ndcg": 0.90, "latency_ms": 100}, {"ndcg": 0.89, "latency_ms": 120})
    assert not dominates({"ndcg": 0.89, "latency_ms": 120}, {"ndcg": 0.90, "latency_ms": 100})


def test_equal_objectives_do_not_dominate_each_other():
    score = {"ndcg": 0.9, "latency_ms": 100}
    assert not dominates(score, score)


def test_tradeoff_points_are_both_non_dominated():
    archive = ParetoArchive()
    assert archive.add("model-a", {"ctx": 4096}, 0.91, 140, "sobol")
    assert archive.add("model-a", {"ctx": 8192}, 0.89, 90, "tpe")
    assert len(archive.for_model("model-a")) == 2


def test_dominated_point_is_rejected_and_existing_dominated_point_removed():
    archive = ParetoArchive()
    archive.add("model-a", {"ctx": 1024}, 0.80, 220, "sobol")
    archive.add("model-a", {"ctx": 2048}, 0.85, 180, "mopso")
    assert not archive.add("model-a", {"ctx": 512}, 0.79, 230, "nsga2")
    rows = archive.for_model("model-a")
    assert len(rows) == 1
    assert rows[0]["parameters"] == {"ctx": 2048}


def test_equal_score_configurations_remain_as_distinct_candidates():
    archive = ParetoArchive()
    archive.add("model-a", {"ctx": 4096}, 0.9, 100, "sobol")
    assert not archive.add("model-a", {"ctx": 4096}, 0.9, 100, "tpe")
    assert archive.add("model-a", {"ctx": 8192}, 0.9, 100, "tpe")
    assert len(archive.for_model("model-a")) == 2


def test_archive_keeps_models_in_separate_frontiers():
    archive = ParetoArchive()
    archive.add("reranker-a", {"ctx": 1024}, 0.7, 200, "sobol")
    archive.add("reranker-b", {"ctx": 1024}, 0.9, 80, "sobol")
    assert len(archive.for_model("reranker-a")) == 1
    assert len(archive.for_model("reranker-b")) == 1


def test_configuration_cache_key_is_stable_and_model_specific():
    assert configuration_key("model-a", {"ctx": 4096, "threads": 8}) == configuration_key(
        "model-a", {"threads": 8, "ctx": 4096}
    )
    assert configuration_key("model-a", {"ctx": 4096}) != configuration_key(
        "model-b", {"ctx": 4096}
    )
