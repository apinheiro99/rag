import pytest

from optimizer.schedule import METHOD_ORDER, SearchBudget, SearchComplete


def test_budget_allocates_methods_round_robin_without_exceeding_shares():
    budget = SearchBudget({"sobol": 2, "tpe": 1, "mopso": 1, "nsga2": 0})
    assert [budget.next_method() for _ in range(4)] == ["sobol", "tpe", "mopso", "sobol"]
    assert budget.used == {"sobol": 2, "tpe": 1, "mopso": 1, "nsga2": 0}
    with pytest.raises(SearchComplete):
        budget.next_method()


def test_budget_requires_explicit_allocation_for_all_search_methods():
    with pytest.raises(ValueError, match="exactly"):
        SearchBudget({"sobol": 4, "tpe": 2})


def test_budget_rejects_negative_and_empty_total_allocations():
    with pytest.raises(ValueError, match="non-negative"):
        SearchBudget({"sobol": 1, "tpe": -1, "mopso": 1, "nsga2": 1})
    with pytest.raises(ValueError, match="at least one"):
        SearchBudget({method: 0 for method in METHOD_ORDER})


def test_budget_snapshot_restores_allocations_and_position():
    budget = SearchBudget({"sobol": 1, "tpe": 1, "mopso": 1, "nsga2": 1})
    budget.next_method()
    budget.next_method()
    restored = SearchBudget.from_snapshot(budget.snapshot())
    assert restored.used == budget.used
    assert [restored.next_method() for _ in range(2)] == ["mopso", "nsga2"]


def test_budget_rejects_invalid_restored_state():
    with pytest.raises(ValueError, match="invalid search budget snapshot"):
        SearchBudget.from_snapshot({"allocations": {}, "used": {}, "cursor": 0})
