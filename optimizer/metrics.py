from __future__ import annotations

import math
from collections.abc import Sequence


def dcg(grades: Sequence[int]) -> float:
    return sum((2 ** int(relevance) - 1) / math.log2(rank + 2)
               for rank, relevance in enumerate(grades))


def ndcg(grades: Sequence[int]) -> float:
    ideal = dcg(sorted(grades, reverse=True))
    return dcg(grades) / ideal if ideal else 0.0


def top1_hit(grades: Sequence[int]) -> bool:
    return bool(grades) and grades[0] == max(grades)
