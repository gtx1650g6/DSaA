#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Исправленная версия быстрой сортировки (КИМ-01, шаг 8).

Исправления относительно dz01-ai-code.py:
1. Трёхпутевое разбиение (smaller, equal, larger) вместо двухпутевого —
   сохраняет все дубликаты опорного элемента (исправляет потерю элементов).
2. Случайный выбор опорного элемента через rng.randrange(len(data)) вместо
   фиксированного data[0] — устраняет систематическую деградацию до O(n^2)
   и RecursionError на отсортированных и обратно отсортированных входах.
"""
from __future__ import annotations

import random


def quicksort(
    data: list[int], rng: random.Random | None = None
) -> list[int]:
    """Sort a list of integers using randomized 3-way quicksort.

    Average time complexity: O(n log n); worst-case time complexity: O(n^2)
    (with negligible probability due to randomized pivot selection).
    Space complexity: O(log n) expected recursion stack plus O(n) auxiliary
    memory for temporary partition lists. The input list is not modified;
    a new sorted list is returned.

    Examples
    --------
    >>> quicksort([3, 1, 2], random.Random(0))
    [1, 2, 3]
    >>> quicksort([2, 2, 1], random.Random(0))
    [1, 2, 2]
    >>> quicksort([])
    []
    """
    if len(data) <= 1:
        return list(data)
    if rng is None:
        rng = random.Random()

    pivot = data[rng.randrange(len(data))]
    smaller: list[int] = []
    equal: list[int] = []
    larger: list[int] = []
    for x in data:
        if x < pivot:
            smaller.append(x)
        elif x == pivot:
            equal.append(x)
        else:
            larger.append(x)

    return quicksort(smaller, rng) + equal + quicksort(larger, rng)


if __name__ == "__main__":
    example = [5, 2, 9, 1, 7, 2, 5]
    print("Input :", example)
    print("Sorted:", quicksort(example, random.Random(35)))
