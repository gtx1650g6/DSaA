#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 6. Линейный, бинарный и интерполяционный поиск — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-06 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Каждая функция поиска работает с отсортированным по неубыванию массивом
и возвращает пару (индекс найденного элемента или -1, число сравнений ключей).

Запуск: python lab06-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import bisect
from pathlib import Path
import random
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска (реализуются вручную, без in/index/bisect в основной части)
# ---------------------------------------------------------------------------


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Линейный поиск первого вхождения key.

    Возвращает (индекс первого вхождения или -1, число сравнений ключей).
    Ожидаемая сложность: O(n) (обосновать в отчёте).
    """
    comparisons = 0
    for i, val in enumerate(a):
        comparisons += 1
        if val == key:
            return i, comparisons
    return -1, comparisons


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Бинарный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Аккуратно поддерживайте инвариант обеих границ lo и hi: искомый элемент,
    если он есть, всегда лежит в текущем отрезке; цикл обязан завершаться.
    Ожидаемая сложность: O(log (n)).
    """
    lo = 0
    hi = len(a) - 1
    comparisons = 0
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        comparisons += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Интерполяционный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Позиция зонда: mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo]).
    Обязательно защититься от деления на ноль при a[hi] == a[lo] и от выхода
    key за пределы [a[lo], a[hi]]. Средняя сложность на равномерных данных: O(log( log (n))).
    """
    lo = 0
    hi = len(a) - 1
    comparisons = 0
    while lo <= hi:
        comparisons += 1
        if key < a[lo]:
            return -1, comparisons
        comparisons += 1
        if key > a[hi]:
            return -1, comparisons
        if a[hi] == a[lo]:
            return lo, comparisons
        mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo])
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        comparisons += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


# ---------------------------------------------------------------------------
# 2. Данные по варианту: два распределения, присутствующие/отсутствующие ключи
# ---------------------------------------------------------------------------


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Отсортированный массив n ключей: 'uniform' — равномерное распределение,
    'exponential' — неравномерное (экспоненциальное, значения сгущаются у нуля)."""
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"неизвестное распределение: {distribution!r}")


def pick_keys(a: list[int], rng: random.Random, count: int,
              present: bool) -> list[int]:
    """count ключей для серии поисков: присутствующие берутся из массива,
    отсутствующие подбираются вне множества его значений."""
    if present:
        return [a[rng.randrange(len(a))] for _ in range(count)]
    have = set(a)
    hi = (a[-1] if a else 0) + 2
    keys: list[int] = []
    while len(keys) < count:
        k = rng.randint(-hi, hi)
        if k not in have:
            keys.append(k)
    return keys


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------

ALGORITHMS = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]


def self_check() -> None:
    """Граничные случаи + сверка с эталоном (оператор in, list.index, bisect)."""
    for name, fn in ALGORITHMS:
        # Пустой массив: элемент не найден, сравнений нет.
        assert fn([], 1) == (-1, 0), f"{name}: пустой массив"
        # Один элемент: найден / не найден.
        assert fn([7], 7)[0] == 0, f"{name}: один элемент, ключ найден"
        assert fn([7], 3)[0] == -1, f"{name}: один элемент, ключ отсутствует"
        # Первый, последний и отсутствующие ключи (внутри и вне диапазона).
        a = [1, 3, 3, 5, 8, 13, 21]
        assert fn(a, 1)[0] == 0, f"{name}: первый элемент"
        assert fn(a, 21)[0] == len(a) - 1, f"{name}: последний элемент"
        assert fn(a, 4)[0] == -1, f"{name}: отсутствующий ключ внутри диапазона"
        assert fn(a, 100)[0] == -1, f"{name}: ключ вне диапазона"

    # Сверка с эталоном стандартной библиотеки на случайных массивах.
    rng = random.Random(0)
    for _ in range(300):
        a = sorted(rng.randint(0, 60) for _ in range(rng.randint(1, 40)))
        key = rng.randint(-5, 65)
        # Эталон присутствия ключа — bisect_left (и, эквивалентно, оператор in).
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        assert present == (key in a)
        for name, fn in ALGORITHMS:
            idx, cmp_count = fn(a, key)
            assert cmp_count >= 1, f"{name}: счётчик сравнений не ведётся"
            if present:
                # При дубликатах бинарный/интерполяционный могут вернуть
                # любое вхождение — проверяем значение по индексу.
                assert idx != -1 and a[idx] == key, f"{name}: ключ не найден"
            else:
                assert idx == -1, f"{name}: найден отсутствующий ключ"
        # Линейный поиск обязан возвращать первое вхождение — эталон list.index.
        if present:
            assert linear_search(a, key)[0] == a.index(key)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Бенчмарк: сравнения и время от n (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5      # число повторов серии замеров (берётся медиана)
N_KEYS = 200     # число ключей в одной серии поисков


def bench(fn, a: list[int], keys: list[int]) -> float:
    """Медиана времени одной серии поисков по REPEATS запускам, с прогревом."""
    for k in keys:  # прогрев — не учитывается
        fn(a, k)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for k in keys:
            fn(a, k)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def mean_comparisons(fn, a: list[int], keys: list[int]) -> float:
    """Среднее число сравнений ключей на один поиск."""
    return statistics.mean(fn(a, k)[1] for k in keys)


def plot_distribution_results(
    distribution: str,
    records: dict[tuple[str, bool], tuple[list[int], list[float], list[float]]],
    out_dir: Path,
) -> Path:
    """Строит графики «среднее число сравнений от n» и «время от n» для одного распределения."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_cmp, ax_time) = plt.subplots(1, 2, figsize=(13, 5))

    styles = {
        ("linear", True): ("#d62728", "-", "o", "linear (есть)"),
        ("linear", False): ("#d62728", "--", "s", "linear (нет)"),
        ("binary", True): ("#1f77b4", "-", "o", "binary (есть)"),
        ("binary", False): ("#1f77b4", "--", "s", "binary (нет)"),
        ("interpolation", True): ("#2ca02c", "-", "o", "interpolation (есть)"),
        ("interpolation", False): ("#2ca02c", "--", "s", "interpolation (нет)"),
    }

    for (name, present), (ns, cmps, times) in records.items():
        color, ls, marker, label = styles[(name, present)]
        ax_cmp.plot(ns, cmps, color=color, linestyle=ls, marker=marker, label=label)
        ax_time.plot(ns, times, color=color, linestyle=ls, marker=marker, label=label)

    dist_ru = "равномерное (uniform)" if distribution == "uniform" else "экспоненциальное (exponential)"
    ax_cmp.set_title(f"Среднее число сравнений от n ({dist_ru})")
    ax_cmp.set_xlabel("Размер массива n")
    ax_cmp.set_ylabel("Среднее число сравнений")
    ax_cmp.set_xscale("log")
    ax_cmp.set_yscale("log")
    ax_cmp.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_cmp.legend(fontsize=8)

    ax_time.set_title(f"Время серии из {N_KEYS} поисков от n ({dist_ru})")
    ax_time.set_xlabel("Размер массива n")
    ax_time.set_ylabel("Медианное время, с")
    ax_time.set_xscale("log")
    ax_time.set_yscale("log")
    ax_time.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_time.legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / f"lab06_{distribution}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    graphs_dir = Path(__file__).resolve().parents[2] / "graphs"
    for distribution in ("uniform", "exponential"):
        print(f"\nРаспределение: {distribution}")
        records: dict[tuple[str, bool], tuple[list[int], list[float], list[float]]] = {}
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                label = "есть" if present else "нет"
                for name, fn in ALGORITHMS:
                    if name == "linear" and n > 30_000:
                        continue  # линейный поиск: большие n занимают минуты
                    cmps = mean_comparisons(fn, a, keys)
                    elapsed = bench(fn, a, keys)
                    ns_list, cmp_list, time_list = records.setdefault(
                        (name, present), ([], [], [])
                    )
                    ns_list.append(n)
                    cmp_list.append(cmps)
                    time_list.append(elapsed)
                    print(f"  n={n:>7}  ключ {label:<4}  {name:<13}"
                          f"  сравнений={cmps:>10.1f}"
                          f"  t={elapsed:.6f} c")
        out_path = plot_distribution_results(distribution, records, graphs_dir)
        print(f"График сохранён: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()