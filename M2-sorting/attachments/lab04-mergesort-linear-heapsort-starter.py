#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 4. MergeSort, Counting, Radix и HeapSort: оценка производительности — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-04 и правилами использования генеративного ИИ
(docs/ai-verification.md). QuickSort перенесите из собственной ЛР 3.

Запуск: python lab04-mergesort-linear-heapsort-starter.py --variant N
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import statistics
import sys
import time
import traceback

# ---------------------------------------------------------------------------
# 1. Сортировки (реализуются вручную; sorted() используется только как эталон)
# ---------------------------------------------------------------------------


def merge(left: list, right: list, key) -> list:
    """Стабильное слияние двух отсортированных списков в новый список.

    Стабильность: при равенстве ключей элемент из left идёт раньше.
    Ожидаемая сложность: O(n) (обосновать в отчёте).
    """
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def merge_sort(a: list, key=lambda x: x) -> list:
    """MergeSort: возвращает новый отсортированный список. Ожидаемая сложность: O(n log(n))."""
    if len(a) <= 1:
        return list(a)
    
    mid = len(a) // 2
    left = merge_sort(a[:mid], key=key)
    right = merge_sort(a[mid:], key=key)
    return merge(left, right, key=key)


def counting_sort(a: list[int], key_max: int) -> list[int]:
    """Устойчивая сортировка подсчётом: ключи — целые из диапазона [0, key_max].

    Схема: массив счётчиков -> префиксные суммы -> расстановка с конца.
    Ожидаемые время и память: O(n + k) — выразить через n и k = key_max + 1;
    ограничение диапазона ключей обсудить в отчёте.
    """
    if not a:
        return []
    
    k = key_max + 1
    
    count = [0] * k
    for x in a:
        count[x] += 1

    for v in range(1, k):
        count[v] += count[v - 1]

    out = [0] * len(a)
    for x in reversed(a):
        count[x] -= 1
        out[count[x]] = x

    return out


def radix_sort_lsd(a: list[int]) -> list[int]:
    """RadixSort LSD по десятичным разрядам, неотрицательные целые.

    Поверх устойчивой поразрядной counting-сортировки: от младшего разряда
    к старшему. Ожидаемая сложность: O(d * (n + 10)) — выразить через n и число разрядов d.
    """
    if not a:
        return []

    out = list(a)
    max_val = max(out)
    exp = 1

    while max_val // exp > 0:
        count = [0] * 10
        for x in out:
            count[(x // exp) % 10] += 1

        for d in range(1, 10):
            count[d] += count[d - 1]

        buf = [0] * len(out)
        for i in range(len(out) - 1, -1, -1):
            digit = (out[i] // exp) % 10
            count[digit] -= 1
            buf[count[digit]] = out[i]
        out = buf

        exp *= 10

    return out


def sift_down(a: list[int], i: int, n: int) -> None:
    """Просейка вниз элемента i в куче a[0:n] (max-heap), на месте."""
    while True:
        big = i
        l = 2 * i + 1
        r = 2 * i + 2

        if l < n and a[l] > a[big]:
            big = l
        if r < n and a[r] > a[big]:
            big = r

        if big == i:
            return

        a[i], a[big] = a[big], a[i]
        i = big


def heap_sort(a: list[int]) -> None:
    """HeapSort in-place: сортирует список a на месте, без вспомогательного массива.

    Схема: построение max-кучи просейками вниз (снизу вверх, O(n)),
    затем обмен вершины с последним элементом и просейка. Сложность: O(n log(n)).
    """
    n = len(a)
    
    for i in range(n // 2 - 1, -1, -1):
        sift_down(a, i, n)
        
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sift_down(a, 0, end)


def partition(a: list, rng: random.Random) -> tuple[list, list, list]:
    if not a:
        return [], [], []
        
    pivot_index = rng.randrange(0, len(a))
    pivot = a[pivot_index]

    less = []
    equal = []
    greater = []

    for x in a:
        if x < pivot:
            less.append(x)
        elif x == pivot:
            equal.append(x)
        else:
            greater.append(x)

    return less, equal, greater


def quick_sort(a: list[int], rng: random.Random | None = None) -> list[int]:
    """QuickSort с рандомизацией опорного элемента — перенести из своей ЛР 3."""
    if rng is None:
        rng = random.Random()
    if len(a) <= 1:
        return list(a)

    less, equal, greater = partition(a, rng)

    return quick_sort(less, rng) + equal + quick_sort(greater, rng)


# ---------------------------------------------------------------------------
# 2. Верификация: инварианты + сверка с эталоном sorted()
#    (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def heap_sorted(a: list[int]) -> list[int]:
    """heap_sort сортирует на месте: проверяется тот список, который ему передали."""
    buf = list(a)
    heap_sort(buf)
    return buf


# Каждая функция возвращает отсортированный список; ключи — целые из [0, 999].
SORTS = {
    "merge_sort": lambda a: merge_sort(a),
    "counting_sort": lambda a: counting_sort(a, key_max=999),
    "radix_sort_lsd": lambda a: radix_sort_lsd(a),
    "heap_sort": lambda a: heap_sorted(a),
    "quick_sort": lambda a: quick_sort(a),
}


def check_sort(fn) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],                    # пустой массив
        [7],                   # один элемент
        [0],                   # нулевой ключ
        [5, 5, 5],             # все элементы равны
        [1, 2, 3, 4, 5],       # уже отсортирован
        [5, 4, 3, 2, 1],       # обратный порядок
    ]
    for a in boundary:
        res = fn(list(a))
        expect(isinstance(res, list), f"на {a} возвращён {type(res).__name__}, а не список")
        expect(res == sorted(a), f"на {a} получено {res}, ожидалось {sorted(a)}")

    # Случайные тесты: инвариант перестановки + сверка с эталоном
    rng = random.Random(0)
    for _ in range(200):
        a = [rng.randint(0, 999) for _ in range(rng.randint(0, 60))]
        res = fn(list(a))
        expect(sorted(res) == sorted(a), f"не перестановка входа {a}: получено {res}")
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_merge_stability() -> None:
    """Стабильность слияния на парах (ключ, порядковый номер): эталон sorted() стабилен,
    поэтому при равных ключах порядок номеров обязан совпасть."""
    rng = random.Random(0)
    pairs = [(rng.randint(0, 5), i) for i in range(100)]
    got = merge_sort(pairs, key=lambda p: p[0])
    expect(got == sorted(pairs, key=lambda p: p[0]),
           "merge_sort нестабилен: при равных ключах нарушен исходный порядок номеров")


def check_heap_property() -> None:
    """Проверка свойства max-кучи (a[i] >= a[2i+1] и a[i] >= a[2i+2]) после фазы построения."""
    rng = random.Random(42)
    for n in (0, 1, 2, 3, 4, 5, 10, 20, 50, 100):
        for _ in range(15):
            a = [rng.randint(-1000, 1000) for _ in range(n)]
            # Фаза 1 heap_sort: построение max-кучи за O(n) просейками вниз
            for i in range(n // 2 - 1, -1, -1):
                sift_down(a, i, n)
            for i in range(n):
                left = 2 * i + 1
                right = 2 * i + 2
                if left < n:
                    expect(a[i] >= a[left],
                           f"Нарушено свойство max-кучи: a[{i}]={a[i]} < a[{left}]={a[left]}")
                if right < n:
                    expect(a[i] >= a[right],
                           f"Нарушено свойство max-кучи: a[{i}]={a[i]} < a[{right}]={a[right]}")


def check_radix_stability() -> None:
    """Проверка устойчивости поразрядного прохода RadixSort LSD.

    Если два элемента имеют одинаковую цифру в текущем разряде,
    их относительный порядок после прохода обязан строго сохраняться.
    """
    # 1. Проверка одного поразрядного прохода (counting pass) на элементах с одинаковой цифрой:
    rng = random.Random(42)
    # Числа с гарантированно одинаковой младшей цифрой 4, но разными префиксами
    items = [rng.randint(0, 1000) * 10 + 4 for _ in range(50)]
    count = [0] * 10
    for x in items:
        count[x % 10] += 1
    for d in range(1, 10):
        count[d] += count[d - 1]
    buf = [0] * len(items)
    for i in range(len(items) - 1, -1, -1):
        digit = items[i] % 10
        count[digit] -= 1
        buf[count[digit]] = items[i]

    expect(buf == items,
           "Поразрядный проход radix нестабилен: нарушен исходный порядок элементов с одинаковой цифрой")

    # 2. Проверка сохранения относительного порядка групп элементов для разных разрядов:
    for exp in (1, 10, 100):
        data = [rng.randint(0, 999) for _ in range(60)]
        groups_before = {d: [x for x in data if (x // exp) % 10 == d] for d in range(10)}

        c = [0] * 10
        for x in data:
            c[(x // exp) % 10] += 1
        for d in range(1, 10):
            c[d] += c[d - 1]
        out = [0] * len(data)
        for i in range(len(data) - 1, -1, -1):
            digit = (data[i] // exp) % 10
            c[digit] -= 1
            out[c[digit]] = data[i]

        groups_after = {d: [x for x in out if (x // exp) % 10 == d] for d in range(10)}
        for d in range(10):
            expect(groups_before[d] == groups_after[d],
                   f"Устойчивость прохода radix нарушена на разряде exp={exp} для цифры {d}")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    # fn=fn фиксирует функцию текущего шага цикла (иначе все лямбды увидят последнюю)
    checks = [(name, lambda fn=fn: check_sort(fn)) for name, fn in SORTS.items()]
    checks.append(("стабильность merge_sort", check_merge_stability))
    checks.append(("свойство кучи после построения", check_heap_property))
    checks.append(("устойчивость поразрядного прохода radix", check_radix_stability))
    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except NotImplementedError as err:
            where = traceback.extract_tb(err.__traceback__)[-1].name
            print(f"  {name}: не реализовано — {where} (TODO)")
            failed += 1
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:  # noqa: BLE001 — падение реализации тоже результат проверки
            print(f"  {name}: ИСКЛЮЧЕНИЕ")
            traceback.print_exc(file=sys.stdout)
            failed += 1
        else:
            print(f"  {name}: OK")
    if failed:
        raise SystemExit(f"self_check: не пройдено разделов — {failed}; "
                         f"замеры выполняются только после всех проверок.")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
SMALL_KEY_MAX = 100        # узкий диапазон: counting уместен
WIDE_KEY_MAX = 10**9       # широкий диапазон: counting теряет смысл (обсудить в отчёте)


def make_datasets(rng: random.Random, n: int) -> dict[str, list[int]]:
    """Массивы разных распределений и диапазонов ключей для размера n."""
    almost = list(range(n))
    for _ in range(max(1, n // 100)):  # ~1 % случайных обменов
        i, j = rng.randrange(n), rng.randrange(n)
        almost[i], almost[j] = almost[j], almost[i]
    return {
        "random_wide": [rng.randint(0, WIDE_KEY_MAX) for _ in range(n)],
        "random_small": [rng.randint(0, SMALL_KEY_MAX) for _ in range(n)],
        "sorted": list(range(n)),
        "reversed": list(range(n, 0, -1)),
        "almost_sorted": almost,
    }


def bench(fn, data: list[int]) -> float:
    """Медиана времени fn на копии data по REPEATS запускам, с прогревом.

    Каждый запуск получает свежую копию: сортировка на месте не должна
    превращать последующие запуски в сортировку уже отсортированного массива.
    """
    fn(list(data))  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        buf = list(data)
        t0 = time.perf_counter()
        fn(buf)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Наклон прямой в осях (log n, log t) — оценка показателя степени."""
    if len(points) < 2:
        return 1.0
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 1.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def plot_results(results: dict[str, dict[str, list[tuple[int, float]]]], out_dir: Path) -> None:
    """log-log графики времени сортировок: отдельная фигура на каждое распределение."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — построение графиков пропущено.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for dist_name, algos in results.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        for algo_name, pts in algos.items():
            pts_sorted = sorted(pts)
            xs = [n for n, _ in pts_sorted]
            ys = [t for _, t in pts_sorted]
            slope = log_log_slope(pts_sorted)
            ax.plot(xs, ys, marker="o", label=f"{algo_name} (наклон ≈ {slope:.2f})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("размер массива n")
        ax.set_ylabel("медиана времени, с")
        ax.set_title(f"Сортировки: распределение = {dist_name}")
        ax.grid(True, which="both", linewidth=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = out_dir / f"lab04_{dist_name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    print("\nГрафики сохранены:")
    for p in saved:
        print(f"  {p}")


def plot_slopes_reference(results: dict[str, dict[str, list[tuple[int, float]]]], out_dir: Path) -> None:
    """Эталонные наклоны O(n), O(n log n) и O(n²) поверх результатов на random_small."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    dist = "random_small"
    if dist not in results or "merge_sort" not in results[dist]:
        return

    pts = sorted(results[dist]["merge_sort"])
    xs = [n for n, _ in pts]
    n0, t0 = xs[0], pts[0][1]

    ref_n = [t0 * (n / n0) for n in xs]
    ref_nlogn = [t0 * (n * math.log2(n)) / (n0 * math.log2(n0)) for n in xs]
    ref_n2 = [t0 * (n / n0) ** 2 for n in xs]

    fig, ax = plt.subplots(figsize=(8, 5))
    for algo in ("merge_sort", "heap_sort", "radix_sort_lsd", "counting_sort", "quick_sort (ЛР 3)"):
        if algo in results[dist]:
            p = sorted(results[dist][algo])
            ax.plot([n for n, _ in p], [t for _, t in p], marker="o", label=f"{algo} (наклон ≈ {log_log_slope(p):.2f})")

    ax.plot(xs, ref_n, linestyle="-.", color="gray", label="эталон O(n)")
    ax.plot(xs, ref_nlogn, linestyle=":", color="black", label="эталон O(n log n)")
    ax.plot(xs, ref_n2, linestyle="--", color="red", alpha=0.5, label="эталон O(n²)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("размер массива n")
    ax.set_ylabel("медиана времени, с")
    ax.set_title("Сравнение с эталонными наклонами (random_small)")
    ax.grid(True, which="both", linewidth=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / "lab04_slopes.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


def run_benchmarks(seed: int, out_dir: Path | None = None) -> dict[str, dict[str, list[tuple[int, float]]]]:
    rng = random.Random(seed)
    algorithms = [
        ("merge_sort", merge_sort),
        ("counting_sort", lambda a: counting_sort(a, key_max=max(a, default=0))),
        ("radix_sort_lsd", radix_sort_lsd),
        ("heap_sort", heap_sort),
        ("quick_sort (ЛР 3)", quick_sort),
        ("sorted() (эталон)", sorted),
    ]
    results: dict[str, dict[str, list[tuple[int, float]]]] = {
        "random_wide": {},
        "random_small": {},
        "sorted": {},
        "reversed": {},
        "almost_sorted": {},
    }
    for n in SIZES:
        datasets = make_datasets(rng, n)
        print(f"\nn = {n}:")
        for dist_name, data in datasets.items():
            print(f"  распределение {dist_name}:")
            for algo_name, fn in algorithms:
                if algo_name == "counting_sort" and dist_name == "random_wide":
                    # счётчики размера ~10^9 не помещаются в память — граница
                    # применимости counting; зафиксировать в таблице свойств
                    print(f"    {algo_name:>18}: пропуск (диапазон ключей)")
                    continue
                t = bench(fn, data)
                results[dist_name].setdefault(algo_name, []).append((n, t))
                print(f"    {algo_name:>18}: t = {t:.6f} c")

    target_dir = out_dir if out_dir is not None else (Path.cwd() / "graphs")
    plot_results(results, target_dir)
    plot_slopes_reference(results, target_dir)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument("--out", type=Path, default=Path.cwd() / "graphs",
                    help="каталог для графиков (по умолчанию ./graphs)")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_benchmarks(seed, args.out)


if __name__ == "__main__":
    main()
