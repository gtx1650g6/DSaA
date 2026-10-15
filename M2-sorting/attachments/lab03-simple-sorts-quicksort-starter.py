#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 3. Простые сортировки и QuickSort с рандомизацией — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-03 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск: python lab03-simple-sorts-quicksort-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
import traceback
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Простые сортировки со счётчиками (сортируют КОПИЮ входа, вход не меняют)
#    Каждая функция возвращает кортеж: (отсортированный список,
#    число сравнений ключей, число обменов/перемещений элементов).
# ---------------------------------------------------------------------------


def bubble_sort(a: list) -> tuple[list, int, int]:
    """Сортировка пузырьком. Ожидаемая сложность: O(n^2). Лучший случай: O(n) (обосновать в отчёте).

    Подсказка: досрочный выход, если за проход не было ни одного обмена, —
    именно он даёт лучший случай на упорядоченном входе.
    """
    arr = list(a)
    n = len(arr)
    keys = swaps = 0
    for i in range(n):
        swapped = False
        for j in range(0, n - i - 1):
            keys += 1
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swaps += 1
                swapped = True
        if not swapped:
            break
    return arr, keys, swaps


def insertion_sort(a: list) -> tuple[list, int, int]:
    """Сортировка вставками. Ожидаемая сложность: O(n^2). Лучший случай: O(n)."""
    arr = list(a)
    n = len(arr)
    keys = moves = 0
    for i in range(1, n):
        x = arr[i]
        j = i - 1
        while j >= 0:
            keys += 1
            if arr[j] > x:
                arr[j + 1] = arr[j]
                moves += 1
                j -= 1
            else:
                break
        arr[j + 1] = x
        moves += 1
    return arr, keys, moves


def selection_sort(a: list) -> tuple[list, int, int]:
    """Сортировка выбором. Ожидаемая сложность: O(n^2) (почему не зависит от входа?) - нет досрочного выхода."""
    arr = list(a)
    n = len(arr)
    keys = swaps = 0
    for i in range(n - 1):
        m = i
        for j in range(i + 1, n):
            keys += 1
            if arr[j] < arr[m]:
                m = j
                swaps += 1
        arr[i], arr[m] = arr[m], arr[i]
    return arr, keys, swaps


# ---------------------------------------------------------------------------
# 2. QuickSort с рандомизированным опорным элементом
# ---------------------------------------------------------------------------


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


def quick_sort(a: list, rng: random.Random | None = None) -> list:
    """QuickSort с выбором опорного через rng.randrange. Возвращает новый список.

    Ожидаемая сложность: в среднем O(n log(n)), в худшем случае O(n^2) (обосновать
    в отчёте, объяснить роль рандомизации). rng передаётся снаружи, чтобы
    запуск был воспроизводим по seed варианта.
    """
    if rng is None:
        rng = random.Random()
    if len(a) <= 1:
        return list(a)

    less, equal, greater = partition(a, rng)

    return quick_sort(less, rng) + equal + quick_sort(greater, rng)


# ---------------------------------------------------------------------------
# 3. Демонстрация стабильности на парах (ключ, метка)
# ---------------------------------------------------------------------------


class Item:
    __slots__ = ('key', 'label')

    def __init__(self, key, label):
        self.key = key
        self.label = label

    def __lt__(self, other):
        return self.key < other.key

    def __gt__(self, other):
        return self.key > other.key

    def __eq__(self, other):
        return self.key == other.key

    def __repr__(self):
        return f"({self.key}, '{self.label}')"


def stability_demo() -> None:
    """Показать, какие из четырёх сортировок стабильны.

    План: взять массив пар (ключ, метка) с повторяющимися ключами, например
    [(2, "a"), (1, "b"), (2, "c"), (1, "d")], отсортировать каждой сортировкой
    по ключу (сравнение только по p[0]!) и напечатать порядок меток при равных
    ключах. Вывод о стабильности каждой сортировки включить в отчёт.
    """
    data = [(2, "a"), (1, "b"), (2, "c"), (1, "d")]
    items = [Item(k, v) for k, v in data]

    result, _, _ = bubble_sort(list(items))
    print("\nBubble Sort:")
    key1 = [it.label for it in result if it.key == 1]
    key2 = [it.label for it in result if it.key == 2]
    print("  Стабильна:", "Да" if key1 == ['b', 'd'] and key2 == ['a', 'c'] else "Нет")

    result, _, _ = insertion_sort(list(items))
    print("\nInsertion Sort:")
    key1 = [it.label for it in result if it.key == 1]
    key2 = [it.label for it in result if it.key == 2]
    print("  Стабильна:", "Да" if key1 == ['b', 'd'] and key2 == ['a', 'c'] else "Нет")

    result, _, _ = selection_sort(list(items))
    print("\nSelection Sort:")
    key1 = [it.label for it in result if it.key == 1]
    key2 = [it.label for it in result if it.key == 2]
    print("  Стабильна:", "Да" if key1 == ['b', 'd'] and key2 == ['a', 'c'] else "Нет")

    rng = random.Random(42)
    result = quick_sort(items, rng)
    print("\nQuick Sort:")
    key1 = [it.label for it in result if it.key == 1]
    key2 = [it.label for it in result if it.key == 2]
    print("  Стабильна:", "Да" if key1 == ['b', 'd'] and key2 == ['a', 'c'] else "Нет")


# ---------------------------------------------------------------------------
# 4. Классы входов (данные по варианту, детерминированно по seed)
# ---------------------------------------------------------------------------


def make_inputs(n: int, seed: int) -> dict[str, list[int]]:
    """Три класса входов размера n: упорядоченный, случайный, обратный."""
    rng = random.Random(seed + n)  # свой поток для каждого размера
    data = [rng.randint(-1_000_000, 1_000_000) for _ in range(n)]
    return {
        "упорядоченный": sorted(data),
        "случайный": data,
        "обратный": sorted(data, reverse=True),
    }


# ---------------------------------------------------------------------------
# 5. Верификация (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------

ALGORITHMS = {
    "bubble_sort": lambda a: bubble_sort(a)[0],
    "insertion_sort": lambda a: insertion_sort(a)[0],
    "selection_sort": lambda a: selection_sort(a)[0],
    "quick_sort": lambda a: quick_sort(a, random.Random(0)),
}


def is_sorted(a: list) -> bool:
    """Инвариант 1: неубывающий порядок элементов."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_algorithm(fn) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],                    # пустой массив
        [7],                   # один элемент
        [5, 5, 5, 5],          # все элементы равны
        [1, 2, 3, 4, 5],       # уже отсортирован
        [5, 4, 3, 2, 1],       # обратный порядок
    ]
    for a in boundary:
        res = fn(list(a))
        expect(isinstance(res, list), f"на {a} возвращён {type(res).__name__}, а не список")
        expect(is_sorted(res), f"нарушен порядок на {a}: получено {res}")
        expect(sorted(res) == sorted(a), f"не перестановка входа {a}: получено {res}")

    # Сверка с эталоном из стандартной библиотеки на сотнях случайных входов.
    rng = random.Random(0)
    for _ in range(300):
        a = [rng.randint(-100, 100) for _ in range(rng.randint(0, 80))]
        res = fn(list(a))
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_counters() -> None:
    """Счётчики: у сортировки выбором ровно n*(n-1)/2 сравнений на любом входе."""
    _, comparisons, _ = selection_sort([3, 1, 2, 5, 4])
    expect(comparisons == 10,
           f"selection_sort: неверный счётчик сравнений — {comparisons}, ожидалось 10")


def check_stability() -> None:
    """Стабильность: при равных ключах порядок меток должен сохраняться."""
    data = [(2, "a"), (1, "b"), (2, "c"), (1, "d")]
    items = [Item(k, v) for k, v in data]

    expected = {1: ["b", "d"], 2: ["a", "c"]}

    expected_stable = {
        "bubble_sort": True,
        "insertion_sort": True,
        "selection_sort": False,
        "quick_sort": True,
    }

    for name, fn in ALGORITHMS.items():
        result = fn(list(items)) 

        labels = {}
        for it in result:
            labels.setdefault(it.key, []).append(it.label)

        is_stable = all(labels.get(k, []) == v for k, v in expected.items())
        want = expected_stable[name]
        expect(is_stable == want,
               f"стабильность {name}: получено {is_stable}, ожидалось {want}")


def check_counters_extra() -> None:
    """Счётчики пузырька и вставок на известных входах."""
    _, keys, swaps = bubble_sort([1, 2, 3, 4, 5])
    expect(keys == 4, f"bubble на отсортированном: keys={keys}, ожидалось 4")
    expect(swaps == 0, f"bubble на отсортированном: swaps={swaps}, ожидалось 0")

    _, keys, swaps = bubble_sort([5, 4, 3, 2, 1])
    expect(keys == 10, f"bubble на обратном: keys={keys}, ожидалось 10")
    expect(swaps == 10, f"bubble на обратном: swaps={swaps}, ожидалось 10")

    _, keys, moves = insertion_sort([1, 2, 3, 4, 5])
    expect(keys == 4, f"insertion на отсортированном: keys={keys}, ожидалось 4")
    expect(moves == 4, f"insertion на отсортированном: moves={moves}, ожидалось 4")

    _, keys, moves = insertion_sort([5, 4, 3, 2, 1])
    expect(keys == 10, f"insertion на обратном: keys={keys}, ожидалось 10")
    expect(moves == 14, f"insertion на обратном: moves={moves}, ожидалось 14")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    # fn=fn фиксирует функцию текущего шага цикла (иначе все лямбды увидят последнюю)
    checks = [(name, lambda fn=fn: check_algorithm(fn)) for name, fn in ALGORITHMS.items()]
    checks.append(("счётчики", check_counters))
    # Собственные проверки (отчёт)
    checks.append(("стабильность", check_stability))
    checks.append(("счётчики: пузырёк/вставки", check_counters_extra))
    # - - -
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
# 6. Бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES_QUADRATIC = [500, 1_000, 2_000, 4_000, 8_000]     # для простых сортировок
SIZES_QUICK = [1_000, 3_000, 10_000, 30_000, 100_000]   # для QuickSort
REPEATS = 5


def bench(fn, data: list) -> float:
    """Медиана времени выполнения fn(копия data) по REPEATS запускам, с прогревом."""
    fn(list(data))  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        arg = list(data)  # свежая копия: сортировка не должна получать свой результат
        t0 = time.perf_counter()
        fn(arg)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> dict:
    """Замеры всех алгоритмов; возвращает {name: {класс: [(n, t), ...]}}."""
    plans = [
        ("bubble_sort",    ALGORITHMS["bubble_sort"],    SIZES_QUADRATIC),
        ("insertion_sort", ALGORITHMS["insertion_sort"], SIZES_QUADRATIC),
        ("selection_sort", ALGORITHMS["selection_sort"], SIZES_QUADRATIC),
        ("quick_sort",     lambda a: quick_sort(a, random.Random(seed)), SIZES_QUICK),
    ]

    results = {}
    for name, fn, sizes in plans:
        print(f"\n{name}:")
        results[name] = {}
        for n in sizes:
            for cls, data in make_inputs(n, seed).items():
                t = bench(fn, data)
                print(f"  n={n:>7}  вход={cls:<13} t={t:.6f} c")
                results[name].setdefault(cls, []).append((n, t))
    return results
    # TODO: построить log-log графики (matplotlib) по классам входов;
    # TODO: сопоставить наклоны с O(n^2) и O(n log n), объяснить расхождения
    #       (в т. ч. лучший случай вставок и поведение пузырька на упорядоченном входе);
    # TODO: включить в отчёт таблицы счётчиков сравнений/обменов.


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Наклон прямой в осях (log n, log t) — оценка показателя степени."""
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / sum((x - mx) ** 2 for x in xs))


def plot_results(results: dict, out_dir: Path) -> None:
    """log-log графики времени сортировок: отдельная фигура на класс входа."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены "
              "(pip install -r requirements.txt)")
        return

    classes = sorted({cls for per_cls in results.values() for cls in per_cls})
    saved = []
    for cls in classes:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, per_cls in results.items():
            if cls not in per_cls:
                continue
            pts = sorted(per_cls[cls])  # по n, чтобы линия рисовалась в порядке роста
            ax.plot([n for n, _ in pts], [t for _, t in pts], marker="o",
                    label=f"{name} (наклон ≈ {log_log_slope(pts):.2f})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("размер массива n")
        ax.set_ylabel("медиана времени, с")
        ax.set_title(f"Сортировки: вход = {cls}")
        ax.grid(True, which="both", linewidth=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = out_dir / f"lab03_{cls}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    print("\nГрафики сохранены:")
    for p in saved:
        print(f"  {p}")


def plot_slopes_reference(results: dict, out_dir: Path) -> None:
    """Эталонные наклоны O(n²) и O(n log n) поверх quick_sort на случайном входе."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    cls = "случайный"
    if "quick_sort" not in results or cls not in results["quick_sort"]:
        return

    pts = sorted(results["quick_sort"][cls])
    xs = [n for n, _ in pts]
    ys = [t for _, t in pts]
    n0, t0 = xs[0], ys[0]

    ref_n2 = [t0 * (n / n0) ** 2 for n in xs]
    ref_nlogn = [t0 * (n * math.log2(n)) / (n0 * math.log2(n0)) for n in xs]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, marker="o", label="quick_sort (random)")
    ax.plot(xs, ref_n2, linestyle="--", label="эталон O(n²)")
    ax.plot(xs, ref_nlogn, linestyle=":", label="эталон O(n log n)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("размер массива n")
    ax.set_ylabel("медиана времени, с")
    ax.set_title("quick_sort против эталонных наклонов")
    ax.grid(True, which="both", linewidth=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / "lab03_slopes.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


def print_counters(seed: int) -> None:
    """Таблица счётчиков сравнений/обменов для простых сортировок."""
    simple = [
        ("bubble_sort", bubble_sort),
        ("insertion_sort", insertion_sort),
        ("selection_sort", selection_sort),
    ]

    print("\nСчётчики (keys / swaps|moves):")
    header = f"{'n':>6}  {'вход':<13}" + "".join(f"  {n:<22}" for n, _ in simple)
    print(header)
    print("-" * len(header))

    for n in SIZES_QUADRATIC:
        for cls, data in make_inputs(n, seed).items():
            row = f"{n:>6}  {cls:<13}"
            for _, fn in simple:
                _, keys, swaps = fn(list(data))
                row += f"  {keys:>8} / {swaps:<11}"
            print(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument("--out", type=Path, default=Path.cwd() / "graphs",
                    help="каталог для графиков (по умолчанию ./graphs)")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)

    self_check()
    stability_demo()

    results = run_benchmarks(seed)

    plot_results(results, args.out)
    plot_slopes_reference(results, args.out)
    print_counters(seed)


if __name__ == "__main__":
    main()