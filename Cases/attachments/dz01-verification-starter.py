#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 1. Верификация ИИ-сгенерированной сортировки — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-01 (Cases) и методикой верификации по шагам 1–4
(docs/ai-verification.md). Проверяемый код лежит рядом, в dz01-ai-code.py;
исправлять его до завершения верификации запрещено.

Запуск: python dz01-verification-starter.py --variant N
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. Загрузка проверяемого кода
# ---------------------------------------------------------------------------
# Имя файла содержит дефисы, поэтому обычный import не подходит —
# модуль загружается по пути через importlib.

AI_CODE_PATH = Path(__file__).with_name("dz01-ai-code.py")
FIXED_CODE_PATH = Path(__file__).with_name("dz01-fixed.py")


def load_quicksort(path: Path = AI_CODE_PATH):
    """Загружает функцию quicksort из указанного Python-файла."""
    spec = importlib.util.spec_from_file_location("dz01_target", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quicksort


quicksort = load_quicksort()

# ---------------------------------------------------------------------------
# 1. Шаг 1 методики: инварианты сортировки
# ---------------------------------------------------------------------------


def is_sorted(a: list[int]) -> bool:
    """Инвариант 1: последовательность упорядочена по неубыванию."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def same_multiset(a: list[int], b: list[int]) -> bool:
    """Инвариант 2: b — перестановка a (мультимножества элементов совпадают)."""
    return Counter(a) == Counter(b)


def check_invariants(original: list[int], result: list[int]) -> list[str]:
    """Возвращает список нарушенных инвариантов (пустой список — нарушений нет)."""
    violations: list[str] = []
    if not is_sorted(result):
        violations.append("нарушен порядок: выход не упорядочен по неубыванию")
    if not same_multiset(original, result):
        violations.append(
            f"нарушена перестановка: мультимножества не совпадают "
            f"(длина {len(original)} -> {len(result)})"
        )
    return violations


# ---------------------------------------------------------------------------
# 2. Шаг 2 методики: репрезентативные тесты
# ---------------------------------------------------------------------------


def representative_cases(rng: random.Random) -> list[tuple[str, list[int]]]:
    """Именованные тестовые входы по классам методики.

    Обязательные классы: граничные (пустой, один, два элемента);
    вырожденные (все элементы равны, уже отсортированный, обратно
    отсортированный); типовые случайные с дубликатами и отрицательными
    числами (генерируются через rng — seed по варианту).
    """
    return [
        ("граничный: пустой", []),
        ("граничный: один элемент", [7]),
        ("граничный: два элемента (упоряд.)", [1, 2]),
        ("граничный: два элемента (обратн.)", [2, 1]),
        ("граничный: два равных элемента", [5, 5]),
        ("вырожденный: все элементы равны", [4, 4, 4, 4, 4]),
        ("вырожденный: уже отсортированный", list(range(-3, 7))),
        ("вырожденный: обратно отсортированный", list(range(7, -3, -1))),
        ("типовой: случайный без дубликатов", rng.sample(range(-50, 50), 15)),
        (
            "типовой: случайный с дубликатами и отрицательными",
            [rng.randint(-5, 5) for _ in range(20)],
        ),
    ]


def run_representative_tests(rng: random.Random, sort_fn=None) -> list[tuple[str, list[str]]]:
    """Прогоняет quicksort по всем классам входов и печатает нарушения инвариантов."""
    if sort_fn is None:
        sort_fn = quicksort
    print("\n=== Шаги 1–2: репрезентативные тесты и инварианты ===")
    failures: list[tuple[str, list[str]]] = []
    for name, data in representative_cases(rng):
        snapshot = list(data)
        try:
            result = sort_fn(snapshot)
        except RecursionError:
            msg = ["RecursionError при выполнении сортировки"]
            failures.append((name, msg))
            print(f"  [FAIL] {name}: {msg[0]}")
            continue
        violations = check_invariants(data, result)
        if snapshot != data:
            violations.append("входной список был модифицирован на месте")
        if violations:
            failures.append((name, violations))
            print(f"  [FAIL] {name}")
            print(f"         вход : {data}")
            print(f"         выход: {result}")
            for v in violations:
                print(f"         -> {v}")
        else:
            print(f"  [ OK ] {name} (n={len(data)})")
    print(f"Итог шага 2: пройдено {10 - len(failures)}/10 классов, нарушений: {len(failures)}")
    return failures


# ---------------------------------------------------------------------------
# 3. Шаг 3 методики: сравнение с эталоном sorted()
# ---------------------------------------------------------------------------


def compare_with_reference(
    rng: random.Random, runs: int = 300, sort_fn=None
) -> tuple[int, list[int] | None]:
    """Сверка quicksort с sorted() на сотнях случайных входов.

    Генерируйте входы разных размеров (включая маленькие: именно на них
    удобно локализовать расхождение), обязательно с дубликатами и
    отрицательными числами. Каждое расхождение печатайте вместе со входом,
    чтобы затем свести его к минимальному контрпримеру.
    """
    if sort_fn is None:
        sort_fn = quicksort
    print(f"\n=== Шаг 3: сверка с эталоном sorted() ({runs} случайных входов) ===")
    mismatches = 0
    min_counterexample: list[int] | None = None
    sample_printed = 0

    for i in range(runs):
        n = rng.randint(0, 30)
        # Узкий диапазон значений гарантирует дубликаты и отрицательные числа
        data = [rng.randint(-8, 8) for _ in range(n)]
        snapshot = list(data)
        expected = sorted(data)
        try:
            actual = sort_fn(snapshot)
        except RecursionError:
            mismatches += 1
            if min_counterexample is None or len(data) < len(min_counterexample):
                min_counterexample = list(data)
            if sample_printed < 5:
                print(f"  [расхождение #{i + 1}] RecursionError на входе {data}")
                sample_printed += 1
            continue

        if actual != expected or snapshot != data:
            mismatches += 1
            if min_counterexample is None or len(data) < len(min_counterexample):
                min_counterexample = list(data)
            if sample_printed < 5:
                print(f"  [расхождение #{i + 1}] вход={data}")
                print(f"      ожидалось={expected}")
                print(f"      получено ={actual}")
                sample_printed += 1

    if sample_printed < mismatches:
        print(f"  ... и ещё {mismatches - sample_printed} расхождений скрыто")

    print(f"Итог шага 3: расхождений {mismatches} из {runs}")
    if min_counterexample is not None:
        # Попытка минимизировать найденный контрпример удалением лишних элементов
        reduced = list(min_counterexample)
        changed = True
        while changed and len(reduced) > 2:
            changed = False
            for idx in range(len(reduced)):
                candidate = reduced[:idx] + reduced[idx + 1 :]
                if sort_fn(list(candidate)) != sorted(candidate):
                    reduced = candidate
                    changed = True
                    break
        print(f"  Минимальный контрпример из выборки: {min_counterexample}")
        print(f"  Сведённый минимальный контрпример : {reduced} -> {sort_fn(list(reduced))} "
              f"(эталон {sorted(reduced)})")
    return mismatches, min_counterexample


# ---------------------------------------------------------------------------
# 4. Шаг 4 методики: бенчмарк на трёх классах входов
# (методика — docs/reproducibility.md: прогрев, >=5 повторов, медиана)
# ---------------------------------------------------------------------------

SIZES = [500, 1_000, 2_000, 4_000, 8_000]
REPEATS = 5
INPUT_KINDS = ("random", "sorted", "reversed")


def make_input(rng: random.Random, n: int, kind: str) -> list[int]:
    """Вход размера n одного из трёх классов: random / sorted / reversed."""
    a = [rng.randint(-1000, 1000) for _ in range(n)]
    if kind == "sorted":
        a.sort()
    elif kind == "reversed":
        a.sort(reverse=True)
    return a


def bench(fn, data: list[int]) -> float:
    """Медиана времени выполнения fn(data) по REPEATS запускам, с прогревом."""
    fn(data)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(data)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Наклон прямой в осях (log10(n), log10(t)) — эмпирический показатель степени."""
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def run_benchmarks(
    seed: int, sort_fn=None, label: str = "ai"
) -> dict[str, list[tuple[int, float | None]]]:
    """Замеры quicksort на трёх классах входов; аварийные завершения фиксируются."""
    if sort_fn is None:
        sort_fn = quicksort
    print(f"\n=== Шаг 4: бенчмарки ({label}, REPEATS={REPEATS}, прогрев=1) ===")
    rng = random.Random(seed)
    results: dict[str, list[tuple[int, float | None]]] = {}
    for kind in INPUT_KINDS:
        print(f"\nкласс входа: {kind}")
        series: list[tuple[int, float | None]] = []
        for n in SIZES:
            data = make_input(rng, n, kind)
            try:
                t = bench(sort_fn, data)
                print(f"  n={n:>6}  t={t:.6f} c")
                series.append((n, t))
            except RecursionError:
                # Аварийное завершение — тоже результат верификации:
                # зафиксируйте его в отчёте вместе с размером входа.
                print(f"  n={n:>6}  RecursionError (превышен лимит глубины рекурсии)")
                series.append((n, None))
        results[kind] = series

    print("\nАнализ роста времени (сопоставление с заявленной оценкой O(n log n)):")
    for kind, series in results.items():
        valid = [(n, t) for n, t in series if t is not None]
        fails = [n for n, t in series if t is None]
        if len(valid) >= 2:
            slope = log_log_slope(valid)
            note = f"наклон log-log ≈ {slope:.2f}"
        elif len(valid) == 1:
            note = f"недостаточно точек для наклона (успешно только n={valid[0][0]})"
        else:
            note = "все замеры завершились RecursionError"
        if fails:
            note += f"; RecursionError при n={fails}"
        print(f"  {kind:<10}: {note}")
    return results


def probe_worst_case_quadratic(sort_fn, seed: int) -> dict[str, list[tuple[int, float]]]:
    """Дополнительный замер на уникальных sorted/reversed входах до лимита стека."""
    probe_sizes = [100, 200, 400, 800]
    print("\nДополнительный замер на вырожденных входах (без дубликатов, до RecursionError):")
    out: dict[str, list[tuple[int, float]]] = {}
    for kind in ("sorted", "reversed"):
        pts: list[tuple[int, float]] = []
        for n in probe_sizes:
            data = list(range(n)) if kind == "sorted" else list(range(n, 0, -1))
            t = bench(sort_fn, data)
            pts.append((n, t))
        slope = log_log_slope(pts)
        out[kind] = pts
        times_str = ", ".join(f"n={n}: {t:.6f}s" for n, t in pts)
        print(f"  {kind:<10}: {times_str} | наклон log-log ≈ {slope:.2f}")
    return out


def plot_benchmarks(
    ai_results: dict[str, list[tuple[int, float | None]]],
    fixed_results: dict[str, list[tuple[int, float | None]]] | None,
    worst_probe: dict[str, list[tuple[int, float]]] | None,
    out_dir: Path,
) -> list[Path]:
    """Строит графики сравнения ИИ-кода и исправленной версии, а также эталоны наклонов."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены")
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. График по трём классам входов: AI-код vs исправленная версия
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    titles = {
        "random": "Случайный вход (random)",
        "sorted": "Упорядоченный вход (sorted)",
        "reversed": "Обратный вход (reversed)",
    }
    for ax, kind in zip(axes, INPUT_KINDS):
        ai_valid = [(n, t) for n, t in ai_results[kind] if t is not None]
        ai_fails = [n for n, t in ai_results[kind] if t is None]
        if ai_valid:
            lbl = "dz01-ai-code"
            if len(ai_valid) >= 2:
                lbl += f" (наклон ≈ {log_log_slope(ai_valid):.2f})"
            ax.plot(
                [n for n, _ in ai_valid],
                [t for _, t in ai_valid],
                marker="o",
                color="tab:red",
                label=lbl,
            )
        if ai_fails:
            for idx, fn_n in enumerate(ai_fails):
                ax.axvline(
                    fn_n,
                    color="tab:red",
                    linestyle="--",
                    alpha=0.45,
                    label="RecursionError (ai-code)" if idx == 0 else None,
                )

        if fixed_results is not None:
            fx_valid = [(n, t) for n, t in fixed_results[kind] if t is not None]
            if fx_valid:
                lbl_fx = f"dz01-fixed (наклон ≈ {log_log_slope(fx_valid):.2f})"
                ax.plot(
                    [n for n, _ in fx_valid],
                    [t for _, t in fx_valid],
                    marker="s",
                    color="tab:green",
                    label=lbl_fx,
                )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.minorticks_off()
        ax.set_xlabel("размер массива n")
        ax.set_title(titles[kind])
        ax.grid(True, which="both", linewidth=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("медиана времени, с")
    fig.suptitle("КИМ-01: сравнение ИИ-реализации и исправленной версии quicksort", fontsize=12)
    fig.tight_layout()
    p1 = out_dir / "dz01_benchmarks.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. График наклонов: деградация AI-кода O(n^2) vs O(n log n) исправленной версии
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    if worst_probe:
        for kind, marker, color in (
            ("sorted", "^", "tab:red"),
            ("reversed", "v", "tab:orange"),
        ):
            pts = worst_probe[kind]
            ax.plot(
                [n for n, _ in pts],
                [t for _, t in pts],
                marker=marker,
                color=color,
                label=f"dz01-ai-code [{kind}] (наклон ≈ {log_log_slope(pts):.2f})",
            )
        ref_xs = [100, 200, 400, 800, 1000, 2000, 4000, 8000]
        n0, t0 = worst_probe["sorted"][0]
        ax.plot(
            ref_xs,
            [t0 * (n / n0) ** 2 for n in ref_xs],
            linestyle="--",
            color="crimson",
            alpha=0.6,
            label="эталон O(n²)",
        )

    if fixed_results is not None:
        for kind, marker, color in (
            ("random", "o", "tab:blue"),
            ("sorted", "s", "tab:green"),
            ("reversed", "D", "tab:cyan"),
        ):
            fx_pts = [(n, t) for n, t in fixed_results[kind] if t is not None]
            if fx_pts:
                ax.plot(
                    [n for n, _ in fx_pts],
                    [t for _, t in fx_pts],
                    marker=marker,
                    color=color,
                    label=f"dz01-fixed [{kind}] (наклон ≈ {log_log_slope(fx_pts):.2f})",
                )
        fx_rand = [(n, t) for n, t in fixed_results["random"] if t is not None]
        if fx_rand:
            n1, t1 = fx_rand[0]
            ref_fx = [100, 200, 400, 500, 1000, 2000, 4000, 8000]
            ax.plot(
                ref_fx,
                [t1 * (n * math.log2(n)) / (n1 * math.log2(n1)) for n in ref_fx],
                linestyle=":",
                color="black",
                label="эталон O(n log n)",
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("размер массива n")
    ax.set_ylabel("медиана времени, с")
    ax.set_title("КИМ-01: сопоставление с теоретическими наклонами O(n²) и O(n log n)")
    ax.grid(True, which="both", linewidth=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = out_dir / "dz01_slopes.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    print("\nГрафики сохранены:")
    for p in saved:
        print(f"  {p}")
    return saved


# ---------------------------------------------------------------------------
# 5. Самопроверка каркаса (граничные случаи + сверка с эталоном stdlib)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Проверяет вспомогательные функции до основной верификации."""
    assert is_sorted([]) and is_sorted([7]) and is_sorted([1, 2, 2, 3])
    assert not is_sorted([3, 1, 2])
    assert same_multiset([], []) and same_multiset([2, 1, 2], [1, 2, 2])
    assert not same_multiset([1, 1, 2], [1, 2, 2])
    rng = random.Random(0)
    for _ in range(100):  # сверка помощников с эталоном стандартной библиотеки
        a = [rng.randint(-20, 20) for _ in range(rng.randint(0, 30))]
        assert is_sorted(sorted(a))          # эталон sorted() упорядочен
        assert same_multiset(a, sorted(a))   # эталон — перестановка входа
    print("self_check: OK")


def verify_target(label: str, sort_fn, seed: int) -> dict[str, list[tuple[int, float | None]]]:
    """Полная 4-шаговая верификация переданной реализации quicksort."""
    print(f"\n{'=' * 70}")
    print(f"ВЕРИФИКАЦИЯ РЕАЛИЗАЦИИ: {label} (variant seed={seed})")
    print(f"{'=' * 70}")
    rng = random.Random(seed)
    run_representative_tests(rng, sort_fn=sort_fn)          # шаги 1–2
    compare_with_reference(rng, runs=300, sort_fn=sort_fn)  # шаг 3
    return run_benchmarks(seed, sort_fn=sort_fn, label=label)  # шаг 4


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument(
        "--target",
        choices=("ai", "fixed", "both"),
        default="both",
        help="какую реализацию проверять (по умолчанию both, если есть dz01-fixed.py)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "graphs",
        help="каталог для сохранения графиков",
    )
    args = ap.parse_args()
    seed = 30 + args.variant  # вариантность — см. docs/reproducibility.md
    random.seed(seed)
    self_check()

    ai_results = None
    fixed_results = None
    worst_probe = None

    if args.target in ("ai", "both"):
        ai_results = verify_target("dz01-ai-code.py (исходный ИИ-код)", quicksort, seed)
        worst_probe = probe_worst_case_quadratic(quicksort, seed)

    if args.target in ("fixed", "both") and FIXED_CODE_PATH.exists():
        fixed_quicksort = load_quicksort(FIXED_CODE_PATH)
        fixed_results = verify_target(
            "dz01-fixed.py (исправленная версия)",
            lambda data: fixed_quicksort(data, random.Random(seed)),
            seed,
        )

    if ai_results is not None:
        plot_benchmarks(ai_results, fixed_results, worst_probe, args.out)


if __name__ == "__main__":
    main()