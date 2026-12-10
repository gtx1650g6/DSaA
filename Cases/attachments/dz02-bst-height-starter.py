#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 2. Эксперимент: высота BST и деградация операций — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-02 (Cases) и правилами использования генеративного ИИ
(docs/ai-verification.md). Класс BST из ЛР 5 рекомендуется подключить как
модуль; ниже дан минимальный узел и сигнатуры на случай автономного запуска.

Запуск: python dz02-bst-height-starter.py --variant N
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import random
import statistics
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Узел и итеративная вставка
#    Внимание: на упорядоченном потоке дерево вырождается в список глубиной
#    до 10^4, поэтому вставка и обходы должны быть итеративными —
#    рекурсивные варианты вызовут RecursionError.
# ---------------------------------------------------------------------------


def _load_lab05_node():
    """Пытается загрузить класс Node из ЛР 5 (M3-trees/attachments/lab05-bst-starter.py)."""
    lab05_path = (
        Path(__file__).resolve().parents[2]
        / "M3-trees"
        / "attachments"
        / "lab05-bst-starter.py"
    )
    if not lab05_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("lab05_bst", lab05_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LAB05_MODULE = _load_lab05_node()

if _LAB05_MODULE is not None and hasattr(_LAB05_MODULE, "Node"):
    Node = _LAB05_MODULE.Node
else:

    class Node:
        """Узел BST: ключ и ссылки на левое и правое поддеревья."""

        __slots__ = ("key", "left", "right")

        def __init__(self, key: int) -> None:
            self.key = key
            self.left: Node | None = None
            self.right: Node | None = None


def insert_iter(root: Node | None, key: int) -> Node:
    """Итеративная вставка ключа в BST; возвращает корень дерева.

    Дубликаты игнорируются (ключи в эксперименте уникальны).
    Сложность: O(h) по времени, O(1) по дополнительной памяти.
    """
    if root is None:
        return Node(key)
    cur = root
    while True:
        if key == cur.key:
            return root
        if key < cur.key:
            if cur.left is None:
                cur.left = Node(key)
                return root
            cur = cur.left
        else:
            if cur.right is None:
                cur.right = Node(key)
                return root
            cur = cur.right


def build_bst(keys: list[int]) -> Node | None:
    """Строит BST последовательной итеративной вставкой ключей."""
    root: Node | None = None
    for key in keys:
        root = insert_iter(root, key)
    return root


# ---------------------------------------------------------------------------
# 2. Измеряемые величины: высота и средняя глубина узла
# ---------------------------------------------------------------------------


def tree_height(root: Node | None) -> int:
    """Высота дерева: число рёбер на самом длинном пути от корня до листа.

    Пустое дерево: -1; один узел: 0. Реализовать итеративно
    (обход в ширину или в глубину с явным стеком/очередью).
    """
    if root is None:
        return -1
    max_depth = 0
    stack: list[tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        if node.left is not None:
            stack.append((node.left, depth + 1))
        if node.right is not None:
            stack.append((node.right, depth + 1))
    return max_depth


def sum_depths(root: Node | None) -> int:
    """Сумма глубин всех узлов (глубина корня — 0). Итеративно."""
    if root is None:
        return 0
    total = 0
    stack: list[tuple[Node, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        total += depth
        if node.left is not None:
            stack.append((node.left, depth + 1))
        if node.right is not None:
            stack.append((node.right, depth + 1))
    return total


def count_nodes(root: Node | None) -> int:
    """Число узлов дерева. Итеративно."""
    if root is None:
        return 0
    count = 0
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        count += 1
        if node.left is not None:
            stack.append(node.left)
        if node.right is not None:
            stack.append(node.right)
    return count


def avg_depth(root: Node | None) -> float:
    """Средняя глубина узла: sum_depths / count_nodes (0.0 для пустого)."""
    n = count_nodes(root)
    if n == 0:
        return 0.0
    return sum_depths(root) / n


def inorder_keys(root: Node | None) -> list[int]:
    """Ключи in-order-обхода (итеративно, с явным стеком) — для верификации."""
    out: list[int] = []
    stack: list[Node] = []
    cur = root
    while cur is not None or stack:
        while cur is not None:
            stack.append(cur)
            cur = cur.left
        cur = stack.pop()
        out.append(cur.key)
        cur = cur.right
    return out


# ---------------------------------------------------------------------------
# 3. Верификация (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Граничные деревья, аналитические значения, сверка с эталоном sorted()."""
    # Граничные случаи: пустое дерево и один узел
    assert tree_height(None) == -1
    assert sum_depths(None) == 0
    assert count_nodes(None) == 0
    assert avg_depth(None) == 0.0
    assert inorder_keys(None) == []

    single = build_bst([42])
    assert tree_height(single) == 0
    assert sum_depths(single) == 0
    assert count_nodes(single) == 1
    assert avg_depth(single) == 0.0
    assert inorder_keys(single) == [42]

    # Типовой случай: [2, 1, 3] — идеально сбалансированное дерево из 3 узлов
    small = build_bst([2, 1, 3])
    assert tree_height(small) == 1
    assert sum_depths(small) == 2  # 0 (корень) + 1 + 1
    assert count_nodes(small) == 3
    assert math.isclose(avg_depth(small), 2 / 3)
    assert inorder_keys(small) == [1, 2, 3]

    # Игнорирование дубликатов при повторной вставке
    insert_iter(small, 2)
    insert_iter(small, 1)
    assert count_nodes(small) == 3
    assert inorder_keys(small) == [1, 2, 3]

    # Вырожденный случай: упорядоченные ключи 1..n и n..1 дают "список"
    n = 100
    degenerate_asc = build_bst(list(range(1, n + 1)))
    assert tree_height(degenerate_asc) == n - 1
    assert avg_depth(degenerate_asc) == (n - 1) / 2  # (0+1+...+(n-1)) / n
    assert inorder_keys(degenerate_asc) == list(range(1, n + 1))

    degenerate_desc = build_bst(list(range(n, 0, -1)))
    assert tree_height(degenerate_desc) == n - 1
    assert avg_depth(degenerate_desc) == (n - 1) / 2
    assert inorder_keys(degenerate_desc) == list(range(1, n + 1))

    # Проверка отсутствия RecursionError на глубокой цепочке (> лимита стека 1000)
    deep_n = 3_000
    deep_tree = build_bst(list(range(1, deep_n + 1)))
    assert tree_height(deep_tree) == deep_n - 1
    assert count_nodes(deep_tree) == deep_n
    assert avg_depth(deep_tree) == (deep_n - 1) / 2
    assert inorder_keys(deep_tree) == list(range(1, deep_n + 1))

    # Сверка с эталоном стандартной библиотеки (sorted) и модулем BST из ЛР 5:
    # инвариант BST — in-order-обход совпадает с sorted() на случайных наборах ключей
    rng = random.Random(0)
    for _ in range(200):
        keys = rng.sample(range(-1000, 1000), rng.randint(1, 60))
        root = build_bst(keys)
        assert inorder_keys(root) == sorted(keys)
        assert count_nodes(root) == len(keys)
        if _LAB05_MODULE is not None and hasattr(_LAB05_MODULE, "BST"):
            bst = _LAB05_MODULE.BST()
            for k in keys:
                bst.insert(k)
            assert inorder_keys(root) == bst.in_order()
            assert tree_height(root) == bst.height()
            assert count_nodes(root) == bst.size()
            for q in keys[:5]:
                assert bst.search(q) is True
            assert bst.search(10_000) is False
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент и каркас замеров (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [100, 300, 1_000, 3_000, 10_000]  # геометрический шаг, n до 10^4
REPEATS = 5
QUERIES = 1_000


def random_keys(n: int, rng: random.Random) -> list[int]:
    """n уникальных случайных ключей (детерминированно по seed варианта)."""
    return rng.sample(range(10 * n), n)


def ordered_keys(n: int) -> list[int]:
    """n упорядоченных ключей 1..n — худший поток вставок для BST."""
    return list(range(1, n + 1))


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Наклон прямой в осях (log10(n), log10(y)) — эмпирический показатель степени."""
    if len(points) < 2:
        return 0.0
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(y) for _, y in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def bench_search(root: Node | None, queries: list[int]) -> float:
    """Медиана времени поиска всех ключей queries по REPEATS запускам."""

    def run() -> None:
        for q in queries:
            node = root
            while node is not None and node.key != q:
                node = node.left if q < node.key else node.right

    run()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def plot_experiment(rows: list[dict[str, float | int]], out_dir: Path) -> list[Path]:
    """Строит графики высоты, средней глубины и времени поиска, сохраняет в out_dir."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — графики пропущены")
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    ns = [int(r["n"]) for r in rows]
    h_rand = [int(r["h_rand"]) for r in rows]
    h_ord = [int(r["h_ord"]) for r in rows]
    d_rand = [float(r["d_rand"]) for r in rows]
    d_ord = [float(r["d_ord"]) for r in rows]
    t_rand = [float(r["t_rand"]) for r in rows]
    t_ord = [float(r["t_ord"]) for r in rows]

    log2_ref = [math.log2(n) for n in ns]
    avl_ref = [1.44 * math.log2(n) for n in ns]
    rand_h_theory = [2.988 * math.log2(n) for n in ns]  # ~4.311 * ln(n)
    # Ожидаемая средняя глубина случайного BST: 2 * (1 + 1/n) * H_n - 4
    rand_d_theory = [
        2.0 * (1.0 + 1.0 / n) * sum(1.0 / k for k in range(1, n + 1)) - 4.0
        for n in ns
    ]

    # 1. График высоты h(n) на фоне опорных кривых log2(n), 1.44*log2(n) и n
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for ax, use_log in ((ax_lin, False), (ax_log, True)):
        ax.plot(ns, h_ord, marker="s", color="tab:red", label="упорядоченные ключи (h = n − 1)")
        ax.plot(ns, ns, linestyle="--", color="black", alpha=0.5, label="опора n")
        ax.plot(ns, h_rand, marker="o", color="tab:blue", label="случайные ключи h(BST)")
        ax.plot(ns, rand_h_theory, linestyle="-.", color="tab:orange", label="теория случ. BST (≈ 4.311·ln n)")
        ax.plot(ns, avl_ref, linestyle="--", color="tab:green", label="граница AVL (1.44·log₂ n)")
        ax.plot(ns, log2_ref, linestyle=":", color="gray", label="опора log₂(n)")
        ax.set_xscale("log")
        if use_log:
            ax.set_yscale("log")
            ax.set_title("Высота h(n): логарифмическая шкала (log-log)")
        else:
            ax.set_title("Высота h(n): линейная ось высоты")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("число ключей n")
        ax.set_ylabel("высота дерева h (в рёбрах)")
        ax.grid(True, which="both", linewidth=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("КИМ-02: высота BST на случайном и упорядоченном потоках вставок", fontsize=12)
    fig.tight_layout()
    p1 = out_dir / "dz02_height_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. График средней глубины узла d(n) на фоне опорных кривых log2(n) и n
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for ax, use_log in ((ax_lin, False), (ax_log, True)):
        ax.plot(ns, d_ord, marker="s", color="tab:red", label="упорядоченные ключи (d = (n − 1)/2)")
        ax.plot(ns, ns, linestyle="--", color="black", alpha=0.5, label="опора n")
        ax.plot(ns, d_rand, marker="o", color="tab:blue", label="случайные ключи d(BST)")
        ax.plot(ns, rand_d_theory, linestyle="-.", color="tab:orange", label="теория случ. BST (≈ 2·ln n − 2.85)")
        ax.plot(ns, log2_ref, linestyle=":", color="gray", label="опора log₂(n)")
        ax.set_xscale("log")
        if use_log:
            ax.set_yscale("log")
            ax.set_title("Средняя глубина d(n): логарифмическая шкала (log-log)")
        else:
            ax.set_title("Средняя глубина d(n): линейная ось глубины")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("число ключей n")
        ax.set_ylabel("средняя глубина узла d")
        ax.grid(True, which="both", linewidth=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("КИМ-02: средняя глубина узла BST на случайном и упорядоченном потоках", fontsize=12)
    fig.tight_layout()
    p2 = out_dir / "dz02_depth_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Сравнение времени поиска (bench_search) и коэффициента замедления
    slope_rand = log_log_slope(list(zip(ns, t_rand)))
    slope_ord = log_log_slope(list(zip(ns, t_ord)))

    fig, (ax_t, ax_ratio) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax_t.plot(ns, t_rand, marker="o", color="tab:blue",
              label=f"случайное BST (наклон ≈ {slope_rand:.2f})")
    ax_t.plot(ns, t_ord, marker="s", color="tab:red",
              label=f"вырожденное BST (наклон ≈ {slope_ord:.2f})")
    n0 = ns[0]
    ax_t.plot(ns, [t_rand[0] * (math.log2(n) / math.log2(n0)) for n in ns],
              linestyle=":", color="gray", label="эталон O(log n)")
    ax_t.plot(ns, [t_ord[0] * (n / n0) for n in ns],
              linestyle="--", color="black", alpha=0.6, label="эталон O(n)")
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_xticks(ns)
    ax_t.set_xticklabels([str(n) for n in ns])
    ax_t.minorticks_off()
    ax_t.set_xlabel("число ключей n")
    ax_t.set_ylabel(f"медиана времени {QUERIES} поисков, с")
    ax_t.set_title("Время поиска (log-log): O(log n) vs O(n)")
    ax_t.grid(True, which="both", linewidth=0.3)
    ax_t.legend(fontsize=8)

    ratios = [to / tr for tr, to in zip(t_rand, t_ord)]
    ax_ratio.plot(ns, ratios, marker="D", color="tab:purple", label="t_упор / t_случ")
    for n_val, ratio in zip(ns, ratios):
        ax_ratio.annotate(f"{ratio:.1f}×", (n_val, ratio),
                          textcoords="offset points", xytext=(0, 7),
                          ha="center", fontsize=8)
    ax_ratio.set_ylim(0, max(ratios) * 1.12)
    ax_ratio.set_xscale("log")
    ax_ratio.set_xticks(ns)
    ax_ratio.set_xticklabels([str(n) for n in ns])
    ax_ratio.minorticks_off()
    ax_ratio.set_xlabel("число ключей n")
    ax_ratio.set_ylabel("замедление (раз)")
    ax_ratio.set_title("Кратность замедления поиска при вырождении BST")
    ax_ratio.grid(True, which="both", linewidth=0.3)
    ax_ratio.legend(fontsize=8)

    fig.suptitle(f"КИМ-02: деградация времени поиска ({QUERIES} одинаковых запросов)", fontsize=12)
    fig.tight_layout()
    p3 = out_dir / "dz02_search_benchmark.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    print("\nГрафики сохранены:")
    for p in saved:
        print(f"  {p}")
    return saved


def run_experiment(seed: int, out_dir: Path | None = None) -> list[dict[str, float | int]]:
    """Таблица: n, высота, средняя глубина и время поиска для двух потоков."""
    rng = random.Random(seed)
    header = (
        f"{'n':>7} {'h_случ':>8} {'d_случ':>8} "
        f"{'h_упор':>8} {'d_упор':>8} {'log2(n)':>8} "
        f"{'t_случ, с':>11} {'t_упор, с':>11} {'t_уп/t_сл':>10}"
    )
    print(header)
    rows: list[dict[str, float | int]] = []
    for n in SIZES:
        root_rand = build_bst(random_keys(n, rng))
        root_ord = build_bst(ordered_keys(n))
        queries = [rng.randint(1, n) for _ in range(QUERIES)]

        h_r = tree_height(root_rand)
        d_r = avg_depth(root_rand)
        h_o = tree_height(root_ord)
        d_o = avg_depth(root_ord)
        t_r = bench_search(root_rand, queries)
        t_o = bench_search(root_ord, queries)
        ratio = t_o / t_r

        print(
            f"{n:>7} {h_r:>8} {d_r:>8.2f} {h_o:>8} {d_o:>8.1f} "
            f"{math.log2(n):>8.2f} {t_r:>11.6f} {t_o:>11.6f} {ratio:>9.1f}x"
        )
        rows.append(
            {
                "n": n,
                "h_rand": h_r,
                "d_rand": d_r,
                "h_ord": h_o,
                "d_ord": d_o,
                "log2_n": math.log2(n),
                "t_rand": t_r,
                "t_ord": t_o,
            }
        )

    slope_rand = log_log_slope([(int(r["n"]), float(r["t_rand"])) for r in rows])
    slope_ord = log_log_slope([(int(r["n"]), float(r["t_ord"])) for r in rows])
    print(f"\nНаклон времени поиска в log-log: t_случ ≈ {slope_rand:.3f}, t_упор ≈ {slope_ord:.3f}")

    target_dir = out_dir if out_dir is not None else (Path(__file__).resolve().parents[2] / "graphs")
    plot_experiment(rows, target_dir)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "graphs",
        help="каталог для сохранения графиков",
    )
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_experiment(seed, args.out)


if __name__ == "__main__":
    main()