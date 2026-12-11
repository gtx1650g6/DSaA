#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий по векторным представлениям».

Реализация:
  1. Точный поиск k ближайших вакансий по косинусной близости (линейный скан).
  2. Приближённый поиск LSH случайными гиперплоскостями (SimHash) с хранением
     бакетов в собственной хеш-таблице с цепочечным хешированием BucketHashTable.
  3. Верификация на репрезентативных тестах, эталонных функциях и файле
     эталонных соответствий варианта (embeddings_ground_truth.json).
  4. Вычислительный эксперимент: компромисс «время запроса — recall@k» для
     разных значений числа гиперплоскостей m, масштабирование линейного скана
     по N, проверка формулы вероятности совпадения бит 1 - theta / pi и графики.

Данные варианта:
    python scripts/generate_data.py --variant 5 --only embeddings

Запуск:
    python Cases/attachments/dz04-semantic-matching-starter.py --variant 5
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
from pathlib import Path
import random
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Vector = list[float]

# ---------------------------------------------------------------------------
# 0. Параметры и загрузка данных варианта / отладочный генератор
# ---------------------------------------------------------------------------

DIM = 24                         # размерность векторов (в данных варианта: 24)
N_CLUSTERS = 8                   # число кластеров-«профессий»
K = 10                           # k ближайших вакансий для каждого резюме
M_BITS = [4, 8, 12, 16, 20, 24]  # число гиперплоскостей (бит подписи)
REPEATS = 5                      # повторов на замер (методика — docs/reproducibility.md)
BENCH_QUERIES = 200              # число резюме в серии замеров времени запроса


def make_clustered_vectors(rng: random.Random, count: int, dim: int = DIM,
                           n_clusters: int = N_CLUSTERS) -> list[Vector]:
    """Отладочные псевдо-эмбеддинги: центр случайной «профессии» + гауссов шум."""
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_clusters)]
    vectors: list[Vector] = []
    for _ in range(count):
        center = centers[rng.randrange(n_clusters)]
        vectors.append([x + rng.gauss(0.0, 0.35) for x in center])
    return vectors


def load_embeddings_csv(path: Path) -> tuple[list[str], list[Vector]]:
    """Загрузка таблицы векторов CSV «id,d00,d01,...» -> (ids, vectors)."""
    ids: list[str] = []
    vectors: list[Vector] = []
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            return ids, vectors
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            ids.append(parts[0])
            vectors.append([float(x) for x in parts[1:]])
    return ids, vectors


def load_ground_truth(path: Path) -> dict[str, set[str]]:
    """Загрузка эталонных соответствий «resume_id -> множество релевантных vacancy_id»."""
    data = json.loads(path.read_text(encoding="utf-8"))
    matches = data.get("matches", {})
    return {rid: set(vids) for rid, vids in matches.items()}


# ---------------------------------------------------------------------------
# 1. Точный поиск: косинусная близость и линейный скан
# ---------------------------------------------------------------------------


def cosine_similarity(u: Vector, v: Vector) -> float:
    """Косинусная близость ненулевых векторов u и v.

    Сложность: O(d) по времени и O(1) по дополнительной памяти, где d —
    размерность векторов (один проход по координатам: d умножений и сложений
    для скалярного произведения и квадратов норм).
    """
    dot = 0.0
    nu = 0.0
    nv = 0.0
    for x, y in zip(u, v):
        dot += x * y
        nu += x * x
        nv += y * y
    denom = math.sqrt(nu * nv)
    if denom == 0.0:
        return 0.0
    return dot / denom


def exact_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Линейный скан: индексы k ближайших к query векторов base.

    Порядок — по убыванию косинусной близости; при равенстве — меньший индекс.
    Если k больше размера базы — вернуть все индексы; если k <= 0 или база пуста — [].

    Сложность: O(N * d + N * log k) по времени (N вычислений косинусной близости
    по O(d) + отбор k лучших через двоичную кучу heapq.nsmallest за O(N log k));
    при фиксированном k << N и d >= log k доминирует O(N * d). Доп. память: O(N)
    на поток оценок (или O(k) внутри кучи).
    """
    n = len(base)
    if k <= 0 or n == 0:
        return []
    k_eff = min(k, n)
    q_norm_sq = sum(x * x for x in query)
    if q_norm_sq == 0.0:
        return list(range(k_eff))
    q_norm = math.sqrt(q_norm_sq)

    scored: list[tuple[float, int]] = []
    for idx, vec in enumerate(base):
        dot = 0.0
        v_norm_sq = 0.0
        for x, y in zip(query, vec):
            dot += x * y
            v_norm_sq += y * y
        sim = dot / (q_norm * math.sqrt(v_norm_sq)) if v_norm_sq > 0.0 else 0.0
        scored.append((-sim, idx))

    if k_eff == n:
        scored.sort()
        return [idx for _neg_sim, idx in scored]
    top = heapq.nsmallest(k_eff, scored)
    return [idx for _neg_sim, idx in top]


# ---------------------------------------------------------------------------
# 2. Ускорение: LSH-подпись случайными гиперплоскостями
#    + собственная хеш-таблица бакетов (по образцу ЛР 8)
# ---------------------------------------------------------------------------


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    """m случайных гиперплоскостей: нормали размерности dim (гауссовы координаты).

    Сферически симметричное распределение N(0, I_d) гарантирует равномерность
    направления каждой гиперплоскости на единичной сфере S^{d-1}.
    Сложность: O(m * d) по времени и памяти.
    """
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)]


def lsh_signature(v: Vector, planes: list[Vector]) -> int:
    """LSH-подпись вектора (SimHash): целое из m бит.

    Бит i равен 1, если скалярное произведение v с i-й гиперплоскостью
    неотрицательно, иначе 0. Подпись инвариантна к положительному масштабу
    вектора: sign((c * v) · r) == sign(v · r) при c > 0.
    Сложность: O(m * d) по времени, O(1) доп. памяти.
    """
    sig = 0
    for i, plane in enumerate(planes):
        dot = 0.0
        for x, y in zip(v, plane):
            dot += x * y
        if dot >= 0.0:
            sig |= (1 << i)
    return sig


class BucketHashTable:
    """Хеш-таблица «подпись -> список индексов векторов», метод цепочек.

    Собственная реализация по образцу ЛР 8. Готовые ассоциативные контейнеры
    (dict и т. п.) для хранения бакетов не используются.
    """

    def __init__(self, n_slots: int = 1024) -> None:
        if n_slots < 1:
            raise ValueError("n_slots должен быть >= 1")
        # Каждый слот — цепочка пар (подпись, список индексов).
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]
        self.num_buckets = 0
        self.num_items = 0

    def _slot_index(self, signature: int) -> int:
        """Номер слота для подписи (мультипликативный хеш Кнута).

        Сложность: O(1).
        """
        return ((signature * 2654435761) & 0xFFFFFFFF) % len(self._slots)

    def add(self, signature: int, index: int) -> None:
        """Добавить индекс вектора в бакет его подписи.

        Ожидаемая сложность: O(1 + B / S), где B — число непустых бакетов,
        S — число слотов (при S >= B составляет O(1)); в худшем случае — O(B).
        """
        chain = self._slots[self._slot_index(signature)]
        for sig, indices in chain:
            if sig == signature:
                indices.append(index)
                self.num_items += 1
                return
        chain.append((signature, [index]))
        self.num_buckets += 1
        self.num_items += 1

    def get(self, signature: int) -> list[int]:
        """Список индексов бакета подписи; пустой список, если бакета нет.

        Ожидаемая сложность: O(1 + B / S) = O(1) при ограниченном заполнении;
        в худшем случае — O(B).
        """
        chain = self._slots[self._slot_index(signature)]
        for sig, indices in chain:
            if sig == signature:
                return indices
        return []

    def bucket_sizes(self) -> list[int]:
        """Размеры всех непустых бакетов (для анализа распределения LSH)."""
        sizes: list[int] = []
        for chain in self._slots:
            for _sig, indices in chain:
                sizes.append(len(indices))
        return sizes

    def check_invariants(self) -> None:
        """Проверка структурных инвариантов таблицы бакетов."""
        total_buckets = 0
        total_items = 0
        for slot_idx, chain in enumerate(self._slots):
            seen: set[int] = set()
            for sig, indices in chain:
                assert self._slot_index(sig) == slot_idx
                assert sig not in seen
                assert len(indices) > 0
                seen.add(sig)
                total_buckets += 1
                total_items += len(indices)
        assert total_buckets == self.num_buckets
        assert total_items == self.num_items


def build_lsh_index(base: list[Vector], planes: list[Vector],
                    n_slots: int = 4096) -> BucketHashTable:
    """Построение LSH-индекса по базе из N векторов.

    Сложность: O(N * m * d) на вычисление подписей + O(N) на вставку в
    BucketHashTable (при n_slots >= числа непустых бакетов).
    """
    table = BucketHashTable(n_slots=n_slots)
    for j, vec in enumerate(base):
        table.add(lsh_signature(vec, planes), j)
    return table


def lsh_top_k(query: Vector, base: list[Vector], k: int,
              planes: list[Vector], table: BucketHashTable) -> list[int]:
    """Приближённый поиск: кандидаты — бакет подписи запроса, далее точный отбор.

    Если кандидатов меньше k — вернуть всех найденных (recall@k это учтёт).
    Сложность запроса: O(m * d + C * d + C * log k), где C — размер бакета
    кандидатов для подписи запроса (при равномерном разбиении E[C] ≈ N / 2^m,
    на кластерных данных C ≈ размеру кластера или его подбакета << N).
    """
    if k <= 0 or not base:
        return []
    sig = lsh_signature(query, planes)
    candidates = table.get(sig)
    if not candidates:
        return []
    cand_vectors = [base[idx] for idx in candidates]
    local_best = exact_top_k(query, cand_vectors, k)
    return [candidates[pos] for pos in local_best]


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    """Доля точных top-k ответов, найденных приближённым поиском (0.0–1.0)."""
    if not exact_ids:
        return 1.0 if not approx_ids else 0.0
    exact_set = set(exact_ids)
    hits = sum(1 for x in set(approx_ids) if x in exact_set)
    return hits / len(exact_set)


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и сверка с эталоном (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def _reference_cosine(u: Vector, v: Vector) -> float:
    """Эталон из стандартной библиотеки: косинус через math.fsum и math.sqrt."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — индекс."""
    order = sorted(range(len(base)),
                   key=lambda i: (-_reference_cosine(query, base[i]), i))
    return order[:k]


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- косинусная близость: сонаправленные, ортогональные, противоположные ---
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0,
                        abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    # --- точный поиск: граничные случаи ---
    assert exact_top_k([1.0, 0.0], [], 3) == []                            # пустая база
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 0) == []                  # k = 0
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]                 # база из одного
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]  # k > базы
    # равенство близостей -> меньший индекс раньше
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [2.0, 2.0], [4.0, 4.0]], 2) == [0, 1]

    # --- точный поиск: сверка с эталоном sorted()+math на случайных входах ---
    rng = random.Random(0)
    for _ in range(200):
        base = [[rng.gauss(0.0, 1.0) for _ in range(5)]
                for _ in range(rng.randint(1, 40))]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    # --- LSH-подпись: диапазон, инвариантность к масштабу и противоположный вектор ---
    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2 ** 6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig
    # Противоположный вектор (если нет строгого нуля скалярного произведения) инвертирует биты
    neg_sig = lsh_signature([-x for x in vec], planes)
    assert (sig ^ neg_sig) == (2 ** 6 - 1)

    # --- собственная хеш-таблица против эталона dict (мало слотов => коллизии) ---
    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    table.check_invariants()
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])
    assert table.get(999999) == []

    # --- LSH top-k при m = 0 (один бакет со всеми векторами) == exact_top_k ---
    base_small = [[rng.gauss(0.0, 1.0) for _ in range(5)] for _ in range(30)]
    q_small = [rng.gauss(0.0, 1.0) for _ in range(5)]
    tbl_all = build_lsh_index(base_small, [], n_slots=8)
    assert lsh_top_k(q_small, base_small, 5, [], tbl_all) == exact_top_k(q_small, base_small, 5)

    # --- recall@k: полное совпадение, пустое пересечение, половина, короткий ответ ---
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    assert recall_at_k([1, 2, 3, 4], [2]) == 0.25
    assert recall_at_k([1, 2, 3, 4], []) == 0.0
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: время запроса, recall@k, масштабирование по N и графики
# ---------------------------------------------------------------------------


def bench_per_query(fn, queries: list[Vector]) -> float:
    """Медиана времени одного запроса по REPEATS прогонам серии, с прогревом."""
    fn(queries[0])  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def bench_once(fn, *args) -> float:
    """Медиана времени вызова fn(*args) по REPEATS прогонам, с прогревом."""
    fn(*args)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Угловой коэффициент линейной регрессии в осях (log10 N, log10 t)."""
    xs = [math.log10(n) for n, t in points if n > 0 and t > 0]
    ys = [math.log10(t) for n, t in points if n > 0 and t > 0]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def cluster_precision_at_k(query_ids: list[str],
                           vac_ids: list[str],
                           answers: list[list[int]],
                           ground_truth: dict[str, set[str]]) -> float:
    """Средняя доля рекомендованных вакансий из «правильного» кластера-профессии."""
    scores: list[float] = []
    for rid, idxs in zip(query_ids, answers):
        relevant = ground_truth.get(rid, set())
        if not idxs:
            scores.append(0.0)
            continue
        hits = sum(1 for i in idxs if vac_ids[i] in relevant)
        scores.append(hits / len(idxs))
    return statistics.fmean(scores) if scores else 0.0


def verify_charikar_angle_law(vacancies: list[Vector],
                              resumes: list[Vector],
                              rng: random.Random,
                              n_planes: int = 256,
                              n_pairs: int = 1200) -> tuple[list[float], list[float]]:
    """Эмпирическая проверка формулы P[bit_match] = 1 - theta / pi на парах векторов."""
    dim = len(vacancies[0])
    planes = random_hyperplanes(n_planes, dim, rng)
    r_sigs = [lsh_signature(v, planes) for v in resumes[:200]]
    v_sigs = [lsh_signature(v, planes) for v in vacancies[:200]]

    angles: list[float] = []
    emp_probs: list[float] = []
    for _ in range(n_pairs):
        i = rng.randrange(len(r_sigs))
        j = rng.randrange(len(v_sigs))
        cos_val = max(-1.0, min(1.0, cosine_similarity(resumes[i], vacancies[j])))
        theta = math.acos(cos_val)
        diff_bits = (r_sigs[i] ^ v_sigs[j]).bit_count()
        match_prob = 1.0 - diff_bits / n_planes
        angles.append(theta)
        emp_probs.append(match_prob)
    return angles, emp_probs


def sample_cosine_distributions(resume_ids: list[str],
                                resumes: list[Vector],
                                vac_ids: list[str],
                                vacancies: list[Vector],
                                ground_truth: dict[str, set[str]],
                                rng: random.Random,
                                n_samples: int = 4000) -> tuple[list[float], list[float]]:
    """Выборка косинусных близостей для пар внутри одного кластера и между разными."""
    same_cos: list[float] = []
    diff_cos: list[float] = []
    for _ in range(n_samples):
        i = rng.randrange(len(resumes))
        j = rng.randrange(len(vacancies))
        c = cosine_similarity(resumes[i], vacancies[j])
        if vac_ids[j] in ground_truth.get(resume_ids[i], set()):
            same_cos.append(c)
        else:
            diff_cos.append(c)
    return same_cos, diff_cos


def plot_experiment(t_exact: float,
                    lsh_rows: list[dict[str, float | int]],
                    scaling_rows: list[dict[str, float | int]],
                    same_cos: list[float],
                    diff_cos: list[float],
                    angles: list[float],
                    emp_probs: list[float],
                    n_vacancies: int,
                    out_dir: Path) -> list[Path]:
    """Построение и сохранение 3 графиков для отчёта ДЗ-4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    ms = [int(r["m"]) for r in lsh_rows]
    t_lsh_ms = [float(r["t_query"]) * 1e3 for r in lsh_rows]
    recalls = [float(r["recall"]) for r in lsh_rows]
    speedups = [float(r["speedup"]) for r in lsh_rows]
    t_build_ms = [float(r["t_build"]) * 1e3 for r in lsh_rows]
    avg_cands = [float(r["avg_candidates"]) for r in lsh_rows]

    # 1. Компромисс «время запроса — recall@K» и зависимость ускорения/полноты от m
    fig, (ax_pareto, ax_m) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    ax_pareto.plot(t_lsh_ms, recalls, marker="o", color="tab:blue", linewidth=1.8,
                   label="LSH (случайные гиперплоскости)")
    ax_pareto.scatter([t_exact * 1e3], [1.0], marker="*", s=190, color="tab:red", zorder=5,
                      label=f"точный скан ({t_exact * 1e3:.2f} мс, recall = 1.00)")

    offsets = [(10, -14), (10, -14), (10, -12), (10, -10), (10, 6), (-48, 8)]
    for idx, (m_val, tm, rc) in enumerate(zip(ms, t_lsh_ms, recalls)):
        dx, dy = offsets[idx % len(offsets)]
        ax_pareto.annotate(
            f"m={m_val} ({rc:.2f})",
            (tm, rc),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
            color="navy",
            arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.6, "alpha": 0.7},
        )

    ax_pareto.set_xscale("log")
    ax_pareto.set_xticks([0.15, 0.25, 0.5, 1.0, 2.0, 4.0])
    ax_pareto.set_xticklabels(["0.15", "0.25", "0.5", "1.0", "2.0", "4.0"])
    ax_pareto.minorticks_off()
    ax_pareto.set_title(f"Компромисс «время запроса — recall@{K}» (N = {n_vacancies})")
    ax_pareto.set_xlabel("медианное время запроса, мс (log-шкала; меньше — лучше)")
    ax_pareto.set_ylabel(f"recall@{K} относительно точного скана (больше — лучше)")
    ax_pareto.set_ylim(0.0, 1.09)
    ax_pareto.set_xlim(min(t_lsh_ms) * 0.65, t_exact * 1e3 * 1.45)
    ax_pareto.grid(True, which="both", linewidth=0.3)
    ax_pareto.legend(fontsize=8, loc="lower right")

    ax_m2 = ax_m.twinx()
    l1 = ax_m.plot(ms, recalls, marker="o", color="tab:blue", linewidth=1.8,
                   label=f"recall@{K} (левая ось)")
    l2 = ax_m2.plot(ms, speedups, marker="s", color="tab:orange", linewidth=1.8,
                    label="ускорение t_exact / t_lsh (правая ось)")
    for m_val, sp in zip(ms, speedups):
        ax_m2.annotate(f"{sp:.1f}×", (m_val, sp),
                       textcoords="offset points", xytext=(0, 6),
                       ha="center", fontsize=8, color="darkorange")
    ax_m.set_xticks(ms)
    ax_m.set_xlabel("число гиперплоскостей m (бит подписи)")
    ax_m.set_ylabel(f"recall@{K}", color="tab:blue")
    ax_m2.set_ylabel("ускорение относительно линейного скана (раз)", color="tab:orange")
    ax_m.set_ylim(0.0, 1.08)
    ax_m2.set_ylim(0.0, max(speedups) * 1.18)
    ax_m.set_title("Влияние числа гиперплоскостей m на полноту и ускорение")
    ax_m.grid(True, linewidth=0.3)
    lines_all = l1 + l2
    ax_m.legend(lines_all, [l.get_label() for l in lines_all], fontsize=8, loc="lower center")

    fig.suptitle("КИМ-04 (ДЗ-4): компромисс «скорость — полнота» в LSH (кейс hh.ru)", fontsize=12)
    fig.tight_layout()
    p1 = out_dir / "dz04_speed_vs_recall.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Масштабирование линейного скана по N + время построения индекса и размер бакета
    fig, (ax_scale, ax_idx) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    ns = [int(r["n"]) for r in scaling_rows]
    t_ex_n = [float(r["t_exact"]) * 1e3 for r in scaling_rows]
    t_lsh8_n = [float(r["t_lsh8"]) * 1e3 for r in scaling_rows]
    t_lsh12_n = [float(r["t_lsh12"]) * 1e3 for r in scaling_rows]
    slope_ex = log_log_slope([(n, t) for n, t in zip(ns, t_ex_n)])
    slope_8 = log_log_slope([(n, t) for n, t in zip(ns, t_lsh8_n)])
    slope_12 = log_log_slope([(n, t) for n, t in zip(ns, t_lsh12_n)])

    ax_scale.plot(ns, t_ex_n, marker="s", color="tab:red",
                  label=f"линейный скан O(N·d) (наклон ≈ {slope_ex:.2f})")
    ax_scale.plot(ns, t_lsh8_n, marker="o", color="tab:blue",
                  label=f"LSH m = 8 (наклон ≈ {slope_8:.2f})")
    ax_scale.plot(ns, t_lsh12_n, marker="^", color="tab:green",
                  label=f"LSH m = 12 (наклон ≈ {slope_12:.2f})")
    ax_scale.plot(ns, [t_ex_n[0] * (n / ns[0]) for n in ns],
                  linestyle="--", color="gray", alpha=0.8, label="эталон O(N)")
    ax_scale.set_xscale("log")
    ax_scale.set_yscale("log")
    ax_scale.set_xticks(ns)
    ax_scale.set_xticklabels([str(n) for n in ns])
    ax_scale.minorticks_off()
    ax_scale.set_xlabel("размер базы вакансий N")
    ax_scale.set_ylabel("медианное время 1 запроса, мс")
    ax_scale.set_title("Масштабирование времени запроса от N (log-log)")
    ax_scale.grid(True, which="both", linewidth=0.3)
    ax_scale.legend(fontsize=8)

    ax_idx2 = ax_idx.twinx()
    b1 = ax_idx.bar([m - 0.65 for m in ms], avg_cands, width=1.3, color="tab:cyan", alpha=0.8,
                    label="ср. число кандидатов C (левая ось)")
    l_build = ax_idx2.plot(ms, t_build_ms, marker="D", color="tab:purple", linewidth=1.8,
                           label="время построения индекса, мс (правая ось)")
    for m_val, cand in zip(ms, avg_cands):
        ax_idx.annotate(f"{cand:.0f}", (m_val - 0.65, cand),
                        textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=8, color="teal")
    ax_idx.set_xticks(ms)
    ax_idx.set_xlabel("число гиперплоскостей m")
    ax_idx.set_ylabel("среднее число кандидатов C в бакете запроса", color="teal")
    ax_idx2.set_ylabel("время построения индекса O(N·m·d), мс", color="tab:purple")
    ax_idx.set_ylim(0, max(avg_cands) * 1.2)
    ax_idx2.set_ylim(0, max(t_build_ms) * 1.2)
    ax_idx.set_title(f"Размер бакета кандидатов и цена индексирования (N = {n_vacancies})")
    ax_idx.grid(True, axis="y", linewidth=0.3)
    ax_idx.legend([b1, l_build[0]], [b1.get_label(), l_build[0].get_label()],
                  fontsize=8, loc="upper center")

    fig.suptitle("КИМ-04 (ДЗ-4): асимптотика линейного скана и стоимость LSH-индекса", fontsize=12)
    fig.tight_layout()
    p2 = out_dir / "dz04_scaling_and_index.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Косинусная разделимость кластеров и проверка закона P[match] = 1 - theta / pi
    fig, (ax_cos, ax_law) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    if same_cos and diff_cos:
        w_diff = [100.0 / len(diff_cos)] * len(diff_cos)
        w_same = [100.0 / len(same_cos)] * len(same_cos)
        ax_cos.hist(diff_cos, bins=30, weights=w_diff, alpha=0.70, color="tab:gray",
                    label=f"разные кластеры (ср. = {statistics.fmean(diff_cos):.2f}, max = {max(diff_cos):.2f})")
        ax_cos.hist(same_cos, bins=8, weights=w_same, alpha=0.80, color="tab:green",
                    label=f"один кластер (ср. = {statistics.fmean(same_cos):.2f}, min = {min(same_cos):.2f})")
        ax_cos.set_xlabel("косинусная близость cos(u, v)")
        ax_cos.set_ylabel("доля пар в бине, %")
        ax_cos.set_title("Распределение косинусной близости пар «резюме — вакансия»")
        ax_cos.grid(True, linewidth=0.3)
        ax_cos.legend(fontsize=8, loc="upper left")

    ax_law.scatter(angles, emp_probs, s=10, alpha=0.35, color="tab:blue",
                   label="эмпирическая доля совпавших бит (256 плоскостей)")
    thetas = [math.pi * i / 200 for i in range(201)]
    ax_law.plot(thetas, [1.0 - th / math.pi for th in thetas],
                color="tab:red", linewidth=2.0, linestyle="--",
                label="теория: P = 1 − θ / π")
    ax_law.set_xlabel("угол между векторами θ = arccos(cos(u, v)), рад")
    ax_law.set_ylabel("вероятность совпадения одного бита подписи")
    ax_law.set_title("Свойство LSH случайных гиперплоскостей (теорема Чарикара)")
    ax_law.set_xlim(0, math.pi)
    ax_law.set_ylim(0, 1.05)
    ax_law.grid(True, linewidth=0.3)
    ax_law.legend(fontsize=8)

    fig.suptitle("КИМ-04 (ДЗ-4): геометрия эмбеддингов варианта 5 и принцип работы LSH", fontsize=12)
    fig.tight_layout()
    p3 = out_dir / "dz04_geometry_and_lsh_law.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    print("\nГрафики сохранены:")
    for p in saved:
        print(f"  {p}")
    return saved


def run_experiment(seed: int,
                   data_dir: Path | None = None,
                   out_dir: Path | None = None) -> None:
    """Полный эксперимент на данных варианта (или отладочных данных)."""
    rng = random.Random(seed)
    res_ids: list[str] = []
    vac_ids: list[str] = []
    ground_truth: dict[str, set[str]] = {}

    if data_dir is not None and (data_dir / "embeddings_vacancies.csv").is_file():
        res_ids, resumes_all = load_embeddings_csv(data_dir / "embeddings_resumes.csv")
        vac_ids, vacancies = load_embeddings_csv(data_dir / "embeddings_vacancies.csv")
        gt_path = data_dir / "embeddings_ground_truth.json"
        if gt_path.is_file():
            ground_truth = load_ground_truth(gt_path)
        dim = len(vacancies[0])
        source_label = f"данные варианта ({data_dir.name}: {len(resumes_all)} резюме, {len(vacancies)} вакансий, d={dim})"
    else:
        vacancies = make_clustered_vectors(rng, 2_000, DIM, N_CLUSTERS)
        resumes_all = make_clustered_vectors(rng, 200, DIM, N_CLUSTERS)
        dim = DIM
        source_label = f"встроенный генератор ({len(resumes_all)} резюме, {len(vacancies)} вакансий, d={dim})"

    queries = resumes_all[:min(BENCH_QUERIES, len(resumes_all))]
    query_ids = res_ids[:len(queries)] if res_ids else []

    print(f"\n=== Эксперимент ДЗ-4: {source_label} ===")
    print(f"Серия запросов для замеров: {len(queries)} резюме, K = {K}, REPEATS = {REPEATS}")

    # 1. Точный линейный скан и верификация на эталонных соответствиях (ground truth)
    exact_answers = [exact_top_k(q, vacancies, K) for q in queries]
    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), queries)

    if ground_truth and query_ids:
        exact_all_answers = [exact_top_k(q, vacancies, K) for q in resumes_all]
        gt_prec_all = cluster_precision_at_k(res_ids, vac_ids, exact_all_answers, ground_truth)
        gt_prec_sub = cluster_precision_at_k(query_ids, vac_ids, exact_answers, ground_truth)
        print(f"Верификация точного поиска по ground_truth (все {len(resumes_all)} резюме): "
              f"кластерная точность@{K} = {gt_prec_all:.4f} ({gt_prec_all * 100:.2f}%)")
    else:
        gt_prec_sub = 0.0

    # 2. Сравнение точного поиска и LSH для разных m
    print(f"\n{'Метод':<14} {'t_запр, мс':>11} {'Ускор.':>8} {'t_инд, мс':>10} "
          f"{'Бакеты':>8} {'Ср.канд.':>9} {'% базы':>8} {'Recall@10':>10} {'Класт.@10':>10}")
    print(f"{'Точный скан':<14} {t_exact * 1e3:>11.3f} {'1.0x':>8} {'—':>10} "
          f"{'1':>8} {len(vacancies):>9.1f} {'100.0%':>8} {'1.000':>10} {gt_prec_sub:>10.4f}")

    # Вложенный набор гиперплоскостей: каждое увеличение m строго уточняет разбиение
    all_planes = random_hyperplanes(max(M_BITS), dim, rng)
    lsh_rows: list[dict[str, float | int]] = []
    for m in M_BITS:
        planes = all_planes[:m]
        t_build = bench_once(build_lsh_index, vacancies, planes, 4096)
        table = build_lsh_index(vacancies, planes, n_slots=4096)
        table.check_invariants()

        t_lsh = bench_per_query(
            lambda q: lsh_top_k(q, vacancies, K, planes, table), queries)
        lsh_answers = [lsh_top_k(q, vacancies, K, planes, table) for q in queries]
        recall = statistics.fmean(
            recall_at_k(exact_answers[i], lsh_answers[i]) for i in range(len(queries)))
        cand_counts = [len(table.get(lsh_signature(q, planes))) for q in queries]
        avg_cands = statistics.fmean(cand_counts)
        empty_q = sum(1 for c in cand_counts if c == 0)
        lt_k_q = sum(1 for c in cand_counts if c < K)
        speedup = t_exact / t_lsh if t_lsh > 0 else 0.0
        gt_lsh = (cluster_precision_at_k(query_ids, vac_ids, lsh_answers, ground_truth)
                  if ground_truth and query_ids else 0.0)
        b_sizes = table.bucket_sizes()
        max_b = max(b_sizes) if b_sizes else 0

        print(f"{f'LSH m={m}':<14} {t_lsh * 1e3:>11.3f} {f'{speedup:.1f}x':>8} {t_build * 1e3:>10.2f} "
              f"{table.num_buckets:>8} {avg_cands:>9.1f} {f'{100 * avg_cands / len(vacancies):.1f}%':>8} "
              f"{recall:>10.3f} {gt_lsh:>10.4f}")
        lsh_rows.append({
            "m": m,
            "t_query": t_lsh,
            "speedup": speedup,
            "t_build": t_build,
            "num_buckets": table.num_buckets,
            "max_bucket": max_b,
            "avg_candidates": avg_cands,
            "empty_queries": empty_q,
            "lt_k_queries": lt_k_q,
            "recall": recall,
            "cluster_prec": gt_lsh,
        })

    print("\nДополнительная статистика бакетов LSH:")
    for r in lsh_rows:
        print(f"  m={int(r['m']):>2}: непустых бакетов={int(r['num_buckets']):>4}, "
              f"макс. бакет={int(r['max_bucket']):>4}, "
              f"запросов с 0 канд.={int(r['empty_queries']):>3}, "
              f"запросов с <{K} канд.={int(r['lt_k_queries']):>3}")

    # 3. Масштабирование линейного скана (и LSH m=8, 12) по размеру базы N
    scale_sizes = [n for n in (250, 500, 1_000, 2_000) if n <= len(vacancies)]
    planes8 = random_hyperplanes(8, dim, random.Random(seed + 100))
    planes12 = random_hyperplanes(12, dim, random.Random(seed + 200))
    scaling_rows: list[dict[str, float | int]] = []
    print("\n=== Масштабирование времени одного запроса от размера базы N ===")
    print(f"{'N':>6} {'Точный, мс':>12} {'LSH m=8, мс':>13} {'LSH m=12, мс':>14}")
    for n in scale_sizes:
        sub_base = vacancies[:n]
        tbl8 = build_lsh_index(sub_base, planes8, n_slots=4096)
        tbl12 = build_lsh_index(sub_base, planes12, n_slots=4096)
        te = bench_per_query(lambda q: exact_top_k(q, sub_base, K), queries)
        t8 = bench_per_query(lambda q: lsh_top_k(q, sub_base, K, planes8, tbl8), queries)
        t12 = bench_per_query(lambda q: lsh_top_k(q, sub_base, K, planes12, tbl12), queries)
        print(f"{n:>6} {te * 1e3:>12.3f} {t8 * 1e3:>13.3f} {t12 * 1e3:>14.3f}")
        scaling_rows.append({"n": n, "t_exact": te, "t_lsh8": t8, "t_lsh12": t12})

    slope_exact = log_log_slope([(int(r["n"]), float(r["t_exact"])) for r in scaling_rows])
    print(f"Наклон линейного скана в log-log по N: ≈ {slope_exact:.3f} (теория O(N): 1.000)")

    # 4. Геометрия кластеров и проверка закона P[bit match] = 1 - theta / pi
    same_cos: list[float] = []
    diff_cos: list[float] = []
    if ground_truth and res_ids and vac_ids:
        same_cos, diff_cos = sample_cosine_distributions(
            res_ids, resumes_all, vac_ids, vacancies, ground_truth, random.Random(seed + 300))
        print(f"\nКосинусная близость в данных варианта: "
              f"внутри кластера = {statistics.fmean(same_cos):.4f} "
              f"(min={min(same_cos):.3f}), между кластерами = {statistics.fmean(diff_cos):.4f} "
              f"(max={max(diff_cos):.3f})")

    angles, emp_probs = verify_charikar_angle_law(vacancies, resumes_all, random.Random(seed + 400))
    mae_law = statistics.fmean(abs(p - (1.0 - th / math.pi)) for th, p in zip(angles, emp_probs))
    print(f"Проверка закона LSH P = 1 - theta/pi (256 гиперплоскостей, 1200 пар): MAE = {mae_law:.4f}")

    if out_dir is not None:
        plot_experiment(
            t_exact,
            lsh_rows,
            scaling_rows,
            same_cos,
            diff_cos,
            angles,
            emp_probs,
            len(vacancies),
            out_dir,
        )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument("--data-dir", type=Path, default=repo_root / "data" / "generated",
                    help="каталог с файлами embeddings_*.csv и embeddings_ground_truth.json")
    ap.add_argument("--out", type=Path, default=repo_root / "graphs",
                    help="каталог для сохранения графиков")
    args = ap.parse_args()

    seed = 30 + args.variant  # см. docs/reproducibility.md
    random.seed(seed)
    self_check()
    run_experiment(seed, data_dir=args.data_dir, out_dir=args.out)


if __name__ == "__main__":
    main()
