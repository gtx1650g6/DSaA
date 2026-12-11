#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-07 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон считаем не встречающимся: возвращаем ([], 0);
- таблицу плохого символа стройте словарём {символ: индекс}, а не списком
  на 256 позиций — тексты могут содержать произвольные символы Юникода.

Запуск: python lab07-substring-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию.

    Ожидаемая сложность: в лучшем/среднем на случайном тексте — O(n),
    в худшем (напр., text="a"*n, pattern="a"*(m-1)+"b") — O(n * m);
    доп. память — O(1) (без учёта списка результатов).

    Эталон для сверки остальных алгоритмов: прост настолько, что в его
    корректности легко убедиться. Считайте каждое сравнение символов.
    """
    if not pattern:
        return [], 0
    n = len(text)
    m = len(pattern)
    if m > n:
        return [], 0

    occurrences: list[int] = []
    comparisons = 0
    for i in range(n - m + 1):
        matched = True
        for j in range(m):
            comparisons += 1
            if text[i + j] != pattern[j]:
                matched = False
                break
        if matched:
            occurrences.append(i)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Ожидаемая сложность построения: O(m) по времени и O(m) по памяти
    (значение j увеличивается суммарно не более m - 1 раз и уменьшается
    при откатах строго не меньше, чем на 1 за шаг).
    """
    m = len(pattern)
    if m == 0:
        return []
    pi = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта.

    Ожидаемая сложность: O(n + m) в лучшем, среднем и худшем случаях
    (не более 2n сравнений символов текста с шаблоном); доп. память — O(m).

    После найденного вхождения продолжайте по префикс-функции —
    перекрывающиеся вхождения не должны теряться.
    """
    if not pattern:
        return [], 0
    n = len(text)
    m = len(pattern)
    if m > n:
        return [], 0

    pi = prefix_function(pattern)
    occurrences: list[int] = []
    comparisons = 0
    j = 0
    for i in range(n):
        while True:
            comparisons += 1
            if text[i] == pattern[j]:
                j += 1
                break
            if j == 0:
                break
            j = pi[j - 1]
        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1]
    return occurrences, comparisons


def rabin_karp_search(text: str, pattern: str,
                      base: int = 256, mod: int = 1_000_000_007) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна пересчитывается за O(1) при сдвиге на один символ.
    При совпадении хешей ОБЯЗАТЕЛЬНА посимвольная проверка окна:
    равенство хешей не гарантирует равенства строк (коллизии).
    Ожидаемая сложность: O(n + m) в среднем (при редких коллизиях),
    O(n * m) в худшем случае (все окна дают коллизию или совпадение);
    доп. память — O(1) (без учёта списка результатов).
    """
    if not pattern:
        return [], 0
    n = len(text)
    m = len(pattern)
    if m > n:
        return [], 0

    high_pow = pow(base, m - 1, mod)
    p_hash = 0
    t_hash = 0
    for k in range(m):
        p_hash = (p_hash * base + ord(pattern[k])) % mod
        t_hash = (t_hash * base + ord(text[k])) % mod

    occurrences: list[int] = []
    comparisons = 0
    last_start = n - m
    for i in range(last_start + 1):
        if t_hash == p_hash:
            matched = True
            for j in range(m):
                comparisons += 1
                if text[i + j] != pattern[j]:
                    matched = False
                    break
            if matched:
                occurrences.append(i)
        if i < last_start:
            t_hash = (t_hash - ord(text[i]) * high_pow) % mod
            t_hash = (t_hash * base + ord(text[i + m])) % mod
    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern. Используется Бойером–Муром для сдвига.
    """
    return {ch: idx for idx, ch in enumerate(pattern)}


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица сдвигов по эвристике хорошего суффикса (требование уровня «10»).

    shift[j + 1] задаёт безопасный сдвиг при несовпадении на позиции j шаблона
    (совпавший суффикс — pattern[j + 1 : m]), а shift[0] — сдвиг после полного
    совпадения шаблона с окном текста (чтобы не терять перекрытия).
    """
    m = len(pattern)
    shift = [0] * (m + 1)
    bpos = [0] * (m + 1)

    i = m
    j = m + 1
    bpos[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = bpos[j]
        i -= 1
        j -= 1
        bpos[i] = j

    j = bpos[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = bpos[j]
    return shift


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение с конца шаблона, сдвиг по максимуму
    эвристики плохого символа и эвристики хорошего суффикса (сдвиг >= 1).

    Ожидаемая сложность: в лучшем/среднем на большом алфавите — O(n / m)
    сублинейно по числу сравнений; в худшем при поиске всех вхождений
    (эвристика хорошего суффикса без правила Галиля) — O(n * m) при
    множестве вхождений (например, "aa" в "aaaa"), а при отсутствии
    вхождений с хорошим суффиксом — O(n); доп. память — O(|Sigma_P| + m).
    """
    if not pattern:
        return [], 0
    n = len(text)
    m = len(pattern)
    if m > n:
        return [], 0

    bad_char = bad_char_table(pattern)
    good_suffix = good_suffix_table(pattern)
    occurrences: list[int] = []
    comparisons = 0

    s = 0
    while s <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[s + j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(s)
            s += good_suffix[0]
        else:
            bc_shift = j - bad_char.get(text[s + j], -1)
            gs_shift = good_suffix[j + 1]
            s += max(1, bc_shift, gs_shift)
    return occurrences, comparisons


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check() -> None:
    """Граничные и типовые случаи + сверка всех алгоритмов с эталоном."""
    # эталон сам по себе должен вести себя ожидаемо
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []

    # префикс-функция: классические примеры (проверьте вручную на бумаге)
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]

    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    for search in algorithms:
        name = search.__name__
        occ, _ = search("aaaa", "aa")
        assert occ == [0, 1, 2], f"{name}: перекрывающиеся вхождения теряются"
        occ, _ = search("abc", "abc")
        assert occ == [0], f"{name}: шаблон, равный тексту"
        occ, _ = search("abc", "abcd")
        assert occ == [], f"{name}: шаблон длиннее текста"
        occ, _ = search("", "a")
        assert occ == [], f"{name}: пустой текст"
        occ, _ = search("abc", "")
        assert occ == [], f"{name}: пустой шаблон (инвариант заготовки)"

    # сверка с эталоном на случайных строках над малым алфавитом:
    # короткий алфавит провоцирует и перекрытия, и коллизии хешей
    rng = random.Random(0)
    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 60)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, (
                f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
            assert comparisons >= 0

    # проверка на Юникоде (в т.ч. кириллице и суррогатно-безопасных кодах > 255)
    unicode_cases = [
        ("привет, мир! приветствую всех", "привет"),
        ("абракадабра", "абра"),
        ("αβγαβγαβ", "αβγ"),
        ("🔍поиск🔍поиск", "🔍поиск"),
    ]
    for text, pattern in unicode_cases:
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, f"{search.__name__} (unicode): {occ} != {expected}"
            assert comparisons > 0

    # проверка устойчивости Рабина–Карпа к коллизиям хеша (искусственно малый mod)
    for small_mod in (1, 3, 7):
        for text, pattern in [
            ("abacabadabacaba", "aba"),
            ("aaaaab", "aab"),
            ("пример текста с коллизией", "текст"),
        ]:
            expected = reference_occurrences(text, pattern)
            occ, comparisons = rabin_karp_search(text, pattern, base=256, mod=small_mod)
            assert occ == expected, (
                f"rabin_karp_search (mod={small_mod}): {occ} != {expected}"
            )
            assert comparisons >= len(pattern)

    # проверка эвристики хорошего суффикса и граничных случаев Бойера–Мура
    assert bad_char_table("abacaba") == {"a": 6, "b": 5, "c": 3}
    assert good_suffix_table("cabab")[0] > 0
    for text, pattern in [
        ("cababababcabab", "cabab"),
        ("aaaaaaaaaa", "aaa"),
        ("bbbbbbbbbb", "a"),
        ("xyz", "z"),
    ]:
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, _ = search(text, pattern)
            assert occ == expected, f"{search.__name__}: {occ} != {expected}"

    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md;
#    полные наборы по варианту генерирует scripts/generate_data.py)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5

# небольшой лексикон для естественно-подобного текста (частоты символов
# и длины слов ближе к обычному тексту, чем равномерный случайный шум)
LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


ALGO_STYLES = {
    "наивный": ("#d62728", "-", "o"),
    "КМП": ("#1f77b4", "-", "s"),
    "Рабин–Карп": ("#ff7f0e", "--", "^"),
    "Бойер–Мур": ("#2ca02c", "-", "D"),
}


def plot_text_results(
    title_label: str,
    slug: str,
    lengths: list[int],
    records: dict[str, tuple[list[int], list[float]]],
    out_dir: Path,
    log_y_cmp: bool = False,
) -> Path:
    """Строит графики числа сравнений и времени выполнения в зависимости от |P|."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_cmp, ax_time) = plt.subplots(1, 2, figsize=(13, 5))

    x_positions = list(range(len(lengths)))
    for name, (cmps, times) in records.items():
        color, ls, marker = ALGO_STYLES[name]
        ax_cmp.plot(
            x_positions, cmps, color=color, linestyle=ls, marker=marker,
            linewidth=2, label=name,
        )
        ax_time.plot(
            x_positions, times, color=color, linestyle=ls, marker=marker,
            linewidth=2, label=name,
        )

    ax_cmp.set_title(f"Число сравнений символов ({title_label})")
    ax_cmp.set_xlabel("Длина шаблона |P|")
    ax_cmp.set_ylabel("Число сравнений символов")
    ax_cmp.set_xticks(x_positions, [str(m) for m in lengths])
    if log_y_cmp:
        ax_cmp.set_yscale("log")
    ax_cmp.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_cmp.legend(fontsize=9)

    ax_time.set_title(f"Медианное время поиска ({title_label})")
    ax_time.set_xlabel("Длина шаблона |P|")
    ax_time.set_ylabel("Время, с")
    ax_time.set_xticks(x_positions, [str(m) for m in lengths])
    ax_time.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_time.legend(fontsize=9)

    fig.tight_layout()
    out_path = out_dir / f"lab07_{slug}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_generated_check(algorithms: list[tuple[str, object]], data_dir: Path) -> None:
    """Дополнительная сверка и замер на полных файлах data/generated/ по варианту."""
    patterns_file = data_dir / "patterns.txt"
    if not patterns_file.is_file():
        return
    texts_cache: dict[str, str] = {}
    print("\n--- Сгенерированные данные (data/generated, |T| ≈ 1 000 000) ---")
    for line in patterns_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fname, pattern = line.split("\t", 1)
        if fname not in texts_cache:
            texts_cache[fname] = (data_dir / fname).read_text(encoding="utf-8").rstrip("\n")
        text = texts_cache[fname]
        expected = reference_occurrences(text, pattern)
        print(f"\nФайл: {fname}, |T| = {len(text)}, |P| = {len(pattern)}, шаблон = {pattern!r}")
        for name, search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, f"{name}: несовпадение на {fname}, pattern={pattern!r}"
            t = bench(search, text, pattern)
            print(f"  {name:<12} вхождений = {len(occ):>5}  "
                  f"сравнений = {comparisons:>10}  t = {t:.6f} c")


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    repo_root = Path(__file__).resolve().parents[2]
    graphs_dir = repo_root / "graphs"

    texts = {
        "малый алфавит (ab)": ("small_alphabet", make_small_alphabet_text(rng, TEXT_SIZE)),
        "естественно-подобный": ("natural", make_natural_text(rng, TEXT_SIZE)),
    }
    algorithms = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("Бойер–Мур", boyer_moore_search),
    ]

    for text_name, (slug, text) in texts.items():
        records: dict[str, tuple[list[int], list[float]]] = {
            name: ([], []) for name, _ in algorithms
        }
        for m in PATTERN_LENGTHS:
            # шаблон берём из самого текста (вхождение гарантировано)
            # и дополнительно вставляем ещё несколько копий
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            expected = reference_occurrences(sample, pattern)
            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                assert occurrences == expected, f"{name}: ошибка сверки при |P|={m}"
                t = bench(search, sample, pattern)
                records[name][0].append(comparisons)
                records[name][1].append(t)
                print(f"  {name:<12} вхождений = {len(occurrences):>5}  "
                      f"сравнений = {comparisons:>10}  t = {t:.6f} c")
        out_path = plot_text_results(text_name, slug, PATTERN_LENGTHS, records, graphs_dir)
        print(f"График сохранён: {out_path}")

    # Вырожденный случай (худший для наивного поиска): text="a"*50_000, pattern="a"*(m-1)+"b"
    worst_text = "a" * 50_000
    worst_records: dict[str, tuple[list[int], list[float]]] = {
        name: ([], []) for name, _ in algorithms
    }
    print("\n--- Вырожденный случай: T = 'a'*50000, P = 'a'*(m-1) + 'b' ---")
    for m in PATTERN_LENGTHS:
        pattern = "a" * (m - 1) + "b"
        print(f"\nТекст: вырожденный (a^n), |T| = {len(worst_text)}, |P| = {m}")
        for name, search in algorithms:
            occurrences, comparisons = search(worst_text, pattern)
            assert occurrences == []
            t = bench(search, worst_text, pattern)
            worst_records[name][0].append(comparisons)
            worst_records[name][1].append(t)
            print(f"  {name:<12} вхождений = {len(occurrences):>5}  "
                  f"сравнений = {comparisons:>10}  t = {t:.6f} c")
    worst_path = plot_text_results(
        "вырожденный случай a*50000", "worst_case", PATTERN_LENGTHS, worst_records,
        graphs_dir, log_y_cmp=True,
    )
    print(f"График сохранён: {worst_path}")

    run_generated_check(algorithms, repo_root / "data" / "generated")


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