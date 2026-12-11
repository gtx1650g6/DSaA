#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 3. Обнаружение аномалий в журналах событий ОС (кейс ГК «Астра»).

Детектор аномалий в журнале событий ОС:
  1. Частотный анализ пар (process, event_type) на собственной хеш-таблице
     с цепочечным хешированием (FNV-1a + динамическое рехеширование).
  2. Поиск всплесковых аномалий скользящим окном шириной 10 с методом
     двух указателей за один проход O(n).
  3. Поиск сигнатурных аномалий в поле details алгоритмом Бойера–Мура
     (эвристики плохого символа и хорошего суффикса, из ЛР 7).
  4. Профилирование этапов, построение графиков и количественная
     верификация (precision / recall) по файлу-ответу генератора.

Журнал и файл-ответ своего варианта:
    python scripts/generate_data.py --variant 5 --only logs

Запуск:
    python Cases/attachments/dz03-log-anomalies-starter.py --variant 5 \
        --log data/generated/logs_events.csv \
        --answers data/generated/logs_answers.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Запись журнала: (timestamp, process, event_type, details)
Record = tuple[float, str, str, str]

WINDOW = 10.0  # ширина скользящего окна, секунд (фиксирована КИМ-03)

# Параметры детектора по умолчанию для журнала ГК «Астра» (generate_data.py):
# В нормальном потоке шаг времени dt ∈ {1, 2, 3} с, поэтому в любом окне [t; t + 10)
# суммарно не более 10 нормальных событий всех типов. Порог 15 гарантированно
# отсекает фоновый шум при обнаружении всплесков (~60 событий за 10 с).
DEFAULT_BURST_TYPES: tuple[str, ...] = ("login", "net_conn", "exec")
DEFAULT_BURST_THRESHOLD: int = 15
DEFAULT_SIGNATURES: tuple[str, ...] = (
    "wget http://",
    "chmod +x",
    "/tmp/.cache.bin",
    "/etc/shadow",
    "sudo-misconfig",
    "/etc/cron.d/backdoor",
)

# ---------------------------------------------------------------------------
# 1. Хеш-таблица с цепочечным хешированием (собственная, из ЛР 8)
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица «ключ → значение» с цепочками (собственная, из ЛР 8).

    Хеш-функция — 64-битный FNV-1a с поддержкой строк, кортежей и целых чисел;
    при превышении коэффициента заполнения alpha > 0.75 выполняется удвоение
    таблицы и полное рехеширование.

    Инварианты (проверяются в self_check): каждый ключ лежит в цепочке
    своего бакета; число элементов равно сумме длин цепочек; дубликатов нет.
    """

    MAX_LOAD_FACTOR = 0.75

    def __init__(self, capacity: int = 8) -> None:
        if capacity < 1:
            raise ValueError("capacity должна быть >= 1")
        self.capacity = capacity
        self.size = 0
        self.buckets: list[list[tuple[object, object]]] = [[] for _ in range(capacity)]
        self.rehash_count = 0

    @staticmethod
    def _hash_value(key: object) -> int:
        """Собственная детерминированная хеш-функция (FNV-1a 64-bit).

        Сложность: O(|key|), где |key| — длина строки или суммарная длина
        элементов кортежа; для ключей ограниченной длины — O(1).
        """
        if isinstance(key, str):
            h = 14695981039346656037
            for ch in key:
                h = ((h ^ ord(ch)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            return h
        if isinstance(key, tuple):
            h = 14695981039346656037
            for item in key:
                h = ((h ^ HashTable._hash_value(item)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
                h = ((h ^ 0x9E3779B97F4A7C15) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            return h
        if isinstance(key, int):
            x = (key & 0xFFFFFFFFFFFFFFFF) ^ 0x9E3779B97F4A7C15
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
        return HashTable._hash_value(repr(key))

    def _index(self, key: object) -> int:
        """Индекс бакета для ключа (ключи — кортежи строк).

        Сложность: O(|key|); для ключей ограниченной длины — O(1).
        """
        return self._hash_value(key) % self.capacity

    def _rehash(self, new_capacity: int) -> None:
        """Перестроение таблицы с новой ёмкостью за O(capacity + size)."""
        old_buckets = self.buckets
        self.capacity = new_capacity
        self.buckets = [[] for _ in range(new_capacity)]
        self.rehash_count += 1
        for bucket in old_buckets:
            for k, v in bucket:
                self.buckets[self._index(k)].append((k, v))

    def put(self, key: object, value: object) -> None:
        """Вставка или обновление; при переполнении (alpha > 0.75) — рехеширование.

        Амортизированная сложность: O(1) при равномерном хешировании
        (удвоение capacity даёт геометрическую сумму стоимостей рехеширования
        8 + 16 + ... + m < 2m, что составляет O(1) на одну вставку);
        в худшем случае (все ключи в одном бакете) — O(U), где U — число
        уникальных ключей.
        """
        idx = self._index(key)
        bucket = self.buckets[idx]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return

        if (self.size + 1) > self.capacity * self.MAX_LOAD_FACTOR:
            self._rehash(self.capacity * 2)
            idx = self._index(key)
            bucket = self.buckets[idx]

        bucket.append((key, value))
        self.size += 1

    def get(self, key: object, default: object = None) -> object:
        """Значение по ключу либо default.

        Ожидаемая сложность: O(1 + alpha) = O(1) при alpha <= 0.75;
        в худшем случае — O(U).
        """
        bucket = self.buckets[self._index(key)]
        for k, v in bucket:
            if k == key:
                return v
        return default

    def items(self) -> list[tuple[object, object]]:
        """Все пары (ключ, значение) — для сверки с эталоном (dict/Counter).

        Сложность: O(capacity + size).
        """
        result: list[tuple[object, object]] = []
        for bucket in self.buckets:
            result.extend(bucket)
        return result

    def check_invariants(self) -> None:
        """Проверка структурных инвариантов хеш-таблицы."""
        total = 0
        for idx, bucket in enumerate(self.buckets):
            seen: set[object] = set()
            for k, _v in bucket:
                assert self._index(k) == idx, f"Ключ {k!r} не в своём бакете {idx}"
                assert k not in seen, f"Дубликат ключа {k!r} в бакете {idx}"
                seen.add(k)
            total += len(bucket)
        assert total == self.size, f"size={self.size}, но сумма длин цепочек={total}"
        if self.size > 0:
            assert self.size <= self.capacity * self.MAX_LOAD_FACTOR + 1e-9


# ---------------------------------------------------------------------------
# 2. Этапы детектора аномалий
# ---------------------------------------------------------------------------


def parse_log(path: str) -> list[Record]:
    """Чтение журнала CSV «timestamp;process;event_type;details».

    Поддерживает как числовые метки времени (секунды float), так и ISO-8601
    (формат generate_data.py: «2026-03-01T08:00:03», переводится в секунды
    от начала журнала). Строка заголовка «timestamp;...» пропускается.
    Возвращает список записей (float, str, str, str) в порядке файла.
    Сложность: O(n) по времени и O(n) по памяти.
    """
    records: list[Record] = []
    base_epoch: float | None = None
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            parts = line.split(";", 3)
            if len(parts) != 4:
                continue
            ts_str, proc, etype, details = parts
            if line_no == 0 and ts_str.strip().lower() == "timestamp":
                continue
            try:
                ts = float(ts_str)
            except ValueError:
                epoch = datetime.fromisoformat(ts_str).timestamp()
                if base_epoch is None:
                    base_epoch = epoch
                ts = epoch - base_epoch
            records.append((ts, proc, etype, details))
    return records


def event_frequencies(records: list[Record]) -> HashTable:
    """Частоты типов событий по процессам: ключ (process, event_type) → счётчик.

    Реализуется ТОЛЬКО на собственной HashTable (не dict/Counter).
    Сложность подсчёта по журналу из n записей: O(n) амортизированно
    (n пар операций get + put по O(1)), доп. память — O(U), где U — число
    уникальных пар (process, event_type).
    """
    ht = HashTable()
    for _t, proc, etype, _details in records:
        key = (proc, etype)
        prev = ht.get(key, 0)
        ht.put(key, int(prev) + 1)  # type: ignore[arg-type]
    return ht


def burst_windows(records: list[Record], event_type: str,
                  window: float, threshold: int) -> list[tuple[float, float, int]]:
    """Всплесковые аномалии: окна [t; t + window), где событий заданного типа
    больше threshold.

    Контракт (ему же следует наивный эталон _naive_burst_windows): левой
    границей окна поочерёдно берётся каждое событие типа event_type; если
    число таких событий в окне превышает threshold, в результат добавляется
    (t_начала, t_конца, счётчик). Журнал упорядочен по времени.

    Реализовано за ОДИН проход методом двух указателей (с корректной
    обработкой одинаковых временных меток t через указатель start).
    Сложность: O(n) по времени (фильтрация O(n) + проход двух указателей
    O(k), где k <= n — число событий нужного типа; каждый указатель
    монотонно сдвигается не более k раз), O(k) доп. памяти.
    """
    times = [t for (t, _p, e, _d) in records if e == event_type]
    k = len(times)
    result: list[tuple[float, float, int]] = []
    right = 0
    start = 0
    for left in range(k):
        t0 = times[left]
        if left > 0 and t0 != times[left - 1]:
            start = left
        limit = t0 + window
        while right < k and times[right] < limit:
            right += 1
        cnt = right - start
        if cnt > threshold:
            result.append((t0, limit, cnt))
    return result


def burst_line_indices(records: list[Record], event_type: str,
                       window: float, threshold: int) -> tuple[list[tuple[float, float, int]], set[int]]:
    """Поиск всплесковых окон + множество 0-based номеров строк журнала,
    принадлежащих хотя бы одному аномальному окну (для верификации).

    Выполняется методом двух указателей за O(n).
    """
    indexed = [(idx, t) for idx, (t, _p, e, _d) in enumerate(records) if e == event_type]
    k = len(indexed)
    windows: list[tuple[float, float, int]] = []
    # Интервалы позиций в indexed, попавших в аномальные окна, объединяются за O(k)
    flagged_ranges: list[tuple[int, int]] = []
    right = 0
    start = 0
    for left in range(k):
        t0 = indexed[left][1]
        if left > 0 and t0 != indexed[left - 1][1]:
            start = left
        limit = t0 + window
        while right < k and indexed[right][1] < limit:
            right += 1
        cnt = right - start
        if cnt > threshold:
            windows.append((t0, limit, cnt))
            if flagged_ranges and start <= flagged_ranges[-1][1]:
                prev_l, prev_r = flagged_ranges[-1]
                flagged_ranges[-1] = (prev_l, max(prev_r, right))
            else:
                flagged_ranges.append((start, right))

    lines: set[int] = set()
    for lo, hi in flagged_ranges:
        for pos in range(lo, hi):
            lines.add(indexed[pos][0])
    return windows, lines


# --- Алгоритм Бойера–Мура (из ЛР 7: плохой символ + хороший суффикс) ---


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: индекс последнего вхождения каждого символа."""
    return {ch: idx for idx, ch in enumerate(pattern)}


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица сдвигов по эвристике хорошего суффикса (из ЛР 7).

    shift[j + 1] — безопасный сдвиг при несовпадении в позиции j шаблона;
    shift[0] — сдвиг после полного совпадения (сохраняет перекрытия).
    Сложность построения: O(m) по времени и памяти.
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


@lru_cache(maxsize=128)
def _boyer_moore_tables(pattern: str) -> tuple[dict[str, int], list[int]]:
    """Предвычисление таблиц сдвигов Бойера–Мура один раз на уникальную сигнатуру."""
    return bad_char_table(pattern), good_suffix_table(pattern)


def find_all(text: str, pattern: str) -> list[int]:
    """Все вхождения pattern в text, включая перекрывающиеся.

    Реализован алгоритм Бойера–Мура из ЛР 7 (эвристика плохого символа +
    эвристика хорошего суффикса).
    Обоснование выбора: поле details содержит ASCII-текст с большим алфавитом
    (|Sigma| ~ 60–70 символов), а сигнатуры имеют длину m = 8..20 символов без
    выраженной периодичности; сравнение справа налево позволяет пропускать до m
    символов за шаг.
    Ожидаемая сложность: O(n / m) в среднем (сублинейно по длине текста),
    O(n + m) при отсутствии вхождений в худшем случае, O(n * m) только при
    массовых перекрывающихся совпадениях (например, «aa» в «aaaa...»);
    доп. память — O(|Sigma_P| + m).
    """
    m = len(pattern)
    n = len(text)
    if m == 0 or m > n:
        return []

    bad_char, good_suffix = _boyer_moore_tables(pattern)
    occurrences: list[int] = []
    s = 0
    while s <= n - m:
        j = m - 1
        while j >= 0 and pattern[j] == text[s + j]:
            j -= 1
        if j < 0:
            occurrences.append(s)
            s += good_suffix[0]
        else:
            bc_shift = j - bad_char.get(text[s + j], -1)
            gs_shift = good_suffix[j + 1]
            s += max(1, bc_shift, gs_shift)
    return occurrences


def find_signatures(records: list[Record],
                    signatures: list[str] | tuple[str, ...]) -> list[tuple[int, str, int]]:
    """Сигнатурные аномалии: вхождения сигнатур в поле details.

    Возвращает список (номер строки журнала с нуля, сигнатура, позиция
    вхождения в details), в порядке просмотра журнала. Использует find_all.
    Ожидаемая сложность: O(sum(m_j) + s * L / m_avg), где L — суммарная длина
    полей details в n строках журнала (L = Theta(n)), s — число сигнатур.
    """
    matches: list[tuple[int, str, int]] = []
    for idx, (_t, _p, _e, details) in enumerate(records):
        for sig in signatures:
            for pos in find_all(details, sig):
                matches.append((idx, sig, pos))
    return matches


def load_answer_positions(path: str) -> set[int]:
    """Чтение файла-ответа генератора: номера строк журнала с внедрёнными
    аномалиями (для итоговой верификации детектора, не для разработки!).

    Поддерживает формат logs_answers.json (generate_data.py) и текстовый/CSV
    список целых номеров строк.
    """
    raw = Path(path).read_text(encoding="utf-8").strip()
    if not raw:
        return set()
    if raw.startswith("{") or raw.startswith("["):
        data = json.loads(raw)
        positions: set[int] = set()
        if isinstance(data, dict):
            for b in data.get("bursts", []):
                positions.update(range(int(b["start_index"]), int(b["end_index"]) + 1))
            for s in data.get("signatures", []):
                positions.update(int(i) for i in s.get("indices", []))
        elif isinstance(data, list):
            positions.update(int(x) for x in data)
        return positions

    positions = set()
    for line in raw.splitlines():
        token = line.strip().split(";")[0].split(",")[0].strip()
        if token.isdigit():
            positions.add(int(token))
    return positions


def load_answers_detailed(path: str) -> dict:
    """Чтение структурированного файла-ответа JSON для детального разбора ошибок."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    if raw.startswith("{"):
        return json.loads(raw)
    return {}


def detector_metrics(found_lines: set[int],
                     answer_lines: set[int]) -> tuple[float, float]:
    """Точность и полнота детектора по файлу-ответу.

    precision = TP / (TP + FP), recall = TP / (TP + FN); при пустом
    множестве found_lines точность считается равной 0.0 (аналогично
    полнота при пустом answer_lines). Возвращает (precision, recall).
    """
    tp = len(found_lines & answer_lines)
    precision = tp / len(found_lines) if found_lines else 0.0
    recall = tp / len(answer_lines) if answer_lines else 0.0
    return precision, recall


# ---------------------------------------------------------------------------
# 3. Наивные эталоны для сверки (шаг 3 методики верификации)
# ---------------------------------------------------------------------------


def _naive_substring_positions(text: str, pattern: str) -> list[int]:
    """Эталон для поиска сигнатур: все вхождения через str.find (с перекрытиями)."""
    if not pattern:
        return []
    positions: list[int] = []
    start = 0
    while True:
        i = text.find(pattern, start)
        if i == -1:
            return positions
        positions.append(i)
        start = i + 1


def _naive_burst_windows(records: list[Record], event_type: str,
                         window: float, threshold: int) -> list[tuple[float, float, int]]:
    """Наивный эталон окон: двойной цикл O(k²) — только для сверки на малых данных."""
    times = [t for (t, _p, e, _d) in records if e == event_type]
    result: list[tuple[float, float, int]] = []
    for t0 in times:
        cnt = sum(1 for t in times if t0 <= t < t0 + window)
        if cnt > threshold:
            result.append((t0, t0 + window, cnt))
    return result


# ---------------------------------------------------------------------------
# 4. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- хеш-таблица: граничные случаи, инварианты, рехеширование, сверка с dict ---
    ht = HashTable()
    assert ht.get(("sshd", "AUTH_FAIL")) is None      # отсутствующий ключ
    assert ht.get(("sshd", "AUTH_FAIL"), -1) == -1    # явный default
    ht.put(("sshd", "AUTH_FAIL"), 1)
    ht.put(("sshd", "AUTH_FAIL"), 2)                  # обновление, а не дубль
    assert ht.get(("sshd", "AUTH_FAIL")) == 2
    assert len(ht.items()) == 1
    ht.check_invariants()

    rng = random.Random(0)
    reference: dict = {}
    ht2 = HashTable()
    for _ in range(500):                              # сверка с эталоном dict + рехеширование
        key = (f"proc{rng.randint(0, 9)}", f"ev{rng.randint(0, 4)}")
        value = rng.randint(0, 100)
        reference[key] = value
        ht2.put(key, value)
    ht2.check_invariants()
    assert ht2.rehash_count >= 1
    assert sorted(ht2.items()) == sorted(reference.items())
    for k, v in reference.items():
        assert ht2.get(k) == v

    # --- частоты: пустой журнал и сверка с collections.Counter ---
    assert event_frequencies([]).items() == []
    demo: list[Record] = [
        (0.0, "init", "START", "boot sequence"),
        (1.5, "sshd", "AUTH_FAIL", "invalid password for root"),
        (2.0, "sshd", "AUTH_FAIL", "invalid password for admin"),
        (3.2, "cron", "EXEC", "job=backup"),
    ]
    ref = Counter((p, e) for (_t, p, e, _d) in demo)
    ht_demo = event_frequencies(demo)
    ht_demo.check_invariants()
    assert sorted(ht_demo.items()) == sorted(ref.items())

    # --- скользящее окно: граничные случаи, дубликаты timestamp, сверка с эталоном ---
    assert burst_windows([], "AUTH_FAIL", WINDOW, 3) == []
    burst = [(float(i), "sshd", "AUTH_FAIL", "x") for i in range(6)]          # всплеск
    quiet = [(100.0 + 20.0 * i, "sshd", "AUTH_FAIL", "x") for i in range(4)]  # редкие
    events = burst + quiet
    assert burst_windows(events, "AUTH_FAIL", WINDOW, 4) == \
        _naive_burst_windows(events, "AUTH_FAIL", WINDOW, 4)
    assert burst_windows(quiet, "AUTH_FAIL", WINDOW, 1) == []                 # не всплеск

    # Одинаковые временные метки и полуинтервал [t0; t0 + window)
    dup_events: list[Record] = [
        (10.0, "sshd", "login", "a"),
        (10.0, "sshd", "login", "b"),
        (10.0, "sshd", "login", "c"),
        (15.0, "sshd", "login", "d"),
        (20.0, "sshd", "login", "e"),  # ровно t0 + 10.0 — не входит в [10; 20)
        (20.0, "sshd", "login", "f"),
    ]
    for thr in (0, 1, 2, 3, 4):
        assert burst_windows(dup_events, "login", WINDOW, thr) == \
            _naive_burst_windows(dup_events, "login", WINDOW, thr)

    # Случайные серии со сверкой с наивным O(k^2) эталоном
    for trial in range(20):
        t_cur = 0.0
        rand_recs: list[Record] = []
        for _ in range(80):
            t_cur += rng.choice([0.0, 0.0, 1.0, 2.0, 5.0])
            rand_recs.append((t_cur, "p", rng.choice(["login", "exec"]), "d"))
        assert burst_windows(rand_recs, "login", WINDOW, 3) == \
            _naive_burst_windows(rand_recs, "login", WINDOW, 3)

    # --- поиск сигнатур: перекрытия, пустой шаблон, Юникод, сверка с str.find ---
    text = "abababa segfault at 0xdead segfault"
    for pattern in ("aba", "segfault", "нет такой строки", "a", "", "x" * 100):
        assert find_all(text, pattern) == _naive_substring_positions(text, pattern)
    assert find_all("aaaaaa", "aa") == [0, 1, 2, 3, 4]
    assert find_all("кабан и банан", "ан") == _naive_substring_positions("кабан и банан", "ан")
    rec: list[Record] = [(0.0, "kernel", "MSG", text)]
    assert [(0, "segfault", 8), (0, "segfault", 27)] == find_signatures(rec, ["segfault"])

    # --- метрики детектора: типовой случай, полное совпадение и пустые множества ---
    precision, recall = detector_metrics({1, 2, 3}, {2, 3, 4})
    assert abs(precision - 2 / 3) < 1e-9 and abs(recall - 2 / 3) < 1e-9
    assert detector_metrics(set(), {1}) == (0.0, 0.0)  # детектор ничего не нашёл
    assert detector_metrics({1}, set()) == (0.0, 0.0)  # пустой эталон
    assert detector_metrics({1, 2}, {1, 2}) == (1.0, 1.0)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 5. Бенчмарк этапов детектора и графики (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

REPEATS = 5


def bench(fn, *args) -> float:
    """Медиана времени выполнения fn(*args) по REPEATS запускам, с прогревом."""
    fn(*args)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Угловой коэффициент линейной регрессии в осях (log10 n, log10 t)."""
    xs = [math.log10(n) for n, t in points if n > 0 and t > 0]
    ys = [math.log10(t) for n, t in points if n > 0 and t > 0]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _burst_all_types(records: list[Record],
                     event_types: tuple[str, ...],
                     window: float,
                     threshold: int) -> dict[str, list[tuple[float, float, int]]]:
    """Запуск скользящего окна для всех контролируемых типов событий."""
    return {et: burst_windows(records, et, window, threshold) for et in event_types}


def run_benchmarks(records: list[Record],
                   event_types: tuple[str, ...] = DEFAULT_BURST_TYPES,
                   threshold: int = DEFAULT_BURST_THRESHOLD,
                   signatures: tuple[str, ...] = DEFAULT_SIGNATURES) -> list[dict[str, float | int]]:
    """Замеры этапов детектора на префиксах журнала разного размера."""
    sizes = [n for n in (1_000, 3_000, 10_000, 30_000, 100_000) if n <= len(records)]
    rows: list[dict[str, float | int]] = []
    print("\n=== Профилирование этапов детектора (медиана по 5 запускам, с прогревом) ===")
    print(f"{'n':>8} {'частоты, с':>12} {'окно 10с, с':>13} {'сигнатуры, с':>14} {'итого, с':>11}")
    for n in sizes:
        prefix = records[:n]
        t_freq = bench(event_frequencies, prefix)
        t_win = bench(_burst_all_types, prefix, event_types, WINDOW, threshold)
        t_sig = bench(find_signatures, prefix, signatures)
        t_tot = t_freq + t_win + t_sig
        print(f"{n:>8} {t_freq:>12.6f} {t_win:>13.6f} {t_sig:>14.6f} {t_tot:>11.6f}")
        rows.append({
            "n": n,
            "t_freq": t_freq,
            "t_win": t_win,
            "t_sig": t_sig,
            "t_total": t_tot,
        })

    if len(rows) >= 2:
        s_freq = log_log_slope([(int(r["n"]), float(r["t_freq"])) for r in rows])
        s_win = log_log_slope([(int(r["n"]), float(r["t_win"])) for r in rows])
        s_sig = log_log_slope([(int(r["n"]), float(r["t_sig"])) for r in rows])
        s_tot = log_log_slope([(int(r["n"]), float(r["t_total"])) for r in rows])
        print(f"\nНаклоны в log-log: частоты ≈ {s_freq:.3f}, окно ≈ {s_win:.3f}, "
              f"сигнатуры ≈ {s_sig:.3f}, итого ≈ {s_tot:.3f}")
    return rows


def run_window_vs_naive_benchmark(records: list[Record],
                                  event_type: str = "exec",
                                  threshold: int = DEFAULT_BURST_THRESHOLD) -> list[dict[str, float | int]]:
    """Сравнение скользящего окна O(n) с наивным пересчётом O(k²) на малых префиксах."""
    sizes = [n for n in (500, 1_000, 2_000, 4_000, 8_000) if n <= len(records)]
    rows: list[dict[str, float | int]] = []
    print(f"\n=== Сравнение скользящего окна O(n) и наивного O(k²) (event_type='{event_type}') ===")
    print(f"{'n':>7} {'k':>6} {'два указ., с':>14} {'наивный, с':>12} {'ускорение':>11}")
    for n in sizes:
        prefix = records[:n]
        k = sum(1 for _t, _p, e, _d in prefix if e == event_type)
        t_fast = bench(burst_windows, prefix, event_type, WINDOW, threshold)
        t_naive = bench(_naive_burst_windows, prefix, event_type, WINDOW, threshold)
        speedup = t_naive / t_fast if t_fast > 0 else 0.0
        print(f"{n:>7} {k:>6} {t_fast:>14.6f} {t_naive:>12.6f} {speedup:>10.1f}x")
        rows.append({"n": n, "k": k, "t_fast": t_fast, "t_naive": t_naive, "speedup": speedup})

    if len(rows) >= 2:
        s_fast = log_log_slope([(int(r["n"]), float(r["t_fast"])) for r in rows])
        s_naive = log_log_slope([(int(r["n"]), float(r["t_naive"])) for r in rows])
        print(f"Наклоны в log-log: два указателя ≈ {s_fast:.3f}, наивный ≈ {s_naive:.3f}")
    return rows


def merge_burst_intervals(windows: list[tuple[float, float, int]]) -> list[tuple[float, float, int, int]]:
    """Слияние перекрывающихся аномальных окон в компактные эпизоды всплесков.

    Возвращает список (t_first_start, t_last_end, max_count, num_windows).
    """
    if not windows:
        return []
    episodes: list[tuple[float, float, int, int]] = []
    cur_start, cur_end, cur_max = windows[0]
    cur_cnt = 1
    for t0, t1, cnt in windows[1:]:
        if t0 <= cur_end:
            cur_end = max(cur_end, t1)
            cur_max = max(cur_max, cnt)
            cur_cnt += 1
        else:
            episodes.append((cur_start, cur_end, cur_max, cur_cnt))
            cur_start, cur_end, cur_max, cur_cnt = t0, t1, cnt, 1
    episodes.append((cur_start, cur_end, cur_max, cur_cnt))
    return episodes


def plot_results(stage_rows: list[dict[str, float | int]],
                 win_cmp_rows: list[dict[str, float | int]],
                 records: list[Record],
                 freq_table: HashTable,
                 burst_episodes: dict[str, list[tuple[float, float, int, int]]],
                 sig_matches: list[tuple[int, str, int]],
                 threshold: int,
                 out_dir: Path) -> list[Path]:
    """Построение и сохранение 3 графиков для отчёта ДЗ-3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Время этапов детектора от размера журнала (линейный + log-log)
    ns = [int(r["n"]) for r in stage_rows]
    t_freq = [float(r["t_freq"]) for r in stage_rows]
    t_win = [float(r["t_win"]) for r in stage_rows]
    t_sig = [float(r["t_sig"]) for r in stage_rows]
    t_tot = [float(r["t_total"]) for r in stage_rows]

    s_freq = log_log_slope(list(zip(ns, t_freq)))
    s_win = log_log_slope(list(zip(ns, t_win)))
    s_sig = log_log_slope(list(zip(ns, t_sig)))
    s_tot = log_log_slope(list(zip(ns, t_tot)))

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(13.0, 4.9))
    series = [
        (t_tot, "D", "black", f"весь детектор (наклон ≈ {s_tot:.2f})"),
        (t_sig, "s", "tab:red", f"поиск сигнатур BM (наклон ≈ {s_sig:.2f})"),
        (t_freq, "o", "tab:blue", f"частоты HashTable (наклон ≈ {s_freq:.2f})"),
        (t_win, "^", "tab:green", f"скользящее окно 10 с (наклон ≈ {s_win:.2f})"),
    ]
    for vals, marker, color, label in series:
        ax_lin.plot(ns, vals, marker=marker, color=color, label=label)
        ax_log.plot(ns, vals, marker=marker, color=color, label=label)

    # Опорная линия O(n) в log-log
    n0 = ns[0]
    ax_log.plot(ns, [t_tot[0] * (n / n0) for n in ns],
                linestyle="--", color="gray", alpha=0.8, label="эталон O(n) (наклон 1.00)")

    ax_lin.set_title("Время работы этапов (линейная шкала)")
    ax_lin.set_xlabel("число записей журнала n")
    ax_lin.set_ylabel("медиана времени, с")
    ax_lin.grid(True, linewidth=0.3)
    ax_lin.legend(fontsize=8)

    ax_log.set_xscale("log")
    ax_log.set_yscale("log")
    ax_log.set_xticks(ns)
    ax_log.set_xticklabels([f"{n:,}".replace(",", " ") for n in ns], fontsize=8)
    ax_log.minorticks_off()
    ax_log.set_title("Масштабирование этапов (log-log)")
    ax_log.set_xlabel("число записей журнала n")
    ax_log.set_ylabel("медиана времени, с")
    ax_log.grid(True, which="both", linewidth=0.3)
    ax_log.legend(fontsize=8)

    fig.suptitle("КИМ-03 (ДЗ-3): профилирование этапов детектора аномалий", fontsize=12)
    fig.tight_layout()
    p1 = out_dir / "dz03_stage_benchmarks.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Сравнение скользящего окна O(n) vs наивного O(k²) + структура времени этапов
    fig, (ax_cmp, ax_share) = plt.subplots(1, 2, figsize=(13.0, 4.9))
    wn = [int(r["n"]) for r in win_cmp_rows]
    wf = [float(r["t_fast"]) for r in win_cmp_rows]
    wnv = [float(r["t_naive"]) for r in win_cmp_rows]
    sf = log_log_slope(list(zip(wn, wf)))
    snv = log_log_slope(list(zip(wn, wnv)))

    ax_cmp.plot(wn, wnv, marker="s", color="tab:red",
                label=f"наивный пересчёт O(k²) (наклон ≈ {snv:.2f})")
    ax_cmp.plot(wn, wf, marker="o", color="tab:green",
                label=f"два указателя O(n) (наклон ≈ {sf:.2f})")
    ax_cmp.plot(wn, [wnv[0] * (n / wn[0]) ** 2 for n in wn],
                linestyle="--", color="gray", alpha=0.7, label="эталон O(n²)")
    ax_cmp.plot(wn, [wf[0] * (n / wn[0]) for n in wn],
                linestyle=":", color="black", alpha=0.6, label="эталон O(n)")
    ax_cmp.set_xscale("log")
    ax_cmp.set_yscale("log")
    ax_cmp.set_xticks(wn)
    ax_cmp.set_xticklabels([str(n) for n in wn])
    ax_cmp.minorticks_off()
    ax_cmp.set_title("Скользящее окно: два указателя vs наивный (log-log)")
    ax_cmp.set_xlabel("число записей журнала n")
    ax_cmp.set_ylabel("медиана времени, с")
    ax_cmp.grid(True, which="both", linewidth=0.3)
    ax_cmp.legend(fontsize=8)

    # Доли времени этапов на максимальном размере
    last = stage_rows[-1]
    labels = ["Поиск сигнатур\n(Бойер–Мур, 6 сигн.)",
              "Частоты\n(HashTable)",
              "Скользящее окно\n(3 типа, 10 с)"]
    vals = [float(last["t_sig"]), float(last["t_freq"]), float(last["t_win"])]
    total_last = sum(vals)
    pcts = [100.0 * v / total_last for v in vals]
    colors = ["tab:red", "tab:blue", "tab:green"]
    bars = ax_share.bar(labels, pcts, color=colors, alpha=0.85, width=0.55)
    for bar, v, p in zip(bars, vals, pcts):
        ax_share.annotate(f"{p:.1f}%\n({v:.3f} с)",
                          (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          textcoords="offset points", xytext=(0, 5),
                          ha="center", fontsize=9)
    ax_share.set_ylim(0, max(pcts) * 1.25)
    ax_share.set_ylabel("доля времени работы, %")
    ax_share.set_title(f"Распределение времени этапов при n = {int(last['n']):,}".replace(",", " "))
    ax_share.grid(True, axis="y", linewidth=0.3)

    fig.suptitle("КИМ-03 (ДЗ-3): эффективность двух указателей и профиль детектора", fontsize=12)
    fig.tight_layout()
    p2 = out_dir / "dz03_window_and_profile.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Временная шкала аномалий (всплески + сигнатуры) и тепловая карта частот
    fig, (ax_tl, ax_hm) = plt.subplots(1, 2, figsize=(13.5, 5.0),
                                       gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Считаем число событий в непересекающихся 10-секундных бинах (в часах от начала)
    bin_size = WINDOW
    max_t = records[-1][0] if records else 1.0
    n_bins = int(max_t // bin_size) + 1
    type_colors = {"login": "tab:blue", "net_conn": "tab:orange", "exec": "tab:green"}

    # Для наглядности агрегируем по 60-бинным чанкам (берём максимум 10-с окна в чанке)
    chunk = max(1, n_bins // 400)
    for etype, col in type_colors.items():
        counts = [0] * n_bins
        for t, _p, e, _d in records:
            if e == etype:
                counts[int(t // bin_size)] += 1
        xs_h = []
        ys_max = []
        for b in range(0, n_bins, chunk):
            slice_c = counts[b:b + chunk]
            xs_h.append((b + len(slice_c) / 2) * bin_size / 3600.0)
            ys_max.append(max(slice_c))
        ax_tl.plot(xs_h, ys_max, color=col, linewidth=1.0, alpha=0.85, label=f"макс. {etype} / 10 с")

    ax_tl.axhline(threshold, color="tab:red", linestyle="--", linewidth=1.2,
                  label=f"порог всплеска ({threshold})")

    # Маркеры найденных сигнатурных строк
    sig_line_ids = sorted({idx for idx, _s, _p in sig_matches})
    if sig_line_ids:
        sig_hours = [records[idx][0] / 3600.0 for idx in sig_line_ids]
        ax_tl.scatter(sig_hours, [threshold + 3] * len(sig_hours),
                      marker="v", color="purple", s=45, zorder=5,
                      label=f"сигнатуры ({len(sig_line_ids)} строк)")

    ax_tl.set_title("Временная шкала: пики событий в 10-с окнах и сигнатуры")
    ax_tl.set_xlabel("время от начала журнала, ч")
    ax_tl.set_ylabel("макс. число событий за 10 с")
    ax_tl.grid(True, linewidth=0.3)
    ax_tl.legend(fontsize=8, loc="upper right")

    # Тепловая карта частот (process × event_type) из собственной HashTable
    items = freq_table.items()
    procs = sorted({str(k[0]) for k, _v in items})  # type: ignore[index]
    etypes = sorted({str(k[1]) for k, _v in items})  # type: ignore[index]
    matrix = [[int(freq_table.get((p, e), 0)) for e in etypes] for p in procs]  # type: ignore[arg-type]

    im = ax_hm.imshow(matrix, aspect="auto", cmap="YlGnBu")
    ax_hm.set_xticks(range(len(etypes)))
    ax_hm.set_xticklabels(etypes, rotation=35, ha="right", fontsize=8)
    ax_hm.set_yticks(range(len(procs)))
    ax_hm.set_yticklabels(procs, fontsize=8)
    max_val = max(max(row) for row in matrix) if matrix else 1
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            txt_color = "white" if val > max_val * 0.55 else "black"
            ax_hm.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=7)
    ax_hm.set_title("Частоты (process × event_type) из HashTable")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    fig.suptitle("КИМ-03 (ДЗ-3): обнаруженные аномалии и распределение событий", fontsize=12)
    fig.tight_layout()
    p3 = out_dir / "dz03_anomalies_overview.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    print("\nГрафики сохранены:")
    for p in saved:
        print(f"  {p}")
    return saved


# ---------------------------------------------------------------------------
# 6. Полный прогон детектора и точка входа
# ---------------------------------------------------------------------------


def run_detector(records: list[Record],
                 event_types: tuple[str, ...] = DEFAULT_BURST_TYPES,
                 threshold: int = DEFAULT_BURST_THRESHOLD,
                 signatures: tuple[str, ...] = DEFAULT_SIGNATURES,
                 answers_path: str | None = None) -> tuple[HashTable, dict[str, list[tuple[float, float, int, int]]], list[tuple[int, str, int]]]:
    """Полный запуск всех трёх этапов детектора и итоговая верификация."""
    print(f"\n=== Запуск детектора на журнале ({len(records)} записей) ===")

    # Этап 1: частоты на собственной HashTable + сверка с Counter
    freq_ht = event_frequencies(records)
    freq_ht.check_invariants()
    ref_counter = Counter((p, e) for (_t, p, e, _d) in records)
    assert sorted(freq_ht.items()) == sorted(ref_counter.items()), \
        "Несовпадение частот HashTable с collections.Counter!"
    sorted_freqs = sorted(freq_ht.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))  # type: ignore[arg-type]
    print(f"Этап 1 (HashTable): уникальных пар (process, event_type) = {freq_ht.size}, "
          f"capacity = {freq_ht.capacity}, рехеширований = {freq_ht.rehash_count}; "
          f"сверка с Counter: OK")
    print("  Топ-5 пар (process, event_type):")
    for (proc, etype), cnt in sorted_freqs[:5]:  # type: ignore[misc]
        print(f"    ({proc}, {etype}): {cnt}")

    # Этап 2: всплесковые аномалии (скользящее окно 10 с)
    burst_lines_all: set[int] = set()
    burst_episodes: dict[str, list[tuple[float, float, int, int]]] = {}
    print(f"\nЭтап 2 (скользящее окно {WINDOW:.0f} с, порог > {threshold}):")
    for etype in event_types:
        windows, lines = burst_line_indices(records, etype, WINDOW, threshold)
        episodes = merge_burst_intervals(windows)
        burst_episodes[etype] = episodes
        burst_lines_all |= lines
        for ep_idx, (t0, t1, max_c, n_win) in enumerate(episodes, 1):
            print(f"  [{etype}] эпизод #{ep_idx}: t=[{t0:.1f}..{t1:.1f}] с, "
                  f"макс. в окне={max_c}, аномальных окон={n_win}")
    print(f"  Всего строк журнала во всплесковых окнах: {len(burst_lines_all)}")

    # Этап 3: поиск сигнатур (Бойер–Мур) + сверка с str.find
    sig_matches = find_signatures(records, signatures)
    sig_lines_all = {idx for idx, _s, _p in sig_matches}
    # Сверка с эталоном str.find по всем найденным строкам
    ref_sig_matches: list[tuple[int, str, int]] = []
    for idx, (_t, _p, _e, details) in enumerate(records):
        for sig in signatures:
            for pos in _naive_substring_positions(details, sig):
                ref_sig_matches.append((idx, sig, pos))
    assert sig_matches == ref_sig_matches, "Несовпадение Бойера–Мура с str.find!"
    print(f"\nЭтап 3 (сигнатуры, Бойер–Мур, {len(signatures)} шаблонов): "
          f"найдено вхождений = {len(sig_matches)} в {len(sig_lines_all)} строках; "
          f"сверка с str.find: OK")
    by_line: dict[int, list[str]] = {}
    for idx, sig, _pos in sig_matches:
        by_line.setdefault(idx, []).append(sig)
    for idx in sorted(by_line):
        t, proc, etype, details = records[idx]
        sigs_str = ", ".join(by_line[idx])
        print(f"  строка {idx} (t={t:.1f} с, {proc}/{etype}): [{sigs_str}] | {details}")

    found_lines = burst_lines_all | sig_lines_all
    print(f"\nИтого найдено аномальных строк: {len(found_lines)} "
          f"(всплески: {len(burst_lines_all)}, сигнатуры: {len(sig_lines_all)})")

    # Шаг 6: верификация по файлу-ответу (используется ТОЛЬКО здесь)
    if answers_path:
        answer_lines = load_answer_positions(answers_path)
        precision, recall = detector_metrics(found_lines, answer_lines)
        tp_set = found_lines & answer_lines
        fp_set = found_lines - answer_lines
        fn_set = answer_lines - found_lines
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        print("\n=== Верификация детектора по файлу-ответу ===")
        print(f"  Эталонных аномальных строк: {len(answer_lines)}")
        print(f"  Найдено детектором:         {len(found_lines)}")
        print(f"  TP = {len(tp_set)}, FP = {len(fp_set)}, FN = {len(fn_set)}")
        print(f"  Precision = {precision:.4f} ({precision * 100:.2f}%)")
        print(f"  Recall    = {recall:.4f} ({recall * 100:.2f}%)")
        print(f"  F1-score  = {f1:.4f} ({f1 * 100:.2f}%)")

        details_json = load_answers_detailed(answers_path)
        if details_json:
            ans_bursts: set[int] = set()
            for b in details_json.get("bursts", []):
                ans_bursts.update(range(int(b["start_index"]), int(b["end_index"]) + 1))
            ans_sigs: set[int] = set()
            for s in details_json.get("signatures", []):
                ans_sigs.update(int(i) for i in s.get("indices", []))
            bp, br = detector_metrics(burst_lines_all, ans_bursts)
            sp, sr = detector_metrics(sig_lines_all, ans_sigs)
            print(f"  По всплескам:  TP={len(burst_lines_all & ans_bursts)}, "
                  f"FP={len(burst_lines_all - ans_bursts)}, "
                  f"FN={len(ans_bursts - burst_lines_all)}, "
                  f"P={bp:.4f}, R={br:.4f}")
            print(f"  По сигнатурам: TP={len(sig_lines_all & ans_sigs)}, "
                  f"FP={len(sig_lines_all - ans_sigs)}, "
                  f"FN={len(ans_sigs - sig_lines_all)}, "
                  f"P={sp:.4f}, R={sr:.4f}")
            if fp_set:
                print(f"  Ложные срабатывания (FP, {len(fp_set)} строк): {sorted(fp_set)}")
                for idx in sorted(fp_set):
                    t, proc, etype, det = records[idx]
                    print(f"    FP строка {idx}: t={t:.1f} с, {proc}/{etype}, {det}")
            if fn_set:
                print(f"  Пропущенные аномалии (FN, {len(fn_set)} строк): {sorted(fn_set)}")

    return freq_ht, burst_episodes, sig_matches


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument("--log", help="путь к CSV-журналу (generate_data.py --only logs)")
    ap.add_argument("--answers", help="путь к файлу-ответу с позициями аномалий")
    ap.add_argument("--threshold", type=int, default=DEFAULT_BURST_THRESHOLD,
                    help=f"порог всплеска в окне 10 с (по умолчанию {DEFAULT_BURST_THRESHOLD})")
    ap.add_argument("--out", type=Path, default=repo_root / "graphs",
                    help="каталог для сохранения графиков")
    args = ap.parse_args()

    seed = 30 + args.variant  # единый seed варианта (docs/reproducibility.md)
    random.seed(seed)
    self_check()

    log_path = args.log
    answers_path = args.answers
    if not log_path:
        default_log = repo_root / "data" / "generated" / "logs_events.csv"
        if default_log.is_file():
            log_path = str(default_log)
            default_ans = repo_root / "data" / "generated" / "logs_answers.json"
            if not answers_path and default_ans.is_file():
                answers_path = str(default_ans)

    if log_path:
        records = parse_log(log_path)
        stage_rows = run_benchmarks(records, DEFAULT_BURST_TYPES, args.threshold, DEFAULT_SIGNATURES)
        win_cmp_rows = run_window_vs_naive_benchmark(records, "exec", args.threshold)
        freq_ht, burst_episodes, sig_matches = run_detector(
            records,
            DEFAULT_BURST_TYPES,
            args.threshold,
            DEFAULT_SIGNATURES,
            answers_path,
        )
        plot_results(
            stage_rows,
            win_cmp_rows,
            records,
            freq_ht,
            burst_episodes,
            sig_matches,
            args.threshold,
            args.out,
        )


if __name__ == "__main__":
    main()
