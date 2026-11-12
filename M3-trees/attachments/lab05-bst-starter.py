#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 5. Бинарное дерево поиска: обходы, вставка и удаление — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-05 и правилами использования генеративного ИИ
(docs/ai-verification.md). Класс BST понадобится повторно в ДЗ 2
(Cases/kim-02-bst-height-experiment.md) — держите его чистым и переносимым.

Запуск: python lab05-bst-starter.py --variant N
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
from collections import deque

# ---------------------------------------------------------------------------
# 1. Бинарное дерево поиска (реализуется вручную, без сторонних библиотек)
# ---------------------------------------------------------------------------


class Node:
    """Узел BST: ключ и ссылки на левое и правое поддеревья."""

    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        """Инициализация узла ключом key. Сложность: O(1) по времени и памяти."""
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


class BST:
    """Бинарное дерево поиска без дубликатов ключей.

    Инвариант: для каждого узла все ключи левого поддерева строго меньше key,
    все ключи правого — строго больше.
    Ожидаемая сложность базовых операций (insert, search, delete):
    O(h) по времени, где h — высота дерева (в среднем на случайных ключах
    h = O(log n), в худшем случае на упорядоченных ключах h = O(n)).
    """

    def __init__(self) -> None:
        """Инициализация пустого дерева. Сложность: O(1) по времени и памяти."""
        self.root: Node | None = None

    def insert(self, key: int) -> None:
        """Вставка ключа; повторная вставка существующего ключа игнорируется.

        Сложность: O(h) по времени (в среднем O(log n), в худшем O(n)),
        O(h) по памяти (стек рекурсивных вызовов).
        """
        self.root = self._insert(self.root, key)

    def _insert(self, node: Node | None, key: int) -> Node:
        """Рекурсивная вставка ключа в поддерево node.

        Сложность: O(h) по времени, O(h) по памяти (стек вызовов).
        """
        if node is None:
            return Node(key)
        if key == node.key:
            return node
        if key < node.key:
            node.left = self._insert(node.left, key)
        else:
            node.right = self._insert(node.right, key)
        return node

    def search(self, key: int) -> bool:
        """Возвращает True, если ключ есть в дереве.

        Сложность: O(h) по времени (в среднем O(log n), в худшем O(n)),
        O(1) по дополнительной памяти (итеративный спуск).
        """
        cur = self.root
        while cur is not None:
            if key == cur.key:
                return True
            if key < cur.key:
                cur = cur.left
            else:
                cur = cur.right
        return False

    def delete(self, key: int) -> None:
        """Удаление ключа. Обрабатывает три случая:

        1) лист — просто отцепить от родителя;
        2) один ребёнок — заменить узел его ребёнком;
        3) два ребёнка — заменить ключ преемником (минимум правого
           поддерева) и удалить преемника из правого поддерева.
        Отсутствующий ключ игнорируется.

        Сложность: O(h) по времени (в среднем O(log n), в худшем O(n)),
        O(h) по памяти (стек рекурсивных вызовов).
        """
        self.root = self._delete(self.root, key)

    def _delete(self, node: Node | None, key: int) -> Node | None:
        """Рекурсивное удаление ключа из поддерева node.

        Сложность: O(h) по времени, O(h) по памяти (стек вызовов).
        """
        if node is None:
            return None
        if key < node.key:
            node.left = self._delete(node.left, key)
        elif key > node.key:
            node.right = self._delete(node.right, key)
        else:
            # Случай 1 и случай 2
            if node.left is None:
                return node.right
            if node.right is None:
                return node.left
            # Случай 3
            succ = self._min_node(node.right)
            node.key = succ.key
            node.right = self._delete(node.right, succ.key)
        return node

    def _min_node(self, node: Node) -> Node:
        """Поиск узла с минимальным ключом в непустом поддереве node.

        Сложность: O(h) по времени, O(1) по дополнительной памяти.
        """
        cur = node
        while cur.left is not None:
            cur = cur.left
        return cur

    # -- Обходы --------------------------------------------------------------

    def in_order(self) -> list[int]:
        """Симметричный обход (лево — узел — право): рекурсивно.

        Для корректного BST возвращает строго возрастающую последовательность.
        Сложность: O(n) по времени, O(n) по памяти (список результата + O(h) стек).
        """
        out: list[int] = []
        self._in_order(self.root, out)
        return out

    def _in_order(self, node: Node | None, out: list[int]) -> None:
        """Рекурсивный симметричный обход поддерева node.

        Сложность: O(n) по времени, O(h) по дополнительной памяти (стек вызовов).
        """
        if node is None:
            return
        self._in_order(node.left, out)
        out.append(node.key)
        self._in_order(node.right, out)

    def pre_order(self) -> list[int]:
        """Прямой обход (узел — лево — право): рекурсивно.

        Сложность: O(n) по времени, O(n) по памяти (список результата + O(h) стек).
        """
        out: list[int] = []
        self._pre_order(self.root, out)
        return out

    def _pre_order(self, node: Node | None, out: list[int]) -> None:
        """Рекурсивный прямой обход поддерева node.

        Сложность: O(n) по времени, O(h) по дополнительной памяти (стек вызовов).
        """
        if node is None:
            return
        out.append(node.key)
        self._pre_order(node.left, out)
        self._pre_order(node.right, out)

    def post_order(self) -> list[int]:
        """Обратный обход (лево — право — узел): рекурсивно.

        Сложность: O(n) по времени, O(n) по памяти (список результата + O(h) стек).
        """
        out: list[int] = []
        self._post_order(self.root, out)
        return out

    def _post_order(self, node: Node | None, out: list[int]) -> None:
        """Рекурсивный обратный обход поддерева node.

        Сложность: O(n) по времени, O(h) по дополнительной памяти (стек вызовов).
        """
        if node is None:
            return
        self._post_order(node.left, out)
        self._post_order(node.right, out)
        out.append(node.key)

    def level_order(self) -> list[int]:
        """Обход в ширину по уровням: итеративно через очередь (deque).

        Сложность: O(n) по времени, O(n) по памяти (очередь до O(w) <= O(n) и результат).
        """
        if self.root is None:
            return []
        out: list[int] = []
        queue: deque[Node] = deque([self.root])
        while queue:
            node = queue.popleft()
            out.append(node.key)
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
        return out

    # -- Характеристики дерева ----------------------------------------------

    def height(self) -> int:
        """Высота дерева: число рёбер на самом длинном пути от корня.

        Пустое дерево имеет высоту -1, дерево из одного узла — 0.
        Сложность: O(n) по времени, O(h) по дополнительной памяти (стек вызовов).
        """
        return self._height(self.root)

    def _height(self, node: Node | None) -> int:
        """Рекурсивное вычисление высоты поддерева node.

        Сложность: O(n) по времени, O(h) по дополнительной памяти (стек вызовов).
        """
        if node is None:
            return -1
        return 1 + max(self._height(node.left), self._height(node.right))

    def size(self) -> int:
        """Число узлов в дереве.

        Сложность: O(n) по времени, O(h) по дополнительной памяти (стек вызовов).
        """
        return self._size(self.root)

    def _size(self, node: Node | None) -> int:
        """Рекурсивный подсчёт узлов в поддереве node.

        Сложность: O(n) по времени, O(h) по дополнительной памяти (стек вызовов).
        """
        if node is None:
            return 0
        return 1 + self._size(node.left) + self._size(node.right)


# ---------------------------------------------------------------------------
# 2. Верификация: инвариант BST и сверка с эталоном (docs/ai-verification.md)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def build(keys) -> BST:
    """Дерево, полученное последовательной вставкой keys в пустое BST."""
    tree = BST()
    for k in keys:
        tree.insert(k)
    return tree


def expect_search(tree: BST, key: int, present: bool, where: str) -> None:
    """search(key) обязан вернуть именно True или False."""
    got = tree.search(key)
    expect(got is present, f"{where}: search({key}) вернул {got!r}, ожидалось {present}")


TRAVERSALS = ("in_order", "pre_order", "post_order", "level_order")

# Деревья с известными обходами: идеальное дерево 4-2-6-1-3-5-7 (вставка по уровням)
# и пример лекции 5, где у узлов 10 и 14 по одному ребёнку.
KNOWN_TREES = {
    (4, 2, 6, 1, 3, 5, 7): {
        "in_order": [1, 2, 3, 4, 5, 6, 7],
        "pre_order": [4, 2, 1, 3, 6, 5, 7],
        "post_order": [1, 3, 2, 5, 7, 6, 4],
        "level_order": [4, 2, 6, 1, 3, 5, 7],
        "height": 2,
        "size": 7,
    },
    (8, 3, 10, 1, 6, 14, 4, 7, 13): {
        "in_order": [1, 3, 4, 6, 7, 8, 10, 13, 14],
        "pre_order": [8, 3, 1, 6, 4, 7, 10, 14, 13],
        "post_order": [1, 4, 7, 6, 3, 13, 14, 10, 8],
        "level_order": [8, 3, 10, 1, 6, 14, 4, 7, 13],
        "height": 3,
        "size": 9,
    },
}

# Удаление узла с двумя детьми: (ключи, удаляемый ключ, pre_order после замены
# преемником, pre_order после замены предшественником). В последних двух случаях
# у преемника (предшественника) есть свой ребёнок.
TWO_CHILDREN_CASES = [
    ((8, 3, 10, 1, 6, 14, 4, 7, 13), 3, [8, 4, 1, 6, 7, 10, 14, 13], [8, 1, 6, 4, 7, 10, 14, 13]),
    ((8, 3, 10, 1, 6, 14, 4, 7, 13), 6, [8, 3, 1, 7, 4, 10, 14, 13], [8, 3, 1, 4, 7, 10, 14, 13]),
    ((8, 3, 10, 1, 6, 14, 4, 7, 13), 8, [10, 3, 1, 6, 4, 7, 14, 13], [7, 3, 1, 6, 4, 10, 14, 13]),
    ((50, 30, 70, 60, 80, 65), 50, [60, 30, 70, 65, 80], [30, 70, 60, 65, 80]),
    ((50, 30, 70, 60, 80, 65), 70, [50, 30, 80, 60, 65], [50, 30, 65, 60, 80]),
]


def check_insert_search() -> None:
    """Поиск в пустом дереве, вставка, поиск есть/нет, повторная вставка."""
    tree = BST()
    expect_search(tree, 1, False, "пустое дерево")
    tree.insert(5)
    expect_search(tree, 5, True, "дерево из одного узла 5")
    expect_search(tree, 4, False, "дерево из одного узла 5")

    keys = [5, 2, 8, 1, 3, 9, 7]
    tree = build(keys)
    for k in range(11):
        expect_search(tree, k, k in keys, f"дерево из вставок {keys}")
    got = tree.in_order()
    expect(got == sorted(keys), f"in_order() после вставок {keys}: {got}, ожидалось {sorted(keys)}")
    tree.insert(5)
    tree.insert(1)
    got = tree.in_order()
    expect(got == sorted(keys), f"повторная вставка 5 и 1 изменила дерево: in_order() = {got}")


def check_traversals() -> None:
    """Четыре обхода: пустое дерево и деревья с известным ответом."""
    empty = BST()
    for name in TRAVERSALS:
        got = getattr(empty, name)()
        expect(got == [], f"{name}() пустого дерева: {got}, ожидалось []")
    for keys, answer in KNOWN_TREES.items():
        tree = build(keys)
        for name in TRAVERSALS:
            got = getattr(tree, name)()
            expect(got == answer[name],
                   f"{name}() дерева из вставок {list(keys)}: {got}, ожидалось {answer[name]}")


def check_height_size() -> None:
    """Высота в рёбрах (пустое дерево -1, один узел 0) и число узлов."""
    cases = [("пустое дерево", (), -1, 0), ("один узел 5", (5,), 0, 1)]
    cases += [(f"дерево из вставок {list(keys)}", keys, answer["height"], answer["size"])
              for keys, answer in KNOWN_TREES.items()]
    cases.append(("ключи 1, 2, …, 50 по возрастанию (цепочка)", tuple(range(1, 51)), 49, 50))
    for where, keys, height, size in cases:
        tree = build(keys)
        got_h, got_s = tree.height(), tree.size()
        expect(got_h == height, f"{where}: height() = {got_h}, ожидалось {height}")
        expect(got_s == size, f"{where}: size() = {got_s}, ожидалось {size}")


def check_delete() -> None:
    """Пустое дерево, лист, один ребёнок, корень с двумя детьми, отсутствующий и последний ключ."""
    tree = BST()
    tree.delete(1)  # удаление из пустого дерева не должно падать
    got = tree.in_order()
    expect(got == [], f"delete(1) из пустого дерева: in_order() = {got}")

    keys = [5, 2, 8, 1, 3]
    tree = build(keys)
    left = set(keys)
    steps = [(1, "лист 1"), (2, "узел 2 с одним ребёнком"), (5, "корень 5 с двумя детьми"),
             (4, "отсутствующий ключ 4"), (3, "ключ 3"), (8, "последний ключ 8")]
    for k, what in steps:
        tree.delete(k)
        left.discard(k)
        where = f"дерево из вставок {keys}, удаление: {what}"
        got = tree.in_order()
        expect(got == sorted(left), f"{where}: in_order() = {got}, ожидалось {sorted(left)}")
        expect_search(tree, k, False, where)
        for rest in left:
            expect_search(tree, rest, True, where)
    got_h, got_s = tree.height(), tree.size()
    expect(got_h == -1 and got_s == 0,
           f"после удаления всех ключей: height() = {got_h}, size() = {got_s}, ожидалось -1 и 0")


def check_delete_two_children() -> None:
    """Узел с двумя детьми получает ключ преемника (или предшественника): форму дерева
    после удаления однозначно показывает pre_order()."""
    for keys, k, by_successor, by_predecessor in TWO_CHILDREN_CASES:
        tree = build(keys)
        tree.delete(k)
        where = f"delete({k}) в дереве из вставок {list(keys)}"
        rest = sorted(set(keys) - {k})
        got = tree.in_order()
        expect(got == rest, f"{where}: in_order() = {got}, ожидалось {rest}")
        got = tree.pre_order()
        expect(got in (by_successor, by_predecessor),
               f"{where}: pre_order() = {got}; при замене преемником ожидалось {by_successor}, "
               f"предшественником — {by_predecessor}")


def check_against_reference() -> None:
    """Случайные команды insert/delete: после каждой in_order() совпадает с sorted(эталона)."""
    rng = random.Random(0)
    for run in range(1, 101):
        tree = BST()
        etalon: set[int] = set()
        for step in range(1, rng.randint(1, 80) + 1):
            k = rng.randint(-30, 30)
            if rng.random() < 0.6:
                tree.insert(k)
                etalon.add(k)
                op = f"insert({k})"
            else:
                tree.delete(k)
                etalon.discard(k)
                op = f"delete({k})"
            # Инвариант BST: in-order даёт строго возрастающую последовательность ключей
            got = tree.in_order()
            expect(got == sorted(etalon), f"прогон {run}, команда №{step} {op}: "
                                          f"in_order() = {got}, эталон {sorted(etalon)}")
        where = f"прогон {run}, итоговое дерево"
        for k in range(-30, 31):
            expect_search(tree, k, k in etalon, where)
        n = len(etalon)
        got = tree.size()
        expect(got == n, f"{where}: size() = {got}, эталон {n}")
        for name in TRAVERSALS[1:]:
            got = getattr(tree, name)()
            expect(sorted(got) == sorted(etalon), f"{where}: {name}() содержит не те ключи: {got}")
        got = tree.height()
        low, high = (-1, -1) if n == 0 else (n.bit_length() - 1, n - 1)
        expect(low <= got <= high,
               f"{where}: height() = {got} при {n} узлах, возможно от {low} до {high}")


def _verify_bst_bounds(node: Node | None, low: float, high: float) -> tuple[int, int]:
    """Рекурсивная проверка строгого инварианта BST в границах (low, high).

    Возвращает (число_узлов, высота_в_рёбрах) для поддерева node.
    """
    if node is None:
        return 0, -1
    expect(low < node.key < high,
           f"нарушен инвариант BST: узел {node.key} не входит в ({low}, {high})")
    left_n, left_h = _verify_bst_bounds(node.left, low, node.key)
    right_n, right_h = _verify_bst_bounds(node.right, node.key, high)
    return 1 + left_n + right_n, 1 + max(left_h, right_h)


def check_bst_invariant_bounds() -> None:
    """Проверка инварианта BST с границами (low, high) после каждой операции,
    а также согласованности size(), height() и поуровневого порядка level_order()."""
    rng = random.Random(42)
    for run in range(1, 51):
        tree = BST()
        etalon: set[int] = set()
        for step in range(1, 61):
            k = rng.randint(-40, 40)
            if rng.random() < 0.6:
                tree.insert(k)
                etalon.add(k)
                op = f"insert({k})"
            else:
                tree.delete(k)
                etalon.discard(k)
                op = f"delete({k})"
            cnt, h = _verify_bst_bounds(tree.root, -math.inf, math.inf)
            expect(cnt == len(etalon) and cnt == tree.size(),
                   f"прогон {run}, шаг {step} {op}: size={tree.size()}, "
                   f"узлов={cnt}, эталон={len(etalon)}")
            expect(h == tree.height(),
                   f"прогон {run}, шаг {step} {op}: height()={tree.height()}, ожидалось {h}")

        # Проверка поуровневого порядка level_order(): глубины не убывают
        if tree.root is not None:
            depths: list[int] = []
            bfs_keys: list[int] = []
            q: deque[tuple[Node, int]] = deque([(tree.root, 0)])
            while q:
                cur, d = q.popleft()
                depths.append(d)
                bfs_keys.append(cur.key)
                if cur.left is not None:
                    q.append((cur.left, d + 1))
                if cur.right is not None:
                    q.append((cur.right, d + 1))
            expect(depths == sorted(depths),
                   f"прогон {run}: глубины в BFS не монотонны: {depths}")
            expect(tree.level_order() == bfs_keys,
                   f"прогон {run}: level_order() не совпадает с эталонным BFS")


def check_degenerate_and_root_cases() -> None:
    """Граничные случаи: вырожденные цепочки, удаление корня во всех 4 видах, идемпотентность."""
    # Вырождение при возрастающей и убывающей вставке
    for seq in (tuple(range(200)), tuple(range(199, -1, -1))):
        tree = build(seq)
        expect(tree.size() == 200, f"вырожденное дерево: size={tree.size()}, ожидалось 200")
        expect(tree.height() == 199, f"вырожденное дерево: height={tree.height()}, ожидалось 199")
        expect(tree.in_order() == list(range(200)), "вырожденное дерево: нарушен in_order")
        expect_search(tree, 0, True, "вырожденное дерево")
        expect_search(tree, 199, True, "вырожденное дерево")
        expect_search(tree, 200, False, "вырожденное дерево")

    # Удаление корня: лист, только левый ребёнок, только правый, два ребёнка
    t_leaf = build((10,))
    t_leaf.delete(10)
    expect(t_leaf.root is None and t_leaf.height() == -1 and t_leaf.size() == 0,
           "удаление единственного корня не опустошило дерево")

    t_left = build((10, 5, 3))
    t_left.delete(10)
    expect(t_left.pre_order() == [5, 3], f"корень с левым ребёнком: {t_left.pre_order()}")

    t_right = build((10, 15, 20))
    t_right.delete(10)
    expect(t_right.pre_order() == [15, 20], f"корень с правым ребёнком: {t_right.pre_order()}")

    t_two = build((10, 5, 20, 15, 25, 17))
    t_two.delete(10)
    expect(t_two.pre_order() == [15, 5, 20, 17, 25],
           f"корень с двумя детьми и потомком у преемника: {t_two.pre_order()}")

    # Идемпотентность повторной вставки и удаления отсутствующего ключа
    snap = t_two.pre_order()
    t_two.insert(15)
    t_two.insert(25)
    t_two.delete(999)
    expect(t_two.pre_order() == snap,
           f"повторная вставка или удаление отсутствующего ключа изменили структуру: {t_two.pre_order()}")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = (
        ("вставка и поиск", check_insert_search),
        ("обходы", check_traversals),
        ("высота и размер", check_height_size),
        ("удаление", check_delete),
        ("удаление узла с двумя детьми", check_delete_two_children),
        ("сверка с эталоном set/sorted", check_against_reference),
        ("инвариант BST с границами", check_bst_invariant_bounds),
        ("граничные случаи и вырождение", check_degenerate_and_root_cases),
    )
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
# 3. Бенчмарк: поиск в BST против поиска в списке (docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
DEGRADATION_SIZES = [100, 200, 400, 600, 800]  # < 1000 из-за глубины рекурсии на цепочке
REPEATS = 5
QUERIES = 1_000  # число поисков на один замер


def bench(fn) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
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


def run_degradation_demo(seed: int) -> list[dict]:
    """Сравнение высоты и времени поиска в BST на случайных и упорядоченных ключах."""
    rng = random.Random(seed + 1000)
    rows = []
    print("\nДеградация BST на упорядоченных ключах (поиск QUERIES=1000):")
    print(f"{'n':>6} {'h_rand':>7} {'t_rand, c':>11} {'h_sort':>7} {'t_sort, c':>11}")
    for n in DEGRADATION_SIZES:
        rand_keys = rng.sample(range(10 * n), n)
        sort_keys = list(range(n))
        q_rand = [rng.randint(0, 10 * n) for _ in range(QUERIES)]
        q_sort = [rng.randint(0, n) for _ in range(QUERIES)]

        t_rand = BST()
        for k in rand_keys:
            t_rand.insert(k)

        t_sort = BST()
        for k in sort_keys:
            t_sort.insert(k)

        h_r = t_rand.height()
        h_s = t_sort.height()
        dt_r = bench(lambda: [t_rand.search(q) for q in q_rand])
        dt_s = bench(lambda: [t_sort.search(q) for q in q_sort])
        rows.append({
            "n": n, "h_rand": h_r, "t_rand": dt_r, "h_sort": h_s, "t_sort": dt_s,
        })
        print(f"{n:>6} {h_r:>7} {dt_r:>11.6f} {h_s:>7} {dt_s:>11.6f}")
    return rows


def plot_results(rows: list[dict], deg_rows: list[dict], out_dir: Path) -> None:
    """Построение и сохранение графиков бенчмарков в out_dir."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — построение графиков пропущено.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ns = [r["n"] for r in rows]
    hs = [r["h"] for r in rows]
    t_bst = [r["t_bst"] for r in rows]
    t_list = [r["t_list"] for r in rows]

    bst_pts = list(zip(ns, t_bst))
    list_pts = list(zip(ns, t_list))
    slope_bst = log_log_slope(bst_pts)
    slope_list = log_log_slope(list_pts)

    # 1. Сравнение времени поиска: BST против list (log-log)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, t_bst, marker="o", label=f"BST.search (наклон ≈ {slope_bst:.2f})")
    ax.plot(ns, t_list, marker="s", label=f"list (in) (наклон ≈ {slope_list:.2f})")

    n0 = ns[0]
    ref_log = [t_bst[0] * (math.log2(n) / math.log2(n0)) for n in ns]
    ref_lin = [t_list[0] * (n / n0) for n in ns]
    ax.plot(ns, ref_log, linestyle=":", color="gray", label="эталон O(log n)")
    ax.plot(ns, ref_lin, linestyle="--", color="black", alpha=0.6, label="эталон O(n)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("число элементов n")
    ax.set_ylabel(f"медиана времени {QUERIES} поисков, с")
    ax.set_title("Сравнение поиска в BST и линейном списке (log-log)")
    ax.grid(True, which="both", linewidth=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p1 = out_dir / "lab05_search_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Высота случайного BST в сравнении с идеалом и оценкой AVL (1.44 * log2(n))
    fig, ax = plt.subplots(figsize=(8, 5))
    ideal_h = [math.floor(math.log2(n)) for n in ns]
    avl_bound = [1.44 * math.log2(n) for n in ns]
    rand_theory = [2.988 * math.log2(n) for n in ns]  # ~4.311 * ln(n)

    ax.plot(ns, hs, marker="o", label="h(BST) на случайных ключах")
    ax.plot(ns, rand_theory, linestyle="-.", color="tab:orange",
            label="ожидаемая h случайного BST (≈ 4.311·ln n)")
    ax.plot(ns, avl_bound, linestyle="--", color="tab:green",
            label="верхняя граница AVL (1.44·log₂ n)")
    ax.plot(ns, ideal_h, linestyle=":", color="gray",
            label="идеальное дерево (⌊log₂ n⌋)")

    ax.set_xscale("log")
    ax.set_xlabel("число элементов n (логарифмическая шкала)")
    ax.set_ylabel("высота дерева h (в рёбрах)")
    ax.set_title("Зависимость высоты случайного BST от n")
    ax.grid(True, which="both", linewidth=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = out_dir / "lab05_height_growth.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # 3. Деградация BST на упорядоченных ключах
    d_ns = [r["n"] for r in deg_rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(d_ns, [r["h_rand"] for r in deg_rows], marker="o", label="случайные ключи")
    ax1.plot(d_ns, [r["h_sort"] for r in deg_rows], marker="s", color="tab:red",
             label="упорядоченные ключи (h = n − 1)")
    ax1.set_xlabel("число элементов n")
    ax1.set_ylabel("высота h")
    ax1.set_title("Высота BST: случайный vs упорядоченный вход")
    ax1.grid(True, linewidth=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(d_ns, [r["t_rand"] for r in deg_rows], marker="o", label="случайные ключи O(log n)")
    ax2.plot(d_ns, [r["t_sort"] for r in deg_rows], marker="s", color="tab:red",
             label="упорядоченные ключи O(n)")
    ax2.set_xlabel("число элементов n")
    ax2.set_ylabel(f"время {QUERIES} поисков, с")
    ax2.set_title("Время поиска при деградации BST")
    ax2.grid(True, linewidth=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    p3 = out_dir / "lab05_degradation.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    print("\nГрафики сохранены:")
    for p in (p1, p2, p3):
        print(f"  {p}")


def run_benchmarks(seed: int, out_dir: Path | None = None) -> list[dict]:
    """Сравнение времени QUERIES поисков в BST и в списке (оператор in)."""
    rng = random.Random(seed)
    rows = []
    print(f"\n{'n':>8} {'h(BST)':>7} {'t_bst, c':>10} {'t_list, c':>10} {'h/log2(n)':>10}")
    for n in SIZES:
        keys = rng.sample(range(10 * n), n)   # случайные ключи без повторов
        queries = [rng.randint(0, 10 * n) for _ in range(QUERIES)]
        tree = BST()
        for k in keys:
            tree.insert(k)

        def search_bst() -> None:
            for q in queries:
                tree.search(q)

        def search_list() -> None:
            for q in queries:
                q in keys  # линейный поиск для сравнения

        h = tree.height()
        t_bst = bench(search_bst)
        t_list = bench(search_list)
        rows.append({"n": n, "h": h, "t_bst": t_bst, "t_list": t_list})
        print(f"{n:>8} {h:>7} {t_bst:>10.6f} {t_list:>10.6f} {h / math.log2(n):>10.2f}")

    slope_bst = log_log_slope([(r["n"], r["t_bst"]) for r in rows])
    slope_list = log_log_slope([(r["n"], r["t_list"]) for r in rows])
    print(f"\nНаклон в log-log: t_bst ≈ {slope_bst:.3f}, t_list ≈ {slope_list:.3f}")

    deg_rows = run_degradation_demo(seed)
    target_dir = out_dir if out_dir is not None else (Path.cwd() / "graphs")
    plot_results(rows, deg_rows, target_dir)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument("--out", type=Path, default=Path.cwd() / "graphs",
                    help="каталог для графиков (по умолчанию ./graphs)")
    args = ap.parse_args()
    seed = 30 + args.variant  # seed по варианту — см. docs/reproducibility.md
    random.seed(seed)
    self_check()
    run_benchmarks(seed, args.out)


if __name__ == "__main__":
    main()