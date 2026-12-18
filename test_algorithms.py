import random

import numpy as np
import pytest

from algorithms import (UllmannSubgraphIsomorphism, VF2SubgraphMonomorphism,
                        PlotnikovIsomorphism)
from experiments import create_test_basis, check_with_networkx, random_graph

# Чтобы проверить новый алгоритм, достаточно добавить его в этот список.
ALGORITHMS = [UllmannSubgraphIsomorphism, VF2SubgraphMonomorphism, PlotnikovIsomorphism]
algo_ids = lambda a: a.__name__

# Число решений для тестового базиса (в том же порядке, что в create_test_basis)
EXPECTED_COUNTS = [6, 6, 0, 24, 6, 24, 0, 84, 204, 16, 48, 1680, 240, 16, 0]
CASES = list(zip(create_test_basis(), EXPECTED_COUNTS))
CASE_IDS = [f"test{i}" for i in range(1, len(CASES) + 1)]


@pytest.mark.parametrize("algo", ALGORITHMS, ids=algo_ids)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_basis(algo, case):
    """Число решений совпадает с ожидаемым и с эталоном из networkx."""
    (group, name, pattern, target), expected = case
    solutions = algo(pattern, target).find_all()
    if algo is PlotnikovIsomorphism and pattern.shape[0] != target.shape[0]:
        expected = 0   # алгоритм применим только при равных размерах графов
    assert len(solutions) == expected
    if not (algo is PlotnikovIsomorphism and pattern.shape[0] != target.shape[0]):
        same, _ = check_with_networkx(pattern, target, solutions)
        assert same


@pytest.mark.parametrize("algo", ALGORITHMS, ids=algo_ids)
def test_no_duplicates_and_injective(algo):
    """Решения не повторяются, и в каждом разные вершины шаблона идут в разные вершины цели."""
    for _, _, pattern, target in create_test_basis():
        if algo is PlotnikovIsomorphism and pattern.shape[0] != target.shape[0]:
            continue   # неприменим: решений нет
        sols = algo(pattern, target).find_all()
        assert len(set(map(tuple, sols))) == len(sols)
        for s in sols:
            assert len(set(s)) == len(s)


@pytest.mark.parametrize("algo", ALGORITHMS, ids=algo_ids)
def test_pattern_larger_than_target(algo):
    """Шаблон больше целевого графа: решений нет."""
    pattern = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    target = np.array([[0, 1], [1, 0]])
    assert algo(pattern, target).find_all() == []


@pytest.mark.parametrize("seed", range(5))
def test_random_pairs(seed):
    """Случайные пары графов: оба алгоритма совпадают между собой и с networkx."""
    rng = random.Random(seed)
    for _ in range(40):
        n = rng.randint(2, 4)
        m = rng.randint(n, 7)
        pattern = random_graph(n, rng.choice([0.4, 0.7]), rng)
        target = random_graph(m, rng.choice([0.4, 0.7]), rng)
        s_ull = UllmannSubgraphIsomorphism(pattern, target).find_all()
        s_vf2 = VF2SubgraphMonomorphism(pattern, target).find_all()
        assert set(map(tuple, s_ull)) == set(map(tuple, s_vf2))
        assert check_with_networkx(pattern, target, s_vf2)[0]


# Регрессионный тест: число узлов дерева поиска на базисе (значения из нашей таблицы).
# Если он упал после правки алгоритма, поведение поиска изменилось.
# У PlotnikovIsomorphism дерево строится только при n = m; при n < m узлов нет
# (алгоритм неприменим), при нарушении необходимых условий поиск не запускается.
EXPECTED_NODES = {
    "UllmannSubgraphIsomorphism": [16, 10, 1, 58, 16, 42, 1, 296, 521, 121, 321, 2082, 553, 121, 1],
    "VF2SubgraphMonomorphism":    [16, 10, 4, 58, 18, 42, 7, 446, 529, 121, 321, 2082, 617, 137, 9],
    "PlotnikovIsomorphism":       [16, 0, 0, 0, 0, 0, 1, 0, 0, 121, 321, 0, 0, 137, 1],
}


@pytest.mark.parametrize("algo", ALGORITHMS, ids=algo_ids)
def test_node_counts_regression(algo):
    nodes = []
    for _, _, pattern, target in create_test_basis():
        matcher = algo(pattern, target)
        matcher.find_all()
        nodes.append(matcher.nodes)
    assert nodes == EXPECTED_NODES[algo.__name__]

def test_ullmann_without_refinement():
    """Простой перебор даёт те же решения, что networkx."""
    for _, _, pattern, target in create_test_basis():
        sols = UllmannSubgraphIsomorphism(pattern, target, use_refinement=False).find_all()
        assert check_with_networkx(pattern, target, sols)[0]


# --- Тесты для алгоритма полиномиального времени (Плотников) ---

def test_plotnikov_applicable_only_equal_sizes():
    """При n == m алгоритм применим и даёт ответ; при n < m неприменим (нет решений)."""
    pattern = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])       # треугольник, n = 3
    target_iso = pattern.copy()                                  # изоморфный
    target_not = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])     # путь P3, не изоморфен
    target_big = np.array([                                      # n < m: неприменим
        [0, 1, 1, 0],
        [1, 0, 1, 1],
        [1, 1, 0, 1],
        [0, 1, 1, 0],
    ])

    ok = PlotnikovIsomorphism(pattern, target_iso)
    assert ok.applicable
    sols = ok.find_all()
    assert len(sols) == 6                     # все автоморфизмы треугольника
    assert check_with_networkx(pattern, target_iso, sols)[0]

    bad = PlotnikovIsomorphism(pattern, target_not)
    assert bad.applicable
    assert bad.find_all() == []               # степенные последовательности различаются

    small = PlotnikovIsomorphism(pattern, target_big)
    assert not small.applicable
    assert small.find_all() == []             # алгоритм неприменим, решений не возвращает


def test_plotnikov_degenerate_regular_graphs():
    """Регулярные графы: изоморфные пары и неизоморфная пара с одинаковыми степенями.

    Изоморфные регулярные пары (C8, куб Q3) алгоритм сопоставляет — здесь
    характеристики вершин совпадают и работают возвраты; неизоморфная пара
    C3+C3 vs C6 с одинаковыми степенями отклоняется уже на первом шаге:
    мультимножества характеристик различаются. Ложных изоморфизмов нет.
    """
    c6 = np.array([[0, 1, 0, 0, 0, 0],
                   [1, 0, 1, 0, 0, 0],
                   [0, 1, 0, 1, 0, 0],
                   [0, 0, 1, 0, 1, 0],
                   [0, 0, 0, 1, 0, 1],
                   [0, 0, 0, 0, 1, 0]])
    c33 = np.array([[0, 1, 1, 0, 0, 0],
                    [1, 0, 1, 0, 0, 0],
                    [1, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 1],
                    [0, 0, 0, 1, 0, 1],
                    [0, 0, 0, 1, 1, 0]])
    c8 = np.zeros((8, 8), dtype=int)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0)]:
        c8[a, b] = c8[b, a] = 1
    perm8 = [5, 2, 7, 0, 3, 6, 1, 4]
    c8_perm = c8[np.ix_(perm8, perm8)]

    s = PlotnikovIsomorphism(c8, c8_perm).find_all()
    assert len(s) == 16                       # |Aut(C8)| = 16, совпадает с VF2
    assert check_with_networkx(c8, c8_perm, s)[0]

    # неизоморфны, но число рёбер и степени совпадают; характеристики различают
    # графы уже на первом шаге (мультимножества несовпадают), поиск не углубляется
    assert PlotnikovIsomorphism(c33, c6).find_all() == []
    assert VF2SubgraphMonomorphism(c33, c6).find_all() == []


@pytest.mark.parametrize("seed", range(5))
def test_plotnikov_vs_exact_on_isomorphism(seed):
    """На изоморфных парах одинакового размера полиномиальный алгоритм
    находит то же множество отображений, что и точные алгоритмы."""
    rng = random.Random(seed)
    for _ in range(20):
        n = rng.randint(3, 6)
        # строим случайный граф и случайную перестановку -> гарантированно изоморфная пара
        base = random_graph(n, rng.choice([0.3, 0.5, 0.7]), rng)
        perm = list(range(n))
        rng.shuffle(perm)
        target = base[np.ix_(perm, perm)]

        s_plot = PlotnikovIsomorphism(base, target).find_all()
        s_vf2 = VF2SubgraphMonomorphism(base, target).find_all()
        s_ull = UllmannSubgraphIsomorphism(base, target).find_all()

        assert set(map(tuple, s_plot)) == set(map(tuple, s_vf2))
        assert set(map(tuple, s_plot)) == set(map(tuple, s_ull))


# --- Структура тестового базиса ---

def test_basis_structure():
    """Базис: 15 примеров по группам (4/4/4/3), в каждой группе
    есть примеры с равными размерами графов (n = m) для алгоритма Плотникова."""
    tests = create_test_basis()
    groups = {}
    for group, _, pattern, target in tests:
        groups.setdefault(group, []).append(pattern.shape[0] == target.shape[0])
    assert len(EXPECTED_COUNTS) == len(tests)
    assert list(groups) == ["Лёгкие", "Средние", "Большие", "Циркулянтные"]
    assert [len(flags) for flags in groups.values()] == [4, 4, 4, 3]
    for group, flags in groups.items():
        assert 1 <= sum(flags) <= 2, group
