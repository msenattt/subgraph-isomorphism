import os
import random
from statistics import median
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from networkx.algorithms import isomorphism
from algorithms import (UllmannSubgraphIsomorphism, VF2SubgraphMonomorphism,
                        PlotnikovIsomorphism)
from vizualization import (print_graph, visualize_solution,
                           visualize_basis_overview, OUTPUT_DIR)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

def pattern_from_edges(n, edges):
    A = np.zeros((n, n), dtype=int)
    for a, b in edges:
        A[a, b] = A[b, a] = 1
    return A


def circulantFromSteps(n, steps):
    edges = [(vertex, (vertex + step) % n)
             for vertex in range(n) for step in steps]
    return pattern_from_edges(n, edges)


def create_test_basis():
    """
    Единый тестовый базис из 15 примеров: 4 лёгких, 4 средних, 4 больших
    и 3 циркулянтных. Каждый элемент: (группа, описание, шаблон, целевой граф).
    """
    tests = []

    # --- Лёгкие ---
    triangle = pattern_from_edges(3, [(0, 1), (1, 2), (2, 0)])
    tests.append(("Лёгкие", "Треугольник в треугольнике (изоморфизм)",
                  triangle, triangle.copy()))

    edge = pattern_from_edges(2, [(0, 1)])
    tests.append(("Лёгкие", "Ребро в треугольнике", edge, triangle.copy()))

    path5 = pattern_from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
    tests.append(("Лёгкие", "Треугольник в пути из 5 вершин (решений нет)",
                  triangle.copy(), path5))

    two_edges = pattern_from_edges(4, [(0, 1), (2, 3)])
    tests.append(("Лёгкие", "Два непересекающихся ребра в пути из 5 вершин (несвязный шаблон)",
                  two_edges, path5.copy()))

    # --- Средние ---
    house = pattern_from_edges(5, [(0, 1), (0, 4), (1, 2), (1, 4), (2, 3), (3, 4)])
    tests.append(("Средние", "Треугольник в графе-домике", triangle.copy(), house))

    butterfly = pattern_from_edges(5, [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)])
    star4 = pattern_from_edges(4, [(0, 1), (0, 2), (0, 3)])
    tests.append(("Средние", "Звезда K1,3 в графе «бабочка» (два треугольника с общей вершиной)",
                  star4, butterfly))

    c6 = pattern_from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)])
    c33 = pattern_from_edges(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    tests.append(("Средние", "Два треугольника vs цикл C6 (неизоморфны, одинаковые степени)",
                  c33, c6))

    w7 = pattern_from_edges(7, [(0, i) for i in range(1, 7)]
                            + [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)])
    tests.append(("Средние", "Цикл C6 в колесе W7", c6.copy(), w7))

    # --- Большие ---
    p6 = pattern_from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
    ladder_edges = [(2 * k, 2 * k + 1) for k in range(6)]          # перекладины
    for k in range(5):
        ladder_edges += [(2 * k, 2 * k + 2), (2 * k + 1, 2 * k + 3)]  # направляющие
    tests.append(("Большие", "Путь P6 в лестнице 2×6 (12 вершин)",
                  p6, pattern_from_edges(12, ladder_edges)))

    c8 = pattern_from_edges(8, [(0, 1), (1, 2), (2, 3), (3, 4),
                                (4, 5), (5, 6), (6, 7), (7, 0)])
    perm8 = [5, 2, 7, 0, 3, 6, 1, 4]
    tests.append(("Большие", "Изоморфизм C8 с перестановкой (2-регулярный)",
                  c8, c8[np.ix_(perm8, perm8)]))

    q3 = pattern_from_edges(8, [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                                (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)])
    permq = [7, 3, 0, 6, 2, 5, 1, 4]
    tests.append(("Большие", "Изоморфизм куба Q3 с перестановкой (3-регулярный)",
                  q3, q3[np.ix_(permq, permq)]))

    k14 = pattern_from_edges(5, [(0, 1), (0, 2), (0, 3), (0, 4)])
    w9 = pattern_from_edges(9, [(0, i) for i in range(1, 9)]
                            + [(1, 2), (2, 3), (3, 4), (4, 5),
                               (5, 6), (6, 7), (7, 8), (8, 1)])
    tests.append(("Большие", "Звезда K1,4 в колесе W9", k14, w9))

    # --- Циркулянтные ---
    c5 = circulantFromSteps(5, (1,))
    c8Steps12 = circulantFromSteps(8, (1, 2))
    c8Steps13 = circulantFromSteps(8, (1, 3))
    tests.append(("Циркулянтные", "Цикл C5 в циркулянте C8(1,2)",
                  c5, c8Steps12))

    permutation = [3, 0, 6, 2, 7, 4, 1, 5]
    tests.append(("Циркулянтные", "Изоморфизм циркулянта C8(1,2) с перестановкой",
                  c8Steps12, c8Steps12[np.ix_(permutation, permutation)]))

    tests.append(("Циркулянтные", "Циркулянты C8(1,2) и C8(1,3) (неизоморфны)",
                  c8Steps12, c8Steps13))

    return tests

def check_with_networkx(pattern, target, solutions):
    """Сверка найденных отображений с эталоном из networkx."""
    G_target = nx.from_numpy_array(target)
    G_pattern = nx.from_numpy_array(pattern)
    gm = isomorphism.GraphMatcher(G_target, G_pattern)

    nx_solutions = set()
    for m in gm.subgraph_monomorphisms_iter():
        # m: вершина целевого графа -> вершина шаблона, нам нужно наоборот
        inv = {p: t for t, p in m.items()}
        nx_solutions.add(tuple(inv[i] for i in range(pattern.shape[0])))

    our = set(tuple(s) for s in solutions)
    return our == nx_solutions, len(nx_solutions)

def compare_algorithms():
    print(f"{'Тест':<44}{'VF2':>6}{'Ульм.':>7}{'Плотн.':>7}{'решений':>9}  сверка")
    for _, desc, pattern, target in create_test_basis():
        vf2 = VF2SubgraphMonomorphism(pattern, target)
        sols = vf2.find_all()

        ull = UllmannSubgraphIsomorphism(pattern, target)
        ull_sols = ull.find_all()
        same_ull = set(map(tuple, sols)) == set(map(tuple, ull_sols))
        same_nx, _ = check_with_networkx(pattern, target, sols)

        plot = PlotnikovIsomorphism(pattern, target)
        plot_sols = plot.find_all()
        if plot.applicable:
            same_plot = set(map(tuple, plot_sols)) == set(map(tuple, sols))
            plot_nodes = plot.nodes
        else:
            same_plot = True     # неприменим: сверять нечего
            plot_nodes = "—"
        ok = same_ull and same_nx and same_plot
        print(f"{desc[:42]:<44}{vf2.nodes:>6}{ull.nodes:>7}{plot_nodes:>7}{len(sols):>9}  "
              f"{'ок' if ok else 'РАЗНЫЕ'}")

def random_graph(n, p, rng):
    A = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                A[i, j] = A[j, i] = 1
    return A

def stress_test(trials=200, seed=1):
    rng = random.Random(seed)
    bad = 0
    for t in range(trials):
        n = rng.randint(2, 4)          # вершин в шаблоне
        m = rng.randint(n, 7)          # вершин в целевом графе
        pattern = random_graph(n, rng.choice([0.4, 0.7]), rng)
        target = random_graph(m, rng.choice([0.4, 0.7]), rng)

        s_vf2 = VF2SubgraphMonomorphism(pattern, target).find_all()
        s_ull = UllmannSubgraphIsomorphism(pattern, target).find_all()

        ok_nx, _ = check_with_networkx(pattern, target, s_vf2)
        ok_ull = set(map(tuple, s_vf2)) == set(map(tuple, s_ull))
        if not (ok_nx and ok_ull):
            bad += 1
            print("РАСХОЖДЕНИЕ в паре", t, "| сверка с networkx:", ok_nx, "| с Ульманом:", ok_ull)
            print("  шаблон:", pattern.tolist())
            print("  цель:  ", target.tolist())
    print(f"Проверено пар: {trials}, расхождений: {bad}")

def benchmark(sizes=(10, 15, 20), p=0.2, repeats=3, seed=7):
    rng = random.Random(seed)
    patterns = {
        "путь P4": [(0, 1), (1, 2), (2, 3)],
        "цикл C4": [(0, 1), (1, 2), (2, 3), (3, 0)],
        "звезда K1,3": [(0, 1), (0, 2), (0, 3)],
    }
    # целевые графы создаём один раз, чтобы оба алгоритма и все шаблоны работали на одних и тех же
    targets = {(m, r): random_graph(m, p, rng) for m in sizes for r in range(repeats)}

    print(f"{'шаблон':<13}{'m':>4}{'решений':>9}{'узлы VF2':>10}{'узлы Ульм.':>12}"
          f"{'мс VF2':>10}{'мс Ульм.':>11}")
    for name, edges in patterns.items():
        pattern = np.zeros((4, 4), dtype=int)
        for a, b in edges:
            pattern[a, b] = pattern[b, a] = 1
        for m in sizes:
            acc = np.zeros(5)   # решения, узлы VF2, узлы Ульмана, мс VF2, мс Ульмана
            for r in range(repeats):
                target = targets[(m, r)]
                vf2 = VF2SubgraphMonomorphism(pattern, target)
                s1 = vf2.find_all()
                ull = UllmannSubgraphIsomorphism(pattern, target)
                s2 = ull.find_all()
                assert set(map(tuple, s1)) == set(map(tuple, s2)), "решения не совпали!"
                acc += [len(s1), vf2.nodes, ull.nodes, vf2.elapsed * 1000, ull.elapsed * 1000]
            a = acc / repeats
            print(f"{name:<13}{m:>4}{a[0]:>9.0f}{a[1]:>10.0f}{a[2]:>12.0f}{a[3]:>10.1f}{a[4]:>11.1f}")

def ablation_refinement(sizes=(10, 15, 20, 25), p=0.2, repeats=3, seed=11):
    rng = random.Random(seed)
    patterns = {
        "путь P4":     pattern_from_edges(4, [(0, 1), (1, 2), (2, 3)]),
        "треугольник": pattern_from_edges(3, [(0, 1), (1, 2), (2, 0)]),
        "цикл C4":     pattern_from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        "цикл C5":     pattern_from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    }
    targets = {(m, r): random_graph(m, p, rng) for m in sizes for r in range(repeats)}

    print(f"{'шаблон':<13}{'m':>4}{'решений':>9}{'узлы без':>10}{'узлы с':>8}"
          f"{'мс без':>9}{'мс с':>8}")
    for name, pattern in patterns.items():
        for m in sizes:
            acc = np.zeros(5)   # решения, узлы без, узлы с, мс без, мс с
            for r in range(repeats):
                target = targets[(m, r)]
                plain = UllmannSubgraphIsomorphism(pattern, target, use_refinement=False)
                s0 = plain.find_all()
                full = UllmannSubgraphIsomorphism(pattern, target, use_refinement=True)
                s1 = full.find_all()
                assert set(map(tuple, s0)) == set(map(tuple, s1)), "решения не совпали!"
                acc += [len(s1), plain.nodes, full.nodes,
                        plain.elapsed * 1000, full.elapsed * 1000]
            a = acc / repeats
            print(f"{name:<13}{m:>4}{a[0]:>9.0f}{a[1]:>10.0f}{a[2]:>8.0f}"
                  f"{a[3]:>9.1f}{a[4]:>8.1f}")

def benchmark_isomorphism(sizes=(6, 8, 10, 12), p=0.4, repeats=5, seed=5):
    """
    Сравнение трёх алгоритмов на задаче ИЗОМОРФИЗМА (n == m).
    Строится случайный граф и его случайная перестановка (гарантированно
    изоморфная пара), замеряются узлы дерева поиска и время.
    """
    rng = random.Random(seed)
    print(f"{'n':>4}{'решений':>9}{'узлы VF2':>10}{'узлы Ульм.':>12}{'узлы Плотн.':>13}"
          f"{'мс VF2':>10}{'мс Ульм.':>11}{'мс Плотн.':>11}")
    for n in sizes:
        acc = np.zeros(7)
        for r in range(repeats):
            base = random_graph(n, p, rng)
            perm = list(range(n))
            rng.shuffle(perm)
            target = base[np.ix_(perm, perm)]

            vf2 = VF2SubgraphMonomorphism(base, target)
            s1 = vf2.find_all()
            ull = UllmannSubgraphIsomorphism(base, target)
            s2 = ull.find_all()
            plot = PlotnikovIsomorphism(base, target)
            s3 = plot.find_all()
            assert set(map(tuple, s1)) == set(map(tuple, s2))
            assert set(map(tuple, s1)) == set(map(tuple, s3)), \
                "полиномиальный алгоритм не нашёл изоморфизм!"
            acc += [len(s1), vf2.nodes, ull.nodes, plot.nodes,
                    vf2.elapsed * 1000, ull.elapsed * 1000, plot.elapsed * 1000]
        a = acc / repeats
        print(f"{n:>4}{a[0]:>9.0f}{a[1]:>10.0f}{a[2]:>12.0f}{a[3]:>13.0f}"
              f"{a[4]:>10.2f}{a[5]:>11.2f}{a[6]:>11.2f}")


def printTestBasisSummary(repeats=9):
    print("\nСВОДНАЯ ТАБЛИЦА ПО 15 ТЕСТОВЫМ ПРИМЕРАМ")
    print("Ш и Ц: число вершин / число рёбер шаблона и цели")
    print(f"В ячейках алгоритмов: решений / мс (медиана {repeats} запусков поиска)")
    print("Прочерк означает неприменимость алгоритма Плотникова")
    print(f"{'№':>2}  {'Пример':<52} {'Ш':>6} {'Ц':>6}"
          f" {'Ульман':>12} {'VF2':>12} {'Плотников':>12}")
    print("-" * 108)

    algorithms = (UllmannSubgraphIsomorphism, VF2SubgraphMonomorphism,
                  PlotnikovIsomorphism)
    for number, (_, description, pattern, target) in enumerate(create_test_basis(), 1):
        shortDescription = description
        if len(shortDescription) > 52:
            shortDescription = shortDescription[:51] + "…"

        patternInfo = f"{pattern.shape[0]}/{int(np.sum(pattern)) // 2}"
        targetInfo = f"{target.shape[0]}/{int(np.sum(target)) // 2}"
        resultCells = []
        for algorithm in algorithms:
            matcher = algorithm(pattern, target)
            if not getattr(matcher, "applicable", True):
                resultCells.append("—")
                continue

            timeSamples = []
            for _ in range(repeats):
                matcher = algorithm(pattern, target)
                solutions = matcher.find_all()
                timeSamples.append(matcher.elapsed * 1000)
            timeText = f"{median(timeSamples):.2f}".replace(".", ",")
            resultCells.append(f"{len(solutions)}/{timeText}")

        print(f"{number:>2}  {shortDescription:<52} {patternInfo:>6} {targetInfo:>6}"
              f" {resultCells[0]:>12} {resultCells[1]:>12} {resultCells[2]:>12}")


def format_vf2_trace(trace):
    """Возвращает текстовое представление трассировки поиска."""
    lines = []
    for ev in trace:
        kind, depth = ev[0], ev[1]
        pad = "    " * depth
        if kind == "state":
            _, _, mapped, T1, T2 = ev
            text = ", ".join(f"{i}→{j}" for i, j in mapped.items()) or "пусто"
            lines.append(f"{pad}Состояние: {{{text}}}   T1={T1}  T2={T2}")
        elif kind == "pair":
            _, _, j, i, reason = ev
            verdict = "допустима" if reason is None else f"отклонена (правило {reason})"
            lines.append(f"{pad}  пара: шаблон {i} → цель {j}: {verdict}")
        elif kind == "solution":
            lines.append(f"{pad}  >>> решение найдено")
        elif kind == "back":
            lines.append(f"{pad}  откат")
    return "\n".join(lines)


def show_vf2_trace(test_num):
    _, desc, pattern, target = create_test_basis()[test_num - 1]
    vf2 = VF2SubgraphMonomorphism(pattern, target, trace=True)
    solutions = vf2.find_all()
    header = (f"Трасса VF2, тест {test_num}: {desc}\n"
              "Правило 1 (Rpred/Rsucc): ребро шаблона к сопоставленной вершине "
              "отсутствует в целевом графе\n"
              "Правило 2 (Rin/Rout): соседей из границы шаблона больше, чем соседей "
              "из границы цели\n"
              "Правило 3: несопоставленных соседей у вершины шаблона больше, "
              "чем у вершины цели\n")
    body = format_vf2_trace(vf2.trace)
    footer = f"Состояний: {vf2.nodes}, решений: {len(solutions)}"
    print("\n" + header + "\n" + body + "\n\n" + footer)

    # сохранение трассировки в файл (для вставки в пояснительную записку)
    if OUTPUT_DIR:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, f"trace_vf2_test{test_num}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(header + "\n" + body + "\n\n" + footer + "\n")
        print(f"Трассировка сохранена: {path}")

def run_tests(algo_cls, only=None):
    """
    Прогон тестового базиса одним алгоритмом: текстовый вывод по каждому тесту
    и сводная картинка для каждой группы примеров.
    only - множество номеров тестов (по умолчанию все).
    """
    tests = create_test_basis()

    print("=" * 70)
    print(f"ТЕСТОВЫЙ БАЗИС: {algo_cls.__name__}")
    print("=" * 70)

    overview = []
    current_group = None
    for test_num, (group, description, pattern, target) in enumerate(tests, 1):
        if only is not None and test_num not in only:
            continue
        if group != current_group:
            current_group = group
            print(f"\n--- Группа «{group}» ---")
        print(f"\n{'=' * 70}")
        print(f"ТЕСТ {test_num}: {description}")
        print(f"{'=' * 70}")

        print("\nШаблон (pattern):")
        print_graph(pattern, "")
        print("Целевой граф (target):")
        print_graph(target, "")

        matcher = algo_cls(pattern, target)
        solutions = matcher.find_all()
        details = matcher.report()
        if details:
            print(details)

        print(f"Время поиска: {matcher.elapsed:.6f} сек")
        print(f"Узлов рекурсии: {matcher.nodes}")
        print(f"Найдено решений: {len(solutions)}")

        applicable = getattr(matcher, "applicable", True)
        if applicable:
            same, nx_count = check_with_networkx(pattern, target, solutions)
            print(f"Сверка с networkx: {'совпадает' if same else 'НЕ совпадает'} (networkx нашёл {nx_count})")

        # данные для сводной картинки
        if not applicable:
            status = "na"
            print("Алгоритм неприменим для этой пары (n < m), поиск не выполнялся.")
        elif solutions:
            status = "ok"
        else:
            status = "no"
        overview.append({"num": test_num, "group": group, "desc": description,
                         "pattern": pattern, "target": target,
                         "mapping": solutions[0] if solutions else None,
                         "n_solutions": len(solutions), "status": status})

        if solutions:
            print("Найденные отображения (вершина шаблона -> вершина целевого графа):")
            shown = solutions[:15]
            for sol_num, mapping in enumerate(shown, 1):
                print(f"  Решение {sol_num}: {mapping}")

                mapping_dict = {i: j for i, j in enumerate(mapping)}
                valid = all(target[mapping_dict[i], mapping_dict[j]] == 1
                            for i in range(pattern.shape[0])
                            for j in range(pattern.shape[0])
                            if pattern[i, j] == 1)
                print(f"    Корректность: {'✓' if valid else '✗'}")
            if len(solutions) > len(shown):
                print(f"  ... и ещё {len(solutions) - len(shown)} решений")
        elif applicable:
            print("Решения не найдены.")

        print("-" * 70)

    # одна сводная картинка на весь базис вместо отдельных окон
    visualize_basis_overview(overview, algo_cls.__name__)

if __name__ == "__main__":
    # Все три алгоритма прогоняются по единому базису из 15 примеров.
    for algo in (UllmannSubgraphIsomorphism, VF2SubgraphMonomorphism,
                 PlotnikovIsomorphism):
        run_tests(algo)
    show_vf2_trace(6)

    print("\n" + "=" * 70)
    print("ВЫРОЖДЕННЫЕ СЛУЧАИ ДЛЯ ПОЛИНОМИАЛЬНОГО АЛГОРИТМА (n = m)")
    print("=" * 70)
    for test_num in (7, 10, 11):
        _, desc, pattern, target = create_test_basis()[test_num - 1]
        matcher = PlotnikovIsomorphism(pattern, target)
        solutions = matcher.find_all()
        print(f"\nТест {test_num}: {desc}")
        print(matcher.report())
        print(f"Узлов поиска: {matcher.nodes}, найдено решений: {len(solutions)}")
    
    print("\n" + "=" * 70)
    print("ПРИМЕР РУЧНОГО ЗАПУСКА")
    print("=" * 70)
    
    # Пример ручного создания графов и запуска алгоритма
    # Шаблон: путь из 2 вершин
    pattern = np.array([
        [0, 1],
        [1, 0]
    ])
    
    # Целевой граф: полный граф из 4 вершин (K4)
    target = np.array([
        [0, 1, 1, 1],
        [1, 0, 1, 1],
        [1, 1, 0, 1],
        [1, 1, 1, 0]
    ])
    
    print("\nШаблон (ребро):")
    print_graph(pattern, "")
    
    print("Целевой граф (K4):")
    print_graph(target, "")
    
    ullmann = UllmannSubgraphIsomorphism(pattern, target)
    solutions = ullmann.find_all()
    print(ullmann.report())
    
    print(f"Найдено решений: {len(solutions)} (ожидается 12: 4*3 для неориентированного графа)")
    for sol_num, mapping in enumerate(solutions[:3], 1):  # Показываем только первые 3 для краткости
        print(f"  Решение {sol_num}: {mapping}")
        visualize_solution(pattern, target, mapping, "Ребро в K4 (пример)", "доп.", sol_num, len(solutions))
    
    if len(solutions) > 3:
        print(f"  ... и ещё {len(solutions) - 3} решений")

    print("\n" + "=" * 70)
    print("ТАБЛИЦЫ ДЛЯ СРАВНИТЕЛЬНОГО АНАЛИЗА")
    print("=" * 70)
    print("\nУзлы поиска на тестовом базисе")
    compare_algorithms()
    print("\nСлучайные целевые графы")
    benchmark()
    print("\nВлияние процедуры уточнения")
    ablation_refinement()
    print("\nЗадача изоморфизма")
    benchmark_isomorphism()
    printTestBasisSummary()

