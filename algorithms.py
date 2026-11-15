import time
from typing import List, Set

import numpy as np


class SubgraphMatcher:
    """
    Общий интерфейс алгоритмов поиска подграфа (мономорфизма).
    Алгоритм ищет все вхождения шаблона (pattern) в целевом графе (target).
    Результат: список отображений, где mapping[i] = j означает,
    что вершина i шаблона соответствует вершине j целевого графа.
    """

    def __init__(self, pattern_adj: np.ndarray, target_adj: np.ndarray):
        self.pattern = pattern_adj
        self.target = target_adj
        self.n = pattern_adj.shape[0]   # вершин в шаблоне
        self.m = target_adj.shape[0]    # вершин в целевом графе

        self.solutions: List[List[int]] = []
        self.nodes = 0          # число узлов дерева поиска
        self.elapsed = 0.0      # время самого поиска, сек

    def find_all(self) -> List[List[int]]:
        """Запускает поиск и замеряет время. Одинаков для всех алгоритмов."""
        self.solutions = []
        self.nodes = 0
        self._reset()

        start = time.perf_counter()
        self._search()
        self.elapsed = time.perf_counter() - start

        return self.solutions

    def _reset(self):
        """Подготовка внутреннего состояния перед поиском (по умолчанию ничего)."""

    def report(self) -> str:
        """Текст с внутренними данными алгоритма для вывода (по умолчанию пусто)."""
        return ""

    def _search(self):
        """Сам алгоритм. Реализуется в наследниках."""
        raise NotImplementedError


class UllmannSubgraphIsomorphism(SubgraphMatcher):
    """Алгоритм Ульмана: поиск с возвратом и матрицей совместимости."""

    def __init__(self, pattern_adj: np.ndarray, target_adj: np.ndarray,
                 use_refinement: bool = True):
        super().__init__(pattern_adj, target_adj)
        self.use_refinement = use_refinement
        self.M0 = None            # начальная матрица совместимости
        self.M0_refined = None    # она же после первого уточнения

    def _search(self):
        self.M0 = self._initial_matrix()
        self.M0_refined = (self._refine_matrix(self.M0.copy())
                            if self.use_refinement else self.M0.copy())
        self._backtrack(self.M0_refined, [], set())

    def _initial_matrix(self) -> np.ndarray:
            """
            Построение начальной матрицы совместимости M0.
            Вершина j целевого графа может соответствовать вершине i шаблона,
            если степень вершины i <= степени вершины j.
            """
            M = np.zeros((self.n, self.m), dtype=int)
            
            # Вычисление степеней вершин
            pattern_degrees = np.sum(self.pattern, axis=1)
            target_degrees = np.sum(self.target, axis=1)
            
            # Заполнение матрицы совместимости
            for i in range(self.n):
                for j in range(self.m):
                    if pattern_degrees[i] <= target_degrees[j]:
                        M[i, j] = 1
                        
            return M
        
    def _refine_matrix(self, M: np.ndarray) -> np.ndarray:
        """
        Процедура уточнения (refinement) матрицы совместимости.
        Проверяет согласованность соседей: если вершина i шаблона связана с x,
        то вершина j целевого графа должна иметь соседа y, который может соответствовать x.
        
        Процесс повторяется итеративно до стабилизации матрицы.
        """
        changed = True
        while changed:
            changed = False
            for i in range(self.n):
                for j in range(self.m):
                    if M[i, j] == 1:
                        # Проверка для каждого соседа вершины i в шаблоне
                        for x in range(self.n):
                            if self.pattern[i, x] == 1:
                                # Ищем соседа y вершины j в целевом графе,
                                # который может соответствовать x
                                found = False
                                for y in range(self.m):
                                    if self.target[j, y] == 1 and M[x, y] == 1:
                                        found = True
                                        break
                                if not found:
                                    M[i, j] = 0
                                    changed = True
                                    break
        return M
        
    def _backtrack(self, M: np.ndarray, mapping: List[int], used_target: Set[int]):
        """
        Рекурсивный поиск с возвратом (backtracking).
        M - текущая матрица совместимости, mapping[i] = j - частичное отображение,
        used_target - занятые вершины целевого графа.
        """
        self.nodes += 1
        if len(mapping) == self.n:
            self.solutions.append(mapping.copy())
            return

        i = len(mapping)

        for j in range(self.m):
            if j in used_target or M[i, j] != 1:
                continue

            if self.use_refinement:
                M_new = M.copy()
                M_new[i, :] = 0
                M_new[:, j] = 0
                M_new[i, j] = 1
                M_new = self._refine_matrix(M_new)
                # у каждой ещё не сопоставленной вершины должен остаться кандидат
                if any(np.sum(M_new[k, :]) == 0 for k in range(i + 1, self.n)):
                    continue
            else:
                # без refinement: проверяем только рёбра к уже сопоставленным вершинам
                if any(self.pattern[i, x] == 1 and self.target[j, mapping[x]] != 1
                       for x in range(i)):
                    continue
                # важно: передаём копию, иначе при возврате матрица окажется
                # испорченной чужой веткой дерева поиска
                M_new = M.copy()

            mapping.append(j)
            used_target.add(j)
            self._backtrack(M_new, mapping, used_target)
            mapping.pop()
            used_target.remove(j)

    def report(self) -> str:
        text = f"Начальная матрица совместимости M0 ({self.n}x{self.m}):\n{self.M0}\n"
        if self.use_refinement:
            text += f"\nМатрица после первого уточнения:\n{self.M0_refined}\n"
        return text

class VF2SubgraphMonomorphism(SubgraphMatcher):
    """
    VF2 для поиска мономорфизмов подграфа (неориентированные графы).
    G1 - целевой граф (target), G2 - шаблон (pattern).
    """

    def __init__(self, pattern_adj: np.ndarray, target_adj: np.ndarray, trace: bool = False):
        super().__init__(pattern_adj, target_adj)
        self.trace_enabled = trace
        self.trace = []     # события поиска (заполняется, только если trace=True)

        # списки соседей: доступ к соседям вершины без просмотра всей строки матрицы
        self.nbrs_pattern = [[int(x) for x in np.nonzero(pattern_adj[i])[0]]
                             for i in range(self.n)]
        self.nbrs_target = [[int(x) for x in np.nonzero(target_adj[j])[0]]
                            for j in range(self.m)]

        # текущее частичное отображение, -1 означает "не сопоставлена"
        self.core_1 = [-1] * self.m     # вершина целевого графа -> вершина шаблона
        self.core_2 = [-1] * self.n     # вершина шаблона -> вершина целевого графа

    def _reset(self):
        self.core_1 = [-1] * self.m
        self.core_2 = [-1] * self.n
        self.trace = []

    def _search(self):
        self._match()

    def _frontier(self):
            """Возвращает (T1, T2): границы в целевом графе и в шаблоне."""
            T1 = [j for j in range(self.m)
                  if self.core_1[j] == -1
                  and any(self.core_1[k] != -1 for k in self.nbrs_target[j])]
            T2 = [i for i in range(self.n)
                  if self.core_2[i] == -1
                  and any(self.core_2[k] != -1 for k in self.nbrs_pattern[i])]
            return T1, T2
    
    def _candidate_pairs(self):
        """
        Возвращает список пар (j, i): j - вершина целевого графа (G1),
        i - вершина шаблона (G2). Вершина i в состоянии всегда одна.
        """
        unmatched = [i for i in range(self.n) if self.core_2[i] == -1]
        if not unmatched:
            return []
        T1, T2 = self._frontier()
        if T2:
            i = min(T2)
            return [(j, i) for j in T1]
        i = min(unmatched)
        return [(j, i) for j in range(self.m) if self.core_1[j] == -1]
    
    def _reject_reason(self, j, i, T1, T2):
        """
        Номер правила, по которому пара (j, i) отклонена, или None, если допустима.
        j - вершина целевого графа, i - вершина шаблона, T1, T2 - границы.
        """
        # правило 1: рёбра шаблона к уже сопоставленным вершинам есть в целевом графе
        for k in self.nbrs_pattern[i]:
            if self.core_2[k] != -1:
                if self.target[j, self.core_2[k]] != 1:
                    return 1

        new2 = [k for k in self.nbrs_pattern[i] if self.core_2[k] == -1]
        new1 = [k for k in self.nbrs_target[j] if self.core_1[k] == -1]

        # правило 2 (Rin/Rout): соседи из границы шаблона должны поместиться в границу цели
        if sum(1 for k in new2 if k in T2) > sum(1 for k in new1 if k in T1):
            return 2

        # правило 3: всем несопоставленным соседям нужно место.
        # Это корректная для мономорфизма форма look-ahead проверки Rnew:
        # классический Rnew (сравнение соседей вне границы) верен только
        # для изоморфизма (n = m), где требуется биекция.
        if len(new2) > len(new1):
            return 3

        return None
    
    def _match(self, depth=0):
        """Рекурсивное расширение частичного отображения."""
        self.nodes += 1

        if self.trace_enabled:
            T1, T2 = self._frontier()
            mapped = {i: j for i, j in enumerate(self.core_2) if j != -1}
            self.trace.append(("state", depth, mapped, T1, T2))

        # все вершины шаблона сопоставлены: найдено решение
        if -1 not in self.core_2:
            self.solutions.append(list(self.core_2))
            if self.trace_enabled:
                self.trace.append(("solution", depth))
            return

        T1, T2 = self._frontier()
        T1s, T2s = set(T1), set(T2)

        for j, i in self._candidate_pairs():
            reason = self._reject_reason(j, i, T1s, T2s)
            if self.trace_enabled:
                self.trace.append(("pair", depth, j, i, reason))
            if reason is None:
                self.core_1[j] = i
                self.core_2[i] = j
                self._match(depth + 1)
                self.core_1[j] = -1
                self.core_2[i] = -1
                if self.trace_enabled:
                    self.trace.append(("back", depth))


class PlotnikovIsomorphism(SubgraphMatcher):
    """
    Алгоритм полиномиального времени (по А.Д. Плотникову): проверка
    изоморфизма графов одинакового размера через сравнение структурных
    характеристик вершин и их положения в графе.

    Применим только когда n == m (число вершин шаблона равно числу вершин
    целевого графа). Для n < m алгоритм неприменим — задача подграфа
    сводится к задаче изоморфизма только при равных размерах.

    Идея (см. раздел 4.3):
    - сначала проверяются необходимые условия: совпадение числа рёбер
      и степенных последовательностей графов;
    - для выбранной вершины строится вспомогательный ориентированный граф:
      вершины распределяются по уровням расстояний от неё, рёбра между
      уровнями превращаются в направленные дуги (от корня), рёбра внутри
      одного уровня — в двунаправленные;
    - характеристикой вершины служит пара отсортированных векторов:
      входной (уровни вершин, из которых в неё приходят дуги) и выходной
      (уровни вершин, в которые из неё идут дуги);
    - вершина первого графа сопоставляется вершине второго с той же
      характеристикой при равных мультимножествах характеристик всех вершин;
      сопоставленные вершины удаляются из обоих графов, процесс повторяется
      для оставшихся вершин;
    - если сопоставить все вершины удалось — графы изоморфны, иначе — нет.

    Вырожденные случаи (регулярные графы, у которых характеристики вершин
    совпадают) обрабатываются возвратами при выборе кандидата, а найденное
    полное соответствие проверяется сохранением рёбер на исходных графах:
    ложных «изоморфизмов» алгоритм не возвращает.
    """

    def __init__(self, pattern_adj: np.ndarray, target_adj: np.ndarray):
        super().__init__(pattern_adj, target_adj)
        self.applicable = (self.n == self.m)   # алгоритм работает только для равных размеров
        self.pairs = []                        # итоговое сопоставление вершин (шаблон -> цель)
        self.basic_checks_passed = None        # исход необходимых условий (число рёбер, степени)

    def _reset(self):
        self.pairs = []
        self.basic_checks_passed = None

    @staticmethod
    def _edge_count(adj: np.ndarray) -> int:
        return int(np.sum(adj)) // 2

    def _search(self):
        if not self.applicable:
            return                      # графы разного размера: алгоритм неприменим

        # необходимые условия изоморфизма: число рёбер и степенные последовательности
        deg_p = sorted(int(x) for x in np.sum(self.pattern, axis=1))
        deg_t = sorted(int(x) for x in np.sum(self.target, axis=1))
        self.basic_checks_passed = (self._edge_count(self.pattern) == self._edge_count(self.target)
                                    and deg_p == deg_t)
        if not self.basic_checks_passed:
            return                      # необходимые условия не выполнены: не изоморфны

        # итеративное сопоставление с удалением пар из обоих графов
        self._run(tuple(range(self.n)), tuple(range(self.m)), {})

    def _levels_and_chars(self, adj: np.ndarray, vertices, root: int):
        """
        Вспомогательный ориентированный граф для вершины root на множестве
        vertices: уровни по расстоянию от root (обход в ширину), недостижимые
        вершины получают уровень n+1. Возвращает характеристики всех вершин:
        (отсортированный входной вектор, отсортированный выходной вектор),
        где входной собирает уровни соседей не выше своего, выходной — не ниже.
        """
        S = set(vertices)
        INF = adj.shape[0] + 1

        level = {root: 0}
        frontier = [root]
        cur = 1
        while frontier:
            nxt = []
            for x in frontier:
                for y in range(adj.shape[0]):
                    if adj[x, y] == 1 and y in S and y not in level:
                        level[y] = cur
                        nxt.append(y)
            frontier = nxt
            cur += 1

        chars = {}
        for w in S:
            lw = level.get(w, INF)
            in_vec, out_vec = [], []
            for x in range(adj.shape[0]):
                if adj[w, x] == 1 and x in S:
                    lx = level.get(x, INF)
                    if lx <= lw:
                        in_vec.append(lx)    # дуга x -> w
                    if lx >= lw:
                        out_vec.append(lx)   # дуга w -> x
            chars[w] = (tuple(sorted(in_vec)), tuple(sorted(out_vec)))
        return chars

    def _run(self, rem_p, rem_t, mapping):
        """
        Один шаг итеративного сопоставления: для первой вершины остатка шаблона
        строится вспомогательный граф, перебираются кандидаты из остатка целевого
        графа; при совпадении характеристик пара удаляется из обоих графов.
        Возвраты при выборе кандидата покрывают вырожденные случаи.
        """
        self.nodes += 1
        if not rem_p:
            if self._verify(mapping):
                self.solutions.append([mapping[i] for i in range(self.n)])
                self.pairs = [(i, mapping[i]) for i in range(self.n)]
            return

        v = rem_p[0]
        chars_p = self._levels_and_chars(self.pattern, rem_p, v)
        root_char = chars_p[v]
        multiset_p = sorted(chars_p.values())

        for u in rem_t:
            chars_t = self._levels_and_chars(self.target, rem_t, u)
            if chars_t[u] != root_char:
                continue
            if sorted(chars_t.values()) != multiset_p:
                continue
            # рёбра к уже сопоставленным вершинам должны совпадать в обе стороны
            if any((self.pattern[v, x] == 1) != (self.target[u, mapping[x]] == 1)
                   for x in mapping):
                continue
            mapping[v] = u
            self._run(rem_p[1:], tuple(x for x in rem_t if x != u), mapping)
            del mapping[v]

    def _verify(self, mapping) -> bool:
        """
        Проверка найденного соответствия на исходных графах.
        Инъективность обеспечена построением; число рёбер проверено заранее,
        поэтому достаточно сохранения рёбер шаблона — тогда это изоморфизм.
        """
        if len(set(mapping.values())) != self.n:
            return False
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if self.pattern[i, j] == 1 and self.target[mapping[i], mapping[j]] != 1:
                    return False
        return True

    def report(self) -> str:
        if not self.applicable:
            return (f"Алгоритм неприменим: число вершин шаблона ({self.n}) "
                    f"не равно числу вершин целевого графа ({self.m}).\n")
        text = f"Число рёбер: шаблон {self._edge_count(self.pattern)}, " \
               f"целевой граф {self._edge_count(self.target)}\n"
        deg_p = sorted(int(x) for x in np.sum(self.pattern, axis=1))
        deg_t = sorted(int(x) for x in np.sum(self.target, axis=1))
        text += f"Степенные последовательности совпадают: {'да' if deg_p == deg_t else 'нет'}\n"
        if self.solutions:
            pairs = ", ".join(f"{i}→{j}" for i, j in self.pairs)
            text += f"Сопоставленные пары вершин: {pairs}\n"
        return text
