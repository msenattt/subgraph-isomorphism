import os

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import textwrap

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

# Папка для сохранения рисунков (None — не сохранять, только показывать)
OUTPUT_DIR = "pictures"


def _safe(name):
    """Имя файла без пробелов и спецсимволов."""
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name))


def _save_and_show(fig, filename):
    """Сохраняет фигуру в OUTPUT_DIR и показывает её на экране."""
    if OUTPUT_DIR:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Рисунок сохранён: {path}")
    plt.show()

def print_graph(adj_matrix: np.ndarray, title: str = ""):
    n = adj_matrix.shape[0]
    print(f"{title}")
    print(f"Количество вершин: {n}")
    print("Матрица смежности:")
    for row in adj_matrix:
        print("  ", " ".join(map(str, row)))
    
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if adj_matrix[i, j] == 1:
                edges.append((i, j))
    print(f"Рёбра: {edges}")
    print()

def draw_graph(ax, adj_matrix, node_colors=None, title="", vertex_labels=None,
               title_fontsize=12):
    """
    Отрисовка графа с помощью networkx и matplotlib.
    Параметры:
    - ax: оси matplotlib для отрисовки
    - adj_matrix: матрица смежности графа
    - node_colors: список цветов для вершин (опционально)
    - title: заголовок графика
    - vertex_labels: словарь с метками вершин (опционально)
    """
    G = nx.from_numpy_array(adj_matrix)
    pos = nx.spring_layout(G, seed=42, k=2, iterations=50)
    
    if node_colors is None:
        node_colors = ['lightblue'] * len(G.nodes())
    
    # Отрисовываем граф
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='gray', width=1.5, alpha=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, 
                          node_size=500, edgecolors='black', linewidths=1.5)
    
    if vertex_labels is None:
        vertex_labels = {i: str(i) for i in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=vertex_labels, ax=ax, 
                           font_size=10, font_weight='bold')
    
    ax.set_title(title, fontsize=title_fontsize, fontweight='bold', pad=10)
    ax.axis('off')
    ax.set_frame_on(False)

def visualize_solution(pattern, target, mapping, test_name, test_num, solution_num=1, total_solutions=1):
    """
    Визуализация найденного решения: шаблон, целевой граф и отображение.
    
    Параметры:
    - pattern: матрица смежности шаблона
    - target: матрица смежности целевого графа
    - mapping: отображение вершин шаблона на вершины целевого графа
    - test_name: название теста
    - test_num: номер теста
    - solution_num: номер решения
    - total_solutions: общее количество решений
    """
    n_pattern = pattern.shape[0]
    n_target = target.shape[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    pattern_colors = plt.cm.Set3(np.linspace(0, 1, n_pattern))
    
    draw_graph(ax1, pattern, node_colors=pattern_colors, 
              title=f"Шаблон ({n_pattern} вершин)")
    
    mapping_dict = {i: j for i, j in enumerate(mapping)}
    
    target_colors = ['lightgray'] * n_target
    for i, j in mapping_dict.items():
        target_colors[j] = pattern_colors[i]
    
    target_labels = {}
    for i in range(n_target):
        if i in mapping_dict.values():
            pattern_vertex = [k for k, v in mapping_dict.items() if v == i][0]
            target_labels[i] = f"{i}\n(←{pattern_vertex})"
        else:
            target_labels[i] = str(i)
    
    draw_graph(ax2, target, node_colors=target_colors, 
              title=f"Целевой граф ({n_target} вершин)\nПодсвечено решение {solution_num}/{total_solutions}",
              vertex_labels=target_labels)
    
    mapping_str = ', '.join(f'{i}→{j}' for i, j in enumerate(mapping))
    fig.suptitle(f"Тест {test_num}: {test_name}\nОтображение: {mapping_str}", 
                fontsize=13, fontweight='bold', y=0.98)
    
    plt.subplots_adjust(top=0.82)
    plt.tight_layout(rect=[0, 0, 1, 0.82])
    _save_and_show(fig, f"solution_{_safe(test_num)}_{solution_num}.png")

def visualize_basis_overview(results, algo_name):
    """
    Сводные картинки на алгоритм: по одной фигуре на каждую группу
    (до 4 примеров на фигуру). Каждый пример показан парой графов:
    шаблон слева, целевой граф справа с подсветкой первого решения
    (цвета вершин шаблона перенесены на образы в целевом графе).
    results — список словарей: num, group, desc, pattern, target, mapping
    (первое решение или None), n_solutions, status ("ok"/"no"/"na").
    """
    groups = list(dict.fromkeys(result["group"] for result in results))
    notes = {"ok": lambda r: f"решений: {r['n_solutions']}",
             "no": lambda r: "решений нет",
             "na": lambda r: "неприменим (n < m)"}
    colors_cache = {}
    for group in groups:
        group_results = [r for r in results if r["group"] == group]
        if not group_results:
            continue
        # 2 строки x 2 примера, у каждого примера два графа (шаблон, цель)
        fig, axes = plt.subplots(2, 4, figsize=(5.5 * 4, 5.5 * 2))
        for k, res in enumerate(group_results):
            row, pair = divmod(k, 2)
            ax_p, ax_t = axes[row][2 * pair], axes[row][2 * pair + 1]
            pattern, target, mapping = res["pattern"], res["target"], res["mapping"]
            n_p, n_t = pattern.shape[0], target.shape[0]
            if n_p not in colors_cache:
                colors_cache[n_p] = plt.cm.Set3(np.linspace(0, 1, n_p))
            pattern_colors = colors_cache[n_p]

            desc_short = textwrap.fill(res["desc"], 30)
            draw_graph(ax_p, pattern, node_colors=pattern_colors,
                       title=f"Тест {res['num']}: {desc_short}\nшаблон ({n_p} вершин)",
                       title_fontsize=9)

            target_colors = ["lightgray"] * n_t
            labels = {i: str(i) for i in range(n_t)}
            if mapping is not None:
                for i, j in enumerate(mapping):
                    target_colors[j] = pattern_colors[i]
                    labels[j] = f"{j}\n(←{i})"
            draw_graph(ax_t, target, node_colors=target_colors,
                       title=f"целевой граф ({n_t} вершин): {notes[res['status']](res)}",
                       vertex_labels=labels, title_fontsize=9)
        for k in range(len(group_results), 4):
            row, pair = divmod(k, 2)
            axes[row][2 * pair].axis("off")
            axes[row][2 * pair + 1].axis("off")
        fig.suptitle(f"Группа «{group}» — {algo_name}",
                     fontsize=15, fontweight="bold", y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        _save_and_show(fig, f"overview_{_safe(algo_name)}_{_safe(group)}.png")


def visualize_no_solution(pattern, target, test_name, test_num, note="Решений не найдено"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    draw_graph(ax1, pattern, title=f"Шаблон ({pattern.shape[0]} вершин)")
    draw_graph(ax2, target, title=f"Целевой граф ({target.shape[0]} вершин)\n{note}")
    fig.suptitle(f"Тест {test_num}: {test_name}\n{note}",
                 fontsize=13, fontweight='bold', y=0.98)
    plt.subplots_adjust(top=0.82)
    plt.tight_layout(rect=[0, 0, 1, 0.82])
    _save_and_show(fig, f"no_solution_{_safe(test_num)}.png")
