import streamlit as st
import subprocess
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict
import networkx as nkx
from io import StringIO

st.set_page_config(page_title="Анализ цепно-рекуррентного множества", layout="wide")
st.title("Анализ цепно-рекуррентного множества и каноническая сортировка")

# --- ИСПРАВЛЕННЫЙ Алгоритм канонической сортировки (как в ap.py) ---
def build_graph(df):
    """Строит граф из матрицы смежности"""
    return {v: [u for u in df.columns if df.loc[v, u]] for v in df.index}

def transpose_graph(graph):
    gt = defaultdict(list)
    for v in graph:
        for u in graph[v]:
            gt[u].append(v)
    for v in graph:
        gt.setdefault(v, [])
    return gt

def dfs_time(graph):
    visited = set()
    tin, leave = {}, {}
    time = 0
    def dfs(v):
        nonlocal time
        visited.add(v)
        time += 1
        tin[v] = time
        for u in graph[v]:
            if u not in visited:
                dfs(u)
        time += 1
        leave[v] = time
    for v in graph:
        if v not in visited:
            dfs(v)
    return tin, leave

def canonical_numbering(df):
    """Каноническая нумерация вершин графа (исправленный алгоритм)"""
    graph = build_graph(df)
    gt = transpose_graph(graph)
    tin, leave = dfs_time(graph)
    vertices = sorted(graph.keys(), key=lambda x: leave[x], reverse=True)
    remaining, no, numbering, components = set(vertices), 0, {}, []

    while remaining:
        v = max(remaining, key=lambda x: leave[x])
        has_incoming = any(v in graph[w] for w in remaining if w != v)
        comp = [v] if not has_incoming else []
        if not comp:
            stack, visited_t = [v], set()
            while stack:
                x = stack.pop()
                if x not in visited_t:
                    visited_t.add(x)
                    comp.append(x)
                    for y in gt[x]:
                        if y in remaining and y not in visited_t:
                            stack.append(y)
        for u in comp:
            no += 1
            numbering[u] = no
        components.append(comp)
        for u in comp:
            remaining.remove(u)
            graph.pop(u, None)
            gt.pop(u, None)
        for u in graph:
            graph[u] = [x for x in graph[u] if x in remaining]
        for u in gt:
            gt[u] = [x for x in gt[u] if x in remaining]

    order = sorted(numbering.keys(), key=lambda x: numbering[x])
    canon = df.loc[order, order].copy()
    return numbering, components, canon, tin, leave

# --- Визуализация для маленьких графов (до 20 вершин) ---
def draw_graph(df, title="Граф"):
    G = nkx.DiGraph()
    for i in df.index:
        for j in df.columns:
            if df.loc[i, j] == 1:
                G.add_edge(i, j)
    pos = nkx.circular_layout(G)
    plt.figure(figsize=(6, 6))
    nkx.draw(G, pos, with_labels=True, node_color="#E6E6FA", node_size=700, 
            arrowsize=20, font_size=10, edgecolors="black")
    nkx.draw_networkx_edge_labels(G, pos, edge_labels={(u, v): "→" for u, v in G.edges()}, font_color="gray")
    plt.title(title)
    plt.axis("off")
    st.pyplot(plt)

def draw_matrix(matrix, title="Матрица"):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.matshow(matrix.values, cmap="Purples", alpha=0.7)
    for (i, j), val in np.ndenumerate(matrix.values):
        ax.text(j, i, int(val), ha='center', va='center', color='black', fontsize=12)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    plt.title(title)
    st.pyplot(fig)

# --- Визуализация для больших графов (сжатая версия) ---
def draw_compressed_matrix(matrix, components, title="Сжатая матрица"):
    """Рисует сжатую матрицу с цветами по компонентам для больших графов"""
    n = len(matrix)
    
    # Создаем маппинг вершин к компонентам
    vertex_to_component = {}
    for comp_id, comp in enumerate(components):
        for vertex in comp:
            vertex_to_component[vertex] = comp_id
    
    # Создаем цветовую карту для компонент
    n_components = len(components)
    colors = plt.cm.Set3(np.linspace(0, 1, n_components))
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Создаем матрицу цветов
    color_matrix = np.ones((n, n, 3))  # белый по умолчанию
    
    for i, v_i in enumerate(matrix.index):
        comp_id = vertex_to_component[v_i]
        color = colors[comp_id]
        for j, v_j in enumerate(matrix.columns):
            if matrix.iloc[i, j] == 1:
                color_matrix[i, j] = color[:3]  # RGB компоненты
    
    ax.imshow(color_matrix, interpolation='none')
    
    # Добавляем разделители компонент
    current_idx = 0
    for comp in components:
        comp_size = len(comp)
        if current_idx > 0:
            ax.axhline(current_idx - 0.5, color='red', linewidth=2)
            ax.axvline(current_idx - 0.5, color='red', linewidth=2)
        current_idx += comp_size
    
    # Добавляем последнюю линию
    ax.axhline(current_idx - 0.5, color='red', linewidth=2)
    ax.axvline(current_idx - 0.5, color='red', linewidth=2)
    
    # Настройка подписей осей - только границы компонент
    boundaries = [0]
    labels = []
    current = 0
    for i, comp in enumerate(components):
        current += len(comp)
        boundaries.append(current)
        if len(comp) > 0:
            # Подписываем начало и конец компоненты
            start_idx = boundaries[-2]
            end_idx = boundaries[-1] - 1
            if end_idx - start_idx > 1:  # Если компонента имеет больше 1 вершины
                labels.append(f"{start_idx}-{end_idx}\n(C{i+1})")
            else:
                labels.append(f"{start_idx}\n(C{i+1})")
    
    # Устанавливаем метки в середине каждого блока
    midpoints = [(boundaries[i] + boundaries[i+1]) / 2 for i in range(len(boundaries)-1)]
    ax.set_xticks(midpoints)
    ax.set_yticks(midpoints)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels)
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Вершины (сгруппированы по компонентам)")
    ax.set_ylabel("Вершины (сгруппированы по компонентам)")
    
    # Легенда
    from matplotlib.patches import Patch
    legend_elements = [Patch(color=colors[i], label=f'Компонента {i+1}') 
                      for i in range(n_components)]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    st.pyplot(fig)

def draw_component_blocks(components, adjacency_matrix, title="Блоки компонент"):
    """Визуализация отдельных блоков компонент"""
    n_components = len(components)
    
    if n_components == 0:
        st.warning("Нет компонент для отображения")
        return
    
    # Создаем матрицу связности между компонентами
    comp_adjacency = np.zeros((n_components, n_components))
    
    for i, comp_i in enumerate(components):
        for j, comp_j in enumerate(components):
            has_connection = False
            for v1 in comp_i:
                for v2 in comp_j:
                    # Получаем индексы вершин в матрице смежности
                    idx1 = list(adjacency_matrix.index).index(v1)
                    idx2 = list(adjacency_matrix.columns).index(v2)
                    if adjacency_matrix.iloc[idx1, idx2] == 1:
                        has_connection = True
                        break
                if has_connection:
                    break
            comp_adjacency[i, j] = 1 if has_connection else 0
    
    # Визуализация
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, n_components))
    
    # Создаем цветную матрицу
    color_matrix = np.zeros((n_components, n_components, 3))
    for i in range(n_components):
        for j in range(n_components):
            if comp_adjacency[i, j] == 1:
                color_matrix[i, j] = colors[i][:3]  # цвет строки
            else:
                color_matrix[i, j] = [1, 1, 1]  # белый
    
    im = ax.imshow(color_matrix, interpolation='none')
    
    # Добавляем значения
    for i in range(n_components):
        for j in range(n_components):
            color = 'white' if comp_adjacency[i, j] == 1 else 'black'
            ax.text(j, i, int(comp_adjacency[i, j]), ha='center', va='center', 
                   color=color, fontsize=14, fontweight='bold')
    
    ax.set_xticks(range(n_components))
    ax.set_yticks(range(n_components))
    ax.set_xticklabels([f'C{i+1}' for i in range(n_components)])
    ax.set_yticklabels([f'C{i+1}' for i in range(n_components)])
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Сетка
    ax.set_xticks(np.arange(-0.5, n_components, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_components, 1), minor=True)
    ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5)
    
    st.pyplot(fig)

# --- Интерфейс для цепно-рекуррентного множества ---
st.header("Параметры системы")

col1, col2, col3 = st.columns(3)

with col1:
    system = st.selectbox("Система", ["henon", "ikeda", "julia", "system"])
    a = st.number_input("Параметр a", value=1.4)
    b = st.number_input("Параметр b", value=0.3)
    samples = st.number_input("Количество точек выборки", min_value=1, value=3)

with col2:
    xmin = st.number_input("xmin", value=-2.0)
    xmax = st.number_input("xmax", value=2.0)
    ymin = st.number_input("ymin", value=-2.0)
    ymax = st.number_input("ymax", value=2.0)

with col3:
    nx = st.number_input("nx", value=60, min_value=10)
    ny = st.number_input("ny", value=60, min_value=10)
    iterations = st.number_input("Количество итераций уточнения", min_value=1, value=2)
    run_analysis = st.button("Вычислить цепно-рекуррентное множество")

# --- Основной блок анализа ---
if run_analysis:
    st.cache_data.clear()
    
    with st.spinner("Вычисляется цепно-рекуррентное множество..."):
        try:
            # Запуск C++ программы
            cmd = [
                "./main",
                system, str(a), str(b),
                str(xmin), str(xmax),
                str(ymin), str(ymax),
                str(nx), str(ny),
                str(samples), str(iterations)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)

            nx_final, ny_final = data["nx"], data["ny"]
            recurrent_cells = set(data["recurrent_cells"])
            adjacency = data["adjacency_matrix"]
            components = data["components"]
            
            # Фильтруем компоненты, оставляя только те, что содержат рекуррентные ячейки
            recurrent_components = []
            for comp in components:
                recurrent_comp = [cell for cell in comp if cell in recurrent_cells]
                if recurrent_comp:  # только непустые компоненты
                    recurrent_components.append(recurrent_comp)
            
            # Создаем сетку для визуализации ЦРМ
            grid = np.zeros((nx_final, ny_final))
            component_grid = np.full((nx_final, ny_final), -1)
            
            # Сопоставляем ячейки с компонентами
            cell_to_component = {}
            for comp_id, component in enumerate(recurrent_components):
                for cell in component:
                    cell_to_component[cell] = comp_id
            
            # Заполняем сетки
            for cell in recurrent_cells:
                i = cell // ny_final
                j = cell % ny_final
                if 0 <= i < nx_final and 0 <= j < ny_final:
                    grid[i, j] = 1
                    component_grid[i, j] = cell_to_component.get(cell, -1)
            
            # Визуализация цепно-рекуррентного множества
            st.header("Визуализация цепно-рекуррентного множества")
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Левая панель: бинарное представление
            im1 = ax1.imshow(grid.T, origin="lower", cmap="Purples",
                           extent=[xmin, xmax, ymin, ymax], interpolation="none")
            ax1.set_title("Цепно-рекуррентное множество (бинарное)")
            ax1.set_xlabel("x")
            ax1.set_ylabel("y")
            
            # Правая панель: раскраска по компонентам
            if recurrent_components:
                cmap = plt.cm.Set3
                max_comp = max(cell_to_component.values()) if cell_to_component else 0
                
                # Маска для нерекуррентных ячеек
                masked_grid = np.ma.masked_where(component_grid == -1, component_grid)
                
                im2 = ax2.imshow(masked_grid.T, origin="lower", cmap=cmap,
                               extent=[xmin, xmax, ymin, ymax], interpolation="none")
                ax2.set_title("Цепно-рекуррентное множество по компонентам")
                ax2.set_xlabel("x")
                ax2.set_ylabel("y")
                
                # Добавляем цветовую легенду для компонент
                from matplotlib.patches import Patch
                legend_elements = [Patch(color=cmap(i/(max_comp+1)), label=f'Компонента {i+1}') 
                                 for i in range(max_comp + 1)]
                ax2.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
            else:
                ax2.imshow(grid.T, origin="lower", cmap="Purples",
                          extent=[xmin, xmax, ymin, ymax], interpolation="none")
                ax2.set_title("Цепно-рекуррентное множество (нет компонент)")
                ax2.set_xlabel("x")
                ax2.set_ylabel("y")
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
            # --- Анализ матрицы смежности ---
            st.header("Анализ матрицы смежности символического образа")
            
            # Создаем матрицу смежности только для рекуррентных ячеек
            recurrent_vertices = sorted(recurrent_cells)
            n_recurrent = len(recurrent_vertices)
            
            if n_recurrent == 0:
                st.warning("Не найдено рекуррентных ячеек для анализа")
            else:
                # Создаем матрицу смежности для рекуррентных ячеек
                recurrent_adj = np.zeros((n_recurrent, n_recurrent))
                vertex_to_idx = {v: i for i, v in enumerate(recurrent_vertices)}
                
                for i, v1 in enumerate(recurrent_vertices):
                    for j, v2 in enumerate(recurrent_vertices):
                        recurrent_adj[i, j] = adjacency[v1][v2]
                
                # Создаем DataFrame для алгоритма канонической сортировки
                vertex_names = [f"Cell_{v}" for v in recurrent_vertices]
                df_adj = pd.DataFrame(
                    recurrent_adj,
                    index=vertex_names,
                    columns=vertex_names
                )
                
                # Применяем каноническую сортировку (исправленный алгоритм)
                numbering, scc_components, canon_df, tin, leave = canonical_numbering(df_adj)
                
                # --- Визуализация результатов сортировки ---
                st.subheader("Каноническая сортировка матрицы смежности")
                
                n_vertices = len(df_adj)
                
                if n_vertices <= 20:
                    # Детальная визуализация для маленьких графов
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Исходный граф**")
                        draw_graph(df_adj)
                        st.write("**Исходная матрица**")
                        draw_matrix(df_adj)
                    with col2:
                        st.write("**Канонический граф**")
                        draw_graph(canon_df)
                        st.write("**Каноническая матрица**")
                        draw_matrix(canon_df)
                else:
                    # Сжатая визуализация для больших графов
                    st.write("**Исходная матрица смежности (сжатая):**")
                    draw_compressed_matrix(df_adj, scc_components, "Исходная матрица смежности")
                    
                    st.write("**Каноническая матрица смежности (сжатая):**")
                    draw_compressed_matrix(canon_df, scc_components, "Каноническая матрица смежности")
                
                # Визуализация блоков компонент
                if scc_components:
                    st.subheader("Блоки компонент сильной связности")
                    draw_component_blocks(scc_components, df_adj, "Матрица связности между компонентами")
                
                # Информация о компонентах
                st.subheader("Компоненты сильной связности")
                
                comp_info = []
                for comp_id, component in enumerate(scc_components):
                    comp_info.append({
                        'Компонента': comp_id + 1,
                        'Размер': len(component),
                        'Вершины': ', '.join(sorted(component)[:5]) + ("..." if len(component) > 5 else "")
                    })
                
                if comp_info:
                    comp_df = pd.DataFrame(comp_info)
                    st.dataframe(comp_df)
                
                # Детальная информация
                st.subheader("Детальная информация")
                
                total_cells = nx_final * ny_final
                recurrent_percentage = len(recurrent_cells) / total_cells * 100
                
                col_info1, col_info2, col_info3 = st.columns(3)
                
                with col_info1:
                    st.metric("Общее количество ячеек", total_cells)
                    st.metric("Рекуррентных ячеек", len(recurrent_cells))
                
                with col_info2:
                    st.metric("Процент рекуррентных", f"{recurrent_percentage:.2f}%")
                    st.metric("Компонент сильной связности", len(scc_components))
                
                with col_info3:
                    nontrivial_comps = len([c for c in scc_components if len(c) > 1])
                    st.metric("Нетривиальных компонент", nontrivial_comps)
                    max_comp_size = max([len(c) for c in scc_components]) if scc_components else 0
                    st.metric("Максимальный размер компоненты", max_comp_size)

        except subprocess.CalledProcessError as e:
            st.error("Ошибка при выполнении C++ программы")
            st.text(f"Статус: {e.returncode}")
            st.text(f"Stderr: {e.stderr}")
        except FileNotFoundError:
            st.error("C++ программа не найдена. Убедитесь, что программа 'main2' скомпилирована и доступна.")
        except Exception as e:
            st.error(f"Ошибка: {e}")
            import traceback
            st.text(traceback.format_exc())

# --- Дополнительная секция для ручного ввода матрицы ---
st.header("Ручной ввод матрицы для тестирования")

manual_matrix = st.text_area("Введите матрицу смежности (0 и 1 через запятую, строки через новую строку):", 
                           height=150, key="manual_matrix")

if st.button("Анализировать ручную матрицу") and manual_matrix.strip():
    try:
        # Читаем матрицу
        rows = manual_matrix.strip().split('\n')
        data = []
        for row in rows:
            data.append([int(x.strip()) for x in row.split(',')])
        
        # Создаем DataFrame
        n_manual = len(data)
        df_manual = pd.DataFrame(data)
        df_manual.index = df_manual.columns = [f"V{i+1}" for i in range(n_manual)]
        
        st.write("Введенная матрица смежности:")
        st.dataframe(df_manual)
        
        # Применяем каноническую сортировку
        numbering_manual, components_manual, canon_manual, tin_manual, leave_manual = canonical_numbering(df_manual)
        
        # Визуализация
        if n_manual <= 20:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Исходный граф")
                draw_graph(df_manual)
                st.subheader("Исходная матрица")
                draw_matrix(df_manual)
            with col2:
                st.subheader("Канонический граф")
                draw_graph(canon_manual)
                st.subheader("Каноническая матрица")
                draw_matrix(canon_manual)
        else:
            st.subheader("Исходная матрица (сжатая)")
            draw_compressed_matrix(df_manual, components_manual, "Исходная матрица")
            st.subheader("Каноническая матрица (сжатая)")
            draw_compressed_matrix(canon_manual, components_manual, "Каноническая матрица")
        
        st.subheader("Компоненты сильной связности")
        for i, comp in enumerate(components_manual, 1):
            st.write(f"**Компонента {i}**: {comp}")
            
        st.subheader("Каноническая нумерация вершин")
        numbering_df = pd.DataFrame(list(numbering_manual.items()), columns=['Вершина', 'Номер'])
        numbering_df = numbering_df.sort_values('Номер')
        st.dataframe(numbering_df)
        
    except Exception as e:
        st.error(f"Ошибка при обработке матрицы: {e}")
        st.text("Убедитесь, что матрица введена правильно: числа 0 и 1, разделенные запятыми")
