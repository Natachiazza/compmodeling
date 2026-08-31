import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
from io import StringIO
import numpy as np

st.set_page_config(page_title="Каноническая нумерация вершин", layout="wide")
st.title("Каноническая нумерация вершин графа")

# --- Ввод матрицы и примеры ---
st.markdown("### Примеры и ввод матрицы")

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    example_10 = "\n".join([
        "0,1,0,0,1,0,0,0,0,1",
        "1,0,1,0,0,0,0,1,0,0",
        "0,1,0,1,0,0,0,0,1,0",
        "0,0,1,0,0,1,0,0,0,0",
        "1,0,0,0,0,0,1,0,0,0",
        "0,0,0,1,0,0,1,0,1,0",
        "0,0,0,0,1,1,0,0,0,1",
        "0,1,0,0,0,0,0,0,1,0",
        "0,0,1,0,0,1,0,1,0,0",
        "1,0,0,0,0,0,1,0,0,0"
    ])
    st.markdown("**Пример 1: 10×10**")
    example_10_input = st.text_area("", value=example_10, height=150, key="example_10")

with col2:
    example_3 = "0,1,1\n0,0,0\n0,1,1"
    st.markdown("**Пример 2: 3×3**")
    example_3_input = st.text_area("", value=example_3, height=150, key="example_3")

with col3:
    st.markdown("**Ввести вручную:**")
    text_input = st.text_area("Матрица (0 и 1 через запятую)", height=150, key="manual_input")

# --- Выбор источника матрицы ---
df = None
option = st.radio("Способ ввода:", ["Пример 1", "Пример 2", "Ручной ввод"], horizontal=True)

if option == "Пример 1":
    df = pd.read_csv(StringIO(example_10_input), header=None)
elif option == "Пример 2":
    df = pd.read_csv(StringIO(example_3_input), header=None)
elif option == "Ручной ввод":
    if text_input.strip():
        try:
            df = pd.read_csv(StringIO(text_input), header=None)
        except Exception as e:
            st.error(f"Ошибка: {e}")

if df is not None:
    n = len(df)
    df.index = df.columns = [f"V{i+1}" for i in range(n)]
    st.write("Матрица смежности:")
    st.dataframe(df)

# --- Алгоритм (без изменений) ---
def build_graph(df):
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

# --- Визуализация с сиреневыми цветами ---
def draw_graph(df, title="Граф"):
    G = nx.DiGraph()
    for i in df.index:
        for j in df.columns:
            if df.loc[i, j] == 1:
                G.add_edge(i, j)
    pos = nx.circular_layout(G)
    plt.figure(figsize=(4, 4))
    nx.draw(G, pos, with_labels=True, node_color="#E6E6FA", node_size=700, 
            arrowsize=20, font_size=10, edgecolors="black")
    nx.draw_networkx_edge_labels(G, pos, edge_labels={(u, v): "→" for u, v in G.edges()}, font_color="gray")
    plt.title(title)
    plt.axis("off")
    st.pyplot(plt)

def draw_matrix(matrix, title="Матрица"):
    fig, ax = plt.subplots(figsize=(4, 4))
    cmap = plt.cm.magma
    # создаём пастельный вариант: сиреневый оттенок на белом фоне
    ax.matshow(matrix.values, cmap="Purples", alpha=0.7)
    for (i, j), val in np.ndenumerate(matrix.values):
        ax.text(j, i, int(val), ha='center', va='center', color='black', fontsize=12)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    plt.title(title)
    st.pyplot(fig)

# --- Основной блок ---
if df is not None:
    st.divider()
    st.header("Результаты")

    numbering, components, canon_df, tin, leave = canonical_numbering(df)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Исходный граф")
        draw_graph(df)
        st.subheader("Исходная матрица")
        draw_matrix(df)
    with col2:
        st.subheader("Канонический граф")
        draw_graph(canon_df)
        st.subheader("Каноническая матрица")
        draw_matrix(canon_df)

    st.subheader("Временные метки")
    st.dataframe(pd.DataFrame({"tin": tin, "leave": leave}))

    st.subheader("Компоненты сильной связности")
    for i, comp in enumerate(components, 1):
        st.write(f"{i}: {comp}")

    st.subheader("Нумерация вершин")
    st.write(numbering)

    csv = canon_df.to_csv().encode('utf-8')
    st.download_button("Скачать CSV", data=csv, file_name="canonical_matrix.csv", mime="text/csv")
