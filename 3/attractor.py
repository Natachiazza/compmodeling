"""
Streamlit-приложение: поиск аттракторов и областей притяжения методом символического образа
(реализация по идеям из книги Осипенко — вычислительная практика моделирования динамических систем)

Функции:
- ввод правой части системы x' = f(x,y), y' = g(x,y) как Python-выражений
- разбиение области на прямоугольную сетку (символы)
- для каждой ячейки берутся точки-репрезентанты, интегрируются на фиксированное время (сдвиг на единицу времени)
- строится матрица допускаемых переходов и ориентированный граф
- находятся сильно связные компоненты (SCC); SCC без выхода => аттракторы символического образа
- вычисляются области притяжения (аппроксимация) по достижимости аттракторов
- визуализация результатов: области притяжения, ячейки-аттракторы, пример траекторий

Запуск: streamlit run attractors_basins_streamlit.py

Зависимости:
- streamlit
- numpy
- matplotlib
- networkx

Пример: Дуффинг (x' = y, y' = x - x**3 - 0.15*y)
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import ListedColormap
from dataclasses import dataclass
import math

# ---- utilities ----
SAFE_NAMES = {k: getattr(math, k) for k in dir(math) if not k.startswith('_')}
SAFE_NAMES.update({
    'np': np,
    'sin': np.sin, 'cos': np.cos, 'tan': np.tan, 'exp': np.exp, 'sqrt': np.sqrt,
    'abs': abs
})

@dataclass
class Grid:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    nx: int
    ny: int

    def cell_centers(self):
        xs = np.linspace(self.xmin, self.xmax, self.nx)
        ys = np.linspace(self.ymin, self.ymax, self.ny)
        X, Y = np.meshgrid(xs, ys, indexing='xy')
        return X, Y

    def point_to_index(self, x, y):
        # map point to integer cell index (row-major)
        if x < self.xmin or x > self.xmax or y < self.ymin or y > self.ymax:
            return None
        ix = int(np.floor((x - self.xmin) / (self.xmax - self.xmin) * (self.nx - 1e-9)))
        iy = int(np.floor((y - self.ymin) / (self.ymax - self.ymin) * (self.ny - 1e-9)))
        if ix < 0 or ix >= self.nx or iy < 0 or iy >= self.ny:
            return None
        return iy * self.nx + ix

    def index_to_cell_center(self, idx):
        ix = idx % self.nx
        iy = idx // self.nx
        xs = np.linspace(self.xmin, self.xmax, self.nx)
        ys = np.linspace(self.ymin, self.ymax, self.ny)
        return xs[ix], ys[iy]

# simple RK4 integrator for vector field of dimension 2

def make_rhs(funx_str, funy_str):
    # returns a function f([x,y]) -> [dx, dy]
    def rhs(t, state):
        x, y = state
        local = {'x': x, 'y': y}
        local.update(SAFE_NAMES)
        dx = eval(funx_str, {}, local)
        dy = eval(funy_str, {}, local)
        return np.array([dx, dy], dtype=float)
    return rhs


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h/2, y + h*k1/2)
    k3 = f(t + h/2, y + h*k2/2)
    k4 = f(t + h, y + h*k3)
    return y + h*(k1 + 2*k2 + 2*k3 + k4)/6


def integrate_point(f, y0, t_end=1.0, dt=0.02):
    t = 0.0
    y = np.array(y0, dtype=float)
    steps = max(1, int(np.ceil(abs(t_end)/dt)))
    h = t_end/steps
    for _ in range(steps):
        y = rk4_step(f, t, y, h)
        t += h
    return y

# Build directed graph of transitions between grid cells

def build_transition_graph(grid: Grid, f, samples_per_cell=3, t_end=1.0, dt=0.02, rng=None):
    if rng is None:
        rng = np.random.default_rng(12345)
    N = grid.nx * grid.ny
    edges = set()
    counts = np.zeros((N, N), dtype=int) if N < 20000 else None
    for iy in range(grid.ny):
        for ix in range(grid.nx):
            idx = iy * grid.nx + ix
            # sample points inside cell
            xs = np.linspace(grid.xmin, grid.xmax, grid.nx)
            ys = np.linspace(grid.ymin, grid.ymax, grid.ny)
            x0 = xs[ix]
            y0 = ys[iy]
            # jitter or take multiple nearby points
            for s in range(samples_per_cell):
                rx = x0 + (rng.random() - 0.5) * (xs[1]-xs[0]) if grid.nx>1 else x0
                ry = y0 + (rng.random() - 0.5) * (ys[1]-ys[0]) if grid.ny>1 else y0
                y_end = integrate_point(f, [rx, ry], t_end=t_end, dt=dt)
                jdx = grid.point_to_index(y_end[0], y_end[1])
                if jdx is None:
                    # if exit domain, skip or mark special
                    continue
                edges.add((idx, jdx))
                if counts is not None:
                    counts[idx, jdx] += 1
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    G.add_edges_from(list(edges))
    return G, counts

# find attractors and basins using SCC decomposition

def find_attractors_and_basins(G: nx.DiGraph):
    sccs = list(nx.strongly_connected_components(G))
    # map node -> component index
    comp_index = {}
    for i, comp in enumerate(sccs):
        for v in comp:
            comp_index[v] = i
    # build component graph
    C = nx.DiGraph()
    C.add_nodes_from(range(len(sccs)))
    for u, v in G.edges():
        cu = comp_index[u]
        cv = comp_index[v]
        if cu != cv:
            C.add_edge(cu, cv)
    # attractors: components with no outgoing edges (sinks) and size>0
    attractor_comps = [i for i in C.nodes() if C.out_degree(i) == 0 and len(sccs[i])>0]
    # for each node, determine which attractor it reaches (if any)
    node_to_attractor = {v: None for v in G.nodes()}
    # reverse component graph for reachability to sinks
    # for each attractor component, mark all components that can reach it
    comp_reach = {i: set() for i in range(len(sccs))}
    for a in attractor_comps:
        # all components that have a path to a
        predecessors = nx.algorithms.dag.ancestors(C, a)
        predecessors.add(a)
        for comp in predecessors:
            comp_reach[comp].add(a)
    # now if component can reach exactly one attractor, assign; if multiple -> ambiguous
    for node in G.nodes():
        comp = comp_index[node]
        reach = comp_reach.get(comp, set())
        if len(reach) == 1:
            node_to_attractor[node] = next(iter(reach))
        elif len(reach) > 1:
            # choose the attractor with shortest path (heuristics)
            best = None
            best_len = None
            for a in reach:
                try:
                    l = nx.shortest_path_length(C, comp, a)
                except nx.NetworkXNoPath:
                    l = np.inf
                if best is None or l < best_len:
                    best = a
                    best_len = l
            node_to_attractor[node] = best
        else:
            node_to_attractor[node] = None
    return {
        'sccs': sccs,
        'comp_graph': C,
        'attractor_comps': attractor_comps,
        'node_to_attractor': node_to_attractor,
        'comp_index': comp_index
    }

# visualization utilities

def plot_basins(grid: Grid, node_to_attractor, sccs, attractor_comps, comp_index, figsize=(6,5)):
    N = grid.nx * grid.ny
    basin_ids = np.full(N, -1, dtype=int)
    for v, a in node_to_attractor.items():
        basin_ids[v] = -1 if a is None else a
    # create 2D array
    arr = basin_ids.reshape((grid.ny, grid.nx))
    cmap = plt.cm.get_cmap('tab20')
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(arr, origin='lower', extent=(grid.xmin, grid.xmax, grid.ymin, grid.ymax), interpolation='nearest')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Аппроксимация областей притяжения (по ячейкам)')

    # overlay attractor cells with black border
    for aidx in attractor_comps:
        comp = sccs[aidx]
        for v in comp:
            cx, cy = grid.index_to_cell_center(v)
            # rectangle boundaries
            dx = (grid.xmax - grid.xmin)/(grid.nx-1) if grid.nx>1 else (grid.xmax-grid.xmin)
            dy = (grid.ymax - grid.ymin)/(grid.ny-1) if grid.ny>1 else (grid.ymax-grid.ymin)
            rect = plt.Rectangle((cx-dx/2, cy-dy/2), dx, dy, fill=False, edgecolor='k', linewidth=1.0)
            ax.add_patch(rect)
    return fig

# ---- Streamlit UI ----

def main():
    st.title('Аттракторы и области притяжения — символический образ (аппроксимация)')
    st.markdown('''
    Введите правую часть системы (2D) как Python-выражения в переменных x и y.
    Пример (Duffing):
    x' = y
    y' = x - x**3 - 0.15*y
    ''')

    with st.expander('Параметры системы и сетки', True):
        col1, col2 = st.columns(2)
        with col1:
            funx = st.text_input("f(x,y) = x'", value='y')
            funy = st.text_input("g(x,y) = y'", value='x - x**3 - 0.15*y')
            t_end = st.number_input('Время сдвига (например 1.0)', value=1.0, format='%.3f')
            dt = st.number_input('Шаг интегратора dt', value=0.02, format='%.4f')
        with col2:
            xmin = st.number_input('xmin', value=-2.0)
            xmax = st.number_input('xmax', value=2.0)
            ymin = st.number_input('ymin', value=-1.5)
            ymax = st.number_input('ymax', value=1.5)
            nx = st.number_input('Число ячеек по x (nx)', min_value=3, max_value=300, value=60)
            ny = st.number_input('Число ячеек по y (ny)', min_value=3, max_value=300, value=45)
            samples = st.number_input('Точек на ячейку (sampling)', min_value=1, max_value=20, value=3)

    run_button = st.button('Построить переходы и найти аттракторы')

    if run_button:
        st.write('Строим сетку и матрицу переходов... это может занять время (особенно при большой nx,ny и samples).')
        grid = Grid(xmin, xmax, ymin, ymax, int(nx), int(ny))
        try:
            f = make_rhs(funx, funy)
        except Exception as e:
            st.error('Ошибка при разборе функций: ' + str(e))
            return
        with st.spinner('Интегрируем представительные точки...'):
            G, counts = build_transition_graph(grid, f, samples_per_cell=int(samples), t_end=float(t_end), dt=float(dt))
        st.success('Переходный граф построен (узлов: %d, ребер: %d)' % (G.number_of_nodes(), G.number_of_edges()))

        st.write('Ищем сильные компоненты и аттракторы...')
        res = find_attractors_and_basins(G)
        attractor_comps = res['attractor_comps']
        sccs = res['sccs']
        node_to_attractor = res['node_to_attractor']
        comp_index = res['comp_index']

        st.write('Найдено %d сильных компонент, из них %d кандидатов-аттракторов (SCC без исходящих ребер).' % (len(sccs), len(attractor_comps)))
        if len(attractor_comps) == 0:
            st.warning('Аттракторы не найдены — увеличьте разрешение сетки или время сдвига.')
        else:
            st.write('Аттракторы (по индексам компонент):', attractor_comps)
            # show sizes
            sizes = {i: len(s) for i, s in enumerate(sccs)}
            st.write('Размеры SCC (component_index: size):')
            st.write(sizes)

        fig = plot_basins(grid, node_to_attractor, sccs, attractor_comps, comp_index)
        st.pyplot(fig)

        # allow user to click a cell to see trajectory
        st.write('Пример траекторий из нескольких ячеек (несколько стартовых точек):')
        n_examples = st.slider('Сколько стартовых точек показать', min_value=1, max_value=8, value=3)
        xs = np.linspace(xmin, xmax, int(nx))
        ys = np.linspace(ymin, ymax, int(ny))
        rng = np.random.default_rng(123456)
        fig2, ax2 = plt.subplots(figsize=(6,5))
        ax2.set_xlim(xmin, xmax)
        ax2.set_ylim(ymin, ymax)
        ax2.set_title('Траектории (интегрирование во времени)')
        for i in range(n_examples):
            sx = rng.uniform(xmin, xmax)
            sy = rng.uniform(ymin, ymax)
            traj = [np.array([sx, sy])]
            t_total = float(t_end) * 40  # интегрируем дольше чтобы увидеть поведение
            dt_tr = float(dt)
            nsteps = int(np.ceil(t_total/dt_tr))
            y = np.array([sx, sy], dtype=float)
            for k in range(nsteps):
                y = rk4_step(f, 0, y, dt_tr)
                traj.append(y.copy())
            traj = np.array(traj)
            ax2.plot(traj[:,0], traj[:,1], alpha=0.9)
            ax2.scatter(traj[0,0], traj[0,1], marker='o')
        st.pyplot(fig2)

        st.info('Готово. Вы можете сохранить изображение или изменить параметры и прогнать снова.')

if __name__ == '__main__':
    main()
