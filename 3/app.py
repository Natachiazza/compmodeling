import streamlit as st
import subprocess
import json
import matplotlib.pyplot as plt
import numpy as np
import tempfile
import os

st.set_page_config(page_title="Аттракторы", layout="wide")
st.title("Аттракторы и области притяжения ")

# ====== Параметры системы ======
col1, col2, col3 = st.columns(3)

with col1:
    system = st.selectbox("Система", ["henon", "duffing", "custom"])
    x_f = st.text_input("x_{n+1} =", value="x*(a - x**2) + y")
    y_f = st.text_input("y_{n+1} =", value="b*x")
    a = st.number_input("Параметр a", value=1.4, step=0.01)
    b = st.number_input("Параметр b", value=0.3, step=0.01)

with col2:
    xmin = st.number_input("xmin", value=-1.5)
    xmax = st.number_input("xmax", value=1.5)
    ymin = st.number_input("ymin", value=-1.5)
    ymax = st.number_input("ymax", value=1.5)

with col3:
    nx = st.number_input("Ячеек по x", value=50, step=10)
    ny = st.number_input("Ячеек по y", value=50, step=10)
    samples = st.number_input("Точек в ячейке", value=3)
    max_iter = st.number_input("Макс. итераций", value=6)
    min_d = st.number_input("Мин. размер ячейки", value=0.002)

# ====== Custom система ======


# ====== Запуск ======
if st.button(" Вычислить"):
    with st.spinner("Вычисляется..."):
        try:
            cmd = [
                "./main",  
                system, str(a), str(b),
                str(xmin), str(xmax),
                str(ymin), str(ymax),
                str(nx), str(ny),
                str(samples), str(max_iter), str(min_d)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)

        except subprocess.CalledProcessError as e:
            st.error(f"Ошибка выполнения: {e.stderr}")
            st.stop()
        except json.JSONDecodeError:
            st.error("Ошибка: невозможно разобрать JSON-вывод.")
            st.text(result.stdout)
            st.stop()

    # ====== Визуализация ======
    st.success(" Вычисление завершено")
    st.write(f"**Итераций:** {data['meta']['iterations']}, **время:** {data['meta']['time_ms']} мс, **ячейки:** {data['meta']['n_cells']}")

# ====== Быстрая визуализация ======
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title("Аттракторы и области притяжения")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

# --- Создаем поле ячеек ---
    nx_final = int(np.sqrt(data["meta"]["n_cells"]))
    ny_final = nx_final  # квадратная сетка
    grid = np.zeros((ny_final, nx_final))

# пометим области притяжения серым
    for region in data.get("regions", []):
        xs = np.array(region["x"])
        ys = np.array(region["y"])
        ix = np.clip(((xs - xmin) / (xmax - xmin) * nx_final).astype(int), 0, nx_final - 1)
        iy = np.clip(((ys - ymin) / (ymax - ymin) * ny_final).astype(int), 0, ny_final - 1)
        grid[iy, ix] = 0.5  # серый

# --- Аттракторы красным ---
    for a_ in data.get("attractors", []):
        xs = np.array(a_["x"])
        ys = np.array(a_["y"])
        ix = np.clip(((xs - xmin) / (xmax - xmin) * nx_final).astype(int), 0, nx_final - 1)
        iy = np.clip(((ys - ymin) / (ymax - ymin) * ny_final).astype(int), 0, ny_final - 1)
        grid[iy, ix] = 1.0  # красный

# --- Репеллеры синим ---
    for r_ in data.get("repellers", []):
        xs = np.array(r_["x"])
        ys = np.array(r_["y"])
        ix = np.clip(((xs - xmin) / (xmax - xmin) * nx_final).astype(int), 0, nx_final - 1)
        iy = np.clip(((ys - ymin) / (ymax - ymin) * ny_final).astype(int), 0, ny_final - 1)
        grid[iy, ix] = 0.25  # синий

# Отрисовка (быстрая, через массив)
    ax.imshow(
        grid,
        origin="lower",
        extent=[xmin, xmax, ymin, ymax],
        cmap="coolwarm",
        interpolation="nearest",
    )

# легенда вне графика
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color="gray", lw=4, label="Область притяжения"),
        Line2D([0], [0], color="red", lw=4, label="Аттрактор"),
        Line2D([0], [0], color="blue", lw=4, label="Репеллер"),
    ]   
    ax.legend(handles=legend_elems, bbox_to_anchor=(1.05, 1), loc="upper left")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(False)

    st.pyplot(fig, use_container_width=True)