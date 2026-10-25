import streamlit as st
import subprocess
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.colors as mcolors

st.set_page_config(page_title="Поток максимальной энтропии", layout="wide")
st.title("Вычисление потока максимальной энтропии")

col1, col2, col3 = st.columns(3)

with col1:
    #system = st.selectbox("Система", ["henon", "ikeda", "julia","custom"])
    system_x = st.text_input("x_n+1", value = 'x*x-y*y-a')
    system_y = st.text_input("y_n+1", value = '2*x*y+b')
    a = st.number_input("Параметр a", value=-0.9)
    b = st.number_input("Параметр b", value=0.9)
    samples = st.number_input("Количество точек выборки", min_value=1, value=3)

with col2:
    xmin = st.number_input("xmin", value=-2.0)
    xmax = st.number_input("xmax", value=4.0)
    ymin = st.number_input("ymin", value=-3.0)
    ymax = st.number_input("ymax", value=2.0)

with col3:
    nx = st.number_input("nx", value=60, min_value=10)
    ny = st.number_input("ny", value=60, min_value=10)
    iterations = st.number_input("Количество итераций уточнения", min_value=1, value=2)
    run = st.button("Вычислить поток максимальной энтропии")

if run:
    st.cache_data.clear()
    with st.spinner("Вычисляется поток максимальной энтропии..."):
        try:
            cmd = [
                "./main", system_x, system_y,
                str(a), str(b),
                str(xmin), str(xmax),
                str(ymin), str(ymax),
                str(nx), str(ny),
                str(samples), str(iterations)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)

            nx_, ny_ = data["nx"], data["ny"]
            cells = data["cells"]
            measure = data["measure"]
            coordinates = data["coordinates"]
            entropy = data["entropy"]
            
            # Общее количество ячеек
            total_cells = nx_ * ny_

            st.subheader(f"Метрическая энтропия: {entropy:.6f}")

            # Вычисление размеров ячеек
            dx = (xmax - xmin) / nx_
            dy = (ymax - ymin) / ny_
            
            # Создание 3D графика со столбиками
            fig = plt.figure(figsize=(14, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            # Подготовка данных для столбиков
            # Меняем местами X и Y
            y_coords = [coord[0] for coord in coordinates]  # Бывший X становится Y
            x_coords = [coord[1] for coord in coordinates]  # Бывший Y становится X
            z_coords = measure
            
            # Нормализация мер для цветовой карты
            norm = mcolors.Normalize(vmin=min(measure), vmax=max(measure))
            
            # Создание цветовой карты
            cmap = plt.cm.viridis
            
            # Определение ширины столбиков (узкие столбики)
            bar_width_x = dx * 0.7  # 70% ширины ячейки
            bar_width_y = dy * 0.7  # 70% высоты ячейки
            
            # Рисование столбиков
            for i, (x, y, z) in enumerate(zip(x_coords, y_coords, z_coords)):
                if z > 0:  # Рисуем только ненулевые меры
                    color = cmap(norm(z))
                    
                    # Определение координат углов основания столбика
                    x_corner = x - bar_width_x / 2
                    y_corner = y - bar_width_y / 2
                    
                    # Рисование столбика
                    ax.bar3d(x_corner, y_corner, 0, 
                             bar_width_x, bar_width_y, z, 
                             color=color, alpha=0.8, 
                             edgecolor='none', linewidth=0.1, 
                             zsort='average')
            
            # Меняем подписи осей местами
            ax.set_xlabel('Y')  # Бывшая ось X теперь Y
            ax.set_ylabel('X')  # Бывшая ось Y теперь X
            ax.set_zlabel('Мера')
            ax.set_title(f'Распределение меры максимальной энтропии ({system})')
            
            # Настройка осей (поменяны местами пределы)
            ax.set_xlim(ymin, ymax)  # Для оси X (бывшей Y) используем пределы y
            ax.set_ylim(xmin, xmax)  # Для оси Y (бывшей X) используем пределы x
            ax.set_zlim(0, max(measure) * 1.1)
            
            # Добавление цветовой шкалы
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, shrink=0.5, aspect=5, label='Значение меры')
            
            # Настройка угла обзора
            ax.view_init(elev=30, azim=45)
            
            st.pyplot(fig)
            
            # Дополнительная информация
            st.subheader("Статистика")
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Общее количество ячеек", total_cells)
            with col2:
                st.metric("Активные ячейки", len(cells))
            with col3:
                st.metric("Доля активных ячеек", f"{(len(cells)/total_cells*100):.2f}%")
            with col4:
                st.metric("Минимальная мера", f"{min(measure):.6f}")
            with col5:
                st.metric("Максимальная мера", f"{max(measure):.6f}")
                
            # Дополнительная статистика
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Сумма мер", f"{sum(measure):.6f}")
            with col2:
                st.metric("Средняя мера", f"{np.mean(measure):.6f}")
            with col3:
                st.metric("Медиана мер", f"{np.median(measure):.6f}")
                
            # Дополнительные настройки визуализации
            st.subheader("Настройки визуализации")
            col1, col2 = st.columns(2)
            
            with col1:
                elevation = st.slider("Угол обзора (элевация)", 0, 90, 30)
                azimuth = st.slider("Угол обзора (азимут)", 0, 360, 45)
                
            with col2:
                bar_width_percent = st.slider("Ширина столбиков (% от размера ячейки)", 
                                             10, 100, 70)
                alpha = st.slider("Прозрачность", 0.1, 1.0, 0.8)
            
            # Обновление графика с новыми настройками
            if st.button("Обновить визуализацию"):
                fig_updated = plt.figure(figsize=(14, 10))
                ax_updated = fig_updated.add_subplot(111, projection='3d')
                
                # Обновленные размеры столбиков
                bar_width_x_updated = dx * (bar_width_percent / 100)
                bar_width_y_updated = dy * (bar_width_percent / 100)
                
                # Перерисовка столбиков с новыми настройками
                for i, (x, y, z) in enumerate(zip(x_coords, y_coords, z_coords)):
                    if z > 0:
                        color = cmap(norm(z))
                        x_corner = x - bar_width_x_updated / 2
                        y_corner = y - bar_width_y_updated / 2
                        
                        ax_updated.bar3d(x_corner, y_corner, 0, 
                                        bar_width_x_updated, bar_width_y_updated, z, 
                                        color=color, alpha=alpha, 
                                        edgecolor='none', linewidth=0.1, 
                                        zsort='average')
                
                # Подписи осей (поменяны местами)
                ax_updated.set_xlabel('Y')
                ax_updated.set_ylabel('X')
                ax_updated.set_zlabel('Мера')
                ax_updated.set_title(f'Распределение меры максимальной энтропии ({system})')
                
                # Пределы осей (поменяны местами)
                ax_updated.set_xlim(ymin, ymax)
                ax_updated.set_ylim(xmin, xmax)
                ax_updated.set_zlim(0, max(measure) * 1.1)
                ax_updated.view_init(elev=elevation, azim=azimuth)
                
                # Цветовая шкала
                sm_updated = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                sm_updated.set_array([])
                fig_updated.colorbar(sm_updated, ax=ax_updated, shrink=0.5, aspect=5, label='Значение меры')
                
                st.pyplot(fig_updated)
                
            # Гистограмма распределения мер
            st.subheader("Распределение значений меры")
            fig_hist, ax_hist = plt.subplots(figsize=(10, 6))
            ax_hist.hist(measure, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            ax_hist.set_xlabel('Значение меры')
            ax_hist.set_ylabel('Частота')
            ax_hist.set_title('Гистограмма распределения меры')
            ax_hist.grid(True, alpha=0.3)
            st.pyplot(fig_hist)

        except subprocess.CalledProcessError as e:
            st.error("Ошибка при выполнении программы")
            st.text(e.stderr)
        except Exception as e:
            st.error(f"Ошибка: {e}")