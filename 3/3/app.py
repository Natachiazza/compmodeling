import streamlit as st
import subprocess
import json
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import plotly.graph_objects as go
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm

st.set_page_config(page_title="Аттракторы динамической системы", layout="wide")
st.title("Анализ аттракторов с канонической сортировкой")

# Инициализация session_state
if 'data' not in st.session_state:
    st.session_state.data = None

# ====== Параметры системы ======
st.header("Параметры системы")

col1, col2, col3 = st.columns(3)

with col1:
    system = st.selectbox("Система", ["henon", "duffing", "custom1", "custom2"])
    
    # Поля для ввода формул кастомной системы
    if system == "custom1":
        col_x, col_y = st.columns(2)
        with col_x:
            custom_x = st.text_input("x' = ", "x*(a - x²)", key="custom_x1")
        with col_y:
            custom_y = st.text_input("y' = ", "0.5*y", key="custom_y1")
        st.info(f"x' = {custom_x}\ny' = {custom_y}")
    elif system == "custom2":
        col_x, col_y = st.columns(2)
        with col_x:
            custom_x = st.text_input("x' = ", "x*(1.25 - 0.25*x²)", key="custom_x2")
        with col_y:
            custom_y = st.text_input("y' = ", "0.0", key="custom_y2")
        st.info(f"x' = {custom_x}\ny' = {custom_y}")
    elif system == "henon":
        st.info("x' = 1 - a*x² + y\ny' = b*x")
    elif system == "duffing":
        st.info("Модифицированное отображение Дуффинга")
    
    a = st.number_input("Параметр a", value=1.4, step=0.01)
    b = st.number_input("Параметр b", value=0.3, step=0.01)
    
with col2:
    st.write("**Область построения:**")
    xmin = st.number_input("xmin", value=-2.0)
    xmax = st.number_input("xmax", value=2.0)
    ymin = st.number_input("ymin", value=-2.0)
    ymax = st.number_input("ymax", value=2.0)
    
with col3:
    st.write("**Параметры сетки:**")
    nx = st.slider("Ячеек по x", min_value=10, max_value=100, value=30, step=5)
    ny = st.slider("Ячеек по y", min_value=10, max_value=100, value=30, step=5)
    samples = st.slider("Точек в ячейке", min_value=1, max_value=10, value=3)
    max_iter = st.slider("Итераций уточнения", min_value=1, max_value=3, value=1)
    min_d = 0.01

# ====== Запуск вычислений ======
if st.button("🔄 Вычислить аттракторы", type="primary"):
    with st.spinner("Вычисление канонической сортировки..."):
        try:
            cmd = [
                "./main", system, str(a), str(b),
                str(xmin), str(xmax), str(ymin), str(ymax),
                str(nx), str(ny), str(samples), str(max_iter), "0.01"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)
            st.session_state.data = data
            
        except subprocess.CalledProcessError as e:
            st.error(f"Ошибка выполнения программы: {e.stderr}")
            st.stop()
        except json.JSONDecodeError:
            st.error("Ошибка: невозможно разобрать JSON-вывод.")
            st.text("Вывод программы:")
            st.text(result.stdout[:500])
            st.stop()
        except Exception as e:
            st.error(f"Неизвестная ошибка: {str(e)}")
            st.stop()
    
    if data.get('meta', {}).get('status') != 'ok':
        st.error("Ошибка в вычислениях")
        st.stop()
    
    st.success(f"✅ Найдено {len(data['attractors'])} аттракторов")

# ====== Если данные вычислены ======

    data = st.session_state.data
    n_attractors = len(data['attractors'])
    
    # ====== ВКЛАДКИ ======
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Матрица переходов", 
        "🎯 Аттракторы", 
        "🔢 Нумерация ячеек",
        "📈 Статистика"
    ])
    
    with tab1:
        # ====== МАТРИЦА ПЕРЕХОДОВ ======
        st.header("Матрица переходов в каноническом виде")
        
        if 'transition_matrix' in data and data['transition_matrix']:
            matrix = np.array(data['transition_matrix'])
            n = len(matrix)
            
            # Настройки визуализации
            col_settings1, col_settings2 = st.columns(2)
            
            with col_settings1:
                show_size = st.slider("Показать первых N строк/столбцов", 
                                     min_value=50, max_value=min(500, n), 
                                     value=min(200, n), step=50)
                
                display_mode = st.selectbox(
                    "Режим отображения",
                    ["Тепловая карта", "Двоичная матрица"]
                )
            
            with col_settings2:
                show_blocks = st.checkbox("Показать блоки Π", value=True)
                show_attractors = st.checkbox("Выделить аттракторы", value=True)
            
            # Получаем информацию о компонентах
            comp_info = data.get('canonical_info', {})
            comp_sizes = comp_info.get('component_sizes', [])
            comp_start_idx = comp_info.get('comp_start_idx', [])
            comp_end_idx = comp_info.get('comp_end_idx', [])
            is_return = comp_info.get('is_return', [])
            
            # Находим возвратные компоненты (блоки Π)
            return_comp_indices = [i for i, is_ret in enumerate(is_return) if is_ret]
            
            # ====== ИНТЕРАКТИВНАЯ МАТРИЦА ======
            st.write("#### Интерактивная матрица (можно приближать)")
            
            # Ограничиваем размер для отображения
            display_size = min(show_size, n)
            matrix_display = matrix[:display_size, :display_size]
            
            fig = go.Figure()
            
            if display_mode == "Тепловая карта":
                fig.add_trace(go.Heatmap(
                    z=matrix_display,
                    colorscale=[
                        [0, 'white'],
                        [0.01, 'lightblue'],
                        [1, 'darkblue']
                    ],
                    showscale=True,
                    hoverongaps=False,
                    name="Матрица переходов",
                    zsmooth=False,
                    hoverinfo='z+x+y',
                    text=matrix_display.astype(str),
                    texttemplate="%{text}",
                    textfont={"size": 8}
                ))
            else:
                fig.add_trace(go.Heatmap(
                    z=matrix_display,
                    colorscale=[[0, 'white'], [1, 'black']],
                    showscale=False,
                    hoverongaps=False,
                    name="Матрица переходов",
                    zsmooth=False
                ))
            
            # Добавляем блоки Π (только возвратные)
            if show_blocks and comp_sizes:
                current_idx = 0
                block_counter = 0
                
                for i, size in enumerate(comp_sizes):
                    if current_idx >= display_size:
                        break
                    
                    # Показываем только возвратные блоки
                    if is_return[i] and size > 0:
                        block_end = min(current_idx + size - 1, display_size - 1)
                        if current_idx <= display_size - 1:
                            block_counter += 1
                            
                            # Рисуем прямоугольник для блока
                            fig.add_shape(
                                type="rect",
                                x0=current_idx - 0.5,
                                y0=current_idx - 0.5,
                                x1=block_end + 0.5,
                                y1=block_end + 0.5,
                                line=dict(color="red", width=3),
                                fillcolor="rgba(0,0,0,0)",
                                name=f"Блок Π{block_counter}"
                            )
                            
                            # Подписываем блок
                            if size > 1:
                                fig.add_annotation(
                                    x=current_idx + size/2 - 0.5,
                                    y=current_idx + size/2 - 0.5,
                                    text=f"Π{block_counter}",
                                    showarrow=False,
                                    font=dict(size=10, color="red", family="Arial Black"),
                                    bgcolor="white",
                                    bordercolor="red",
                                    borderwidth=1
                                )
                    
                    current_idx += size
            
            # Выделяем аттракторы L_k = {i ≥ min(j ∈ Π_k)}
            if show_attractors and n_attractors > 0 and return_comp_indices:
                for idx, comp_idx in enumerate(return_comp_indices):
                    if comp_idx < len(comp_start_idx):
                        start = comp_start_idx[comp_idx]
                        if start < display_size:
                            # Аттрактор L_k = все от start до конца
                            fig.add_shape(
                                type="rect",
                                x0=start - 0.5,
                                y0=start - 0.5,
                                x1=display_size - 0.5,
                                y1=display_size - 0.5,
                                line=dict(color="orange", width=2, dash="dot"),
                                fillcolor="rgba(255,165,0,0.1)",
                                name=f"Аттрактор L_{idx+1}"
                            )
                            
                            # Подписываем аттрактор
                            fig.add_annotation(
                                x=start + (display_size - start)/2,
                                y=start + (display_size - start)/2,
                                text=f"L_{idx+1} = {{i ≥ min(j ∈ Π_{idx+1})}}",
                                showarrow=False,
                                font=dict(size=10, color="orange"),
                                bgcolor="white",
                                opacity=0.8
                            )
            
            # Настройки макета
            fig.update_layout(
                title=f"Матрица переходов ({display_size}×{display_size})",
                xaxis_title="Новая нумерация (столбцы)",
                yaxis_title="Новая нумерация (строки)",
                width=800,
                height=800,
                xaxis=dict(
                    constrain="domain",
                    scaleanchor="y",
                    showgrid=True,
                    gridwidth=1,
                    gridcolor='lightgray',
                    dtick=10
                ),
                yaxis=dict(
                    constrain="domain",
                    autorange="reversed",
                    showgrid=True,
                    gridwidth=1,
                    gridcolor='lightgray',
                    dtick=10
                ),
                showlegend=True
            )
            
            # Кнопки для масштабирования
            fig.update_layout(
                updatemenus=[
                    dict(
                        type="buttons",
                        direction="left",
                        buttons=list([
                            dict(
                                args=[{"xaxis.range": [0, display_size-1], 
                                       "yaxis.range": [display_size-1, 0]}],
                                label="Весь вид",
                                method="relayout"
                            ),
                            dict(
                                args=[{"xaxis.range": [0, 50], 
                                       "yaxis.range": [50, 0]}],
                                label="50×50",
                                method="relayout"
                            ),
                            dict(
                                args=[{"xaxis.range": [0, 100], 
                                       "yaxis.range": [100, 0]}],
                                label="100×100",
                                method="relayout"
                            )
                        ]),
                        pad={"r": 10, "t": 10},
                        showactive=True,
                        x=0.1,
                        xanchor="left",
                        y=1.1,
                        yanchor="top"
                    )
                ]
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # ====== УМЕНЬШЕННАЯ МАТРИЦА ======
            st.write("#### Уменьшенная матрица (общий обзор)")
            
            # Создаем уменьшенную версию матрицы
            scale_factor = max(1, n // 200)
            small_matrix = matrix[::scale_factor, ::scale_factor]
            small_size = small_matrix.shape[0]
            
            fig_small, ax_small = plt.subplots(figsize=(10, 10))
            
            im_small = ax_small.imshow(small_matrix, cmap='binary', aspect='auto')
            
            # Добавляем блоки на уменьшенную матрицу
            if show_blocks and comp_sizes:
                current_idx = 0
                block_counter = 0
                
                for i, size in enumerate(comp_sizes):
                    # Конвертируем индексы в масштаб уменьшенной матрицы
                    start_small = current_idx // scale_factor
                    end_small = min((current_idx + size - 1) // scale_factor, small_size - 1)
                    
                    # Показываем только возвратные блоки
                    if is_return[i] and size > 0 and start_small <= small_size - 1:
                        block_counter += 1
                        
                        # Рисуем прямоугольник
                        rect = patches.Rectangle(
                            (start_small - 0.5, start_small - 0.5),
                            max(end_small - start_small + 1, 1),
                            max(end_small - start_small + 1, 1),
                            linewidth=2,
                            edgecolor='red',
                            facecolor='none'
                        )
                        ax_small.add_patch(rect)
                        
                        # Подписываем блок
                        if (end_small - start_small) >= 2:
                            ax_small.text(
                                start_small + (end_small - start_small)/2,
                                start_small + (end_small - start_small)/2,
                                f'Π{block_counter}',
                                ha='center', va='center',
                                fontsize=8, fontweight='bold', color='red',
                                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8)
                            )
                    
                    current_idx += size
            
            ax_small.set_title(f"Уменьшенная матрица (масштаб 1:{scale_factor})")
            ax_small.set_xlabel("Столбцы (сжатые)")
            ax_small.set_ylabel("Строки (сжатые)")
            
            st.pyplot(fig_small)
        
        else:
            st.warning("Матрица переходов не была сохранена (слишком большая)")
            st.info("Уменьшите количество ячеек (nx, ny) для сохранения полной матрицы")
    
    with tab2:
        # ====== ВИЗУАЛИЗАЦИЯ АТТРАКТОРОВ ======
        st.header("Визуализация аттракторов")
        
        if n_attractors == 0:
            st.warning("Аттракторы не найдены")
        else:
            # Получаем параметры сетки
            nx_ = data['grid_info']['nx']
            ny_ = data['grid_info']['ny']
            xmin_ = data['grid_info']['xmin']
            xmax_ = data['grid_info']['xmax']
            ymin_ = data['grid_info']['ymin']
            ymax_ = data['grid_info']['ymax']
            
            # Настройки отображения
            col_mode, col_settings = st.columns([2, 1])
            
            with col_mode:
                display_mode = st.radio(
                    "Режим отображения",
                    ["Все аттракторы на одном графике", 
                     "Каждый аттрактор отдельно",
                     "Аттракторы с областями притяжения",
                     "Вложенность аттракторов"]
                )
            
            with col_settings:
                color_scheme = st.selectbox(
                    "Цветовая схема",
                    ["tab20", "Set3", "rainbow", "viridis"]
                )
            
            # ====== 1. ВСЕ АТТРАКТОРЫ НА ОДНОМ ГРАФИКЕ (со вложенностью) ======
            if display_mode == "Все аттракторы на одном графике":
                st.write("#### Все аттракторы на одном графике (со вложенностью)")
                
                fig_all, ax_all = plt.subplots(figsize=(10, 10))
                
                # Создаем grid для всех аттракторов
                grid_all = np.zeros((nx_, ny_))
                
                # Закрашиваем в порядке вложенности: L₁ содержит L₂, L₂ содержит L₃, ...
                # Каждый последующий аттрактор перезаписывает предыдущий в своей области
                for i in range(n_attractors - 1, -1, -1):  # Идем от последнего к первому
                    if i < len(data['attractors']):
                        for idx in data['attractors'][i]:
                            i_idx = idx // ny_
                            j_idx = idx % ny_
                            if 0 <= i_idx < nx_ and 0 <= j_idx < ny_:
                                grid_all[i_idx, j_idx] = i + 1  # Присваиваем номер аттрактора
                
                # Создаем дискретную цветовую карту
                cmap_all = plt.cm.get_cmap(color_scheme, n_attractors + 1)
                
                im_all = ax_all.imshow(grid_all.T, 
                                      origin='lower',
                                      cmap=cmap_all,
                                      extent=[xmin_, xmax_, ymin_, ymax_],
                                      interpolation='none',
                                      aspect='auto',
                                      vmin=0, vmax=n_attractors)
                
                ax_all.set_xlabel("x")
                ax_all.set_ylabel("y")
                ax_all.set_title(f"Все аттракторы ({n_attractors} шт.)")
                ax_all.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
                
                # Цветовая шкала
                bounds = np.arange(n_attractors + 2)
                norm = BoundaryNorm(bounds, cmap_all.N)
                sm = ScalarMappable(norm=norm, cmap=cmap_all)
                sm.set_array([])
                
                cbar = plt.colorbar(sm, ax=ax_all, ticks=np.arange(n_attractors) + 0.5)
                cbar.set_ticklabels([f'L_{i+1}' for i in range(n_attractors)])
                cbar.set_label('Аттракторы')
                
                st.pyplot(fig_all)
                
                
            # ====== 2. КАЖДЫЙ АТТРАКТОР ОТДЕЛЬНО ======
            elif display_mode == "Каждый аттрактор отдельно":
                st.write("#### Каждый аттрактор на отдельном графике")
                
                # Определяем количество графиков в строке
                cols_per_row = 2
                rows = (n_attractors + cols_per_row - 1) // cols_per_row
                
                fig_sep, axes = plt.subplots(rows, cols_per_row, figsize=(15, 5 * rows))
                
                # Преобразуем axes в плоский массив
                if rows > 1:
                    axes = axes.flatten()
                elif cols_per_row == 1:
                    axes = [axes]
                else:
                    axes = axes
                
                for i in range(n_attractors):
                    if rows > 1:
                        ax = axes[i]
                    else:
                        ax = axes[i] if cols_per_row == 1 else axes[i]
                    
                    # Создаем grid для всего аттрактора L_k = {i ≥ min(j ∈ Π_k)}
                    grid = np.zeros((nx_, ny_))
                    
                    if i < len(data['attractors']):
                        for idx in data['attractors'][i]:
                            i_idx = idx // ny_
                            j_idx = idx % ny_
                            if 0 <= i_idx < nx_ and 0 <= j_idx < ny_:
                                grid[i_idx, j_idx] = 1
                    
                    im = ax.imshow(grid.T, 
                                  origin='lower',
                                  cmap='Reds',
                                  extent=[xmin_, xmax_, ymin_, ymax_],
                                  interpolation='none',
                                  aspect='auto')
                    
                    ax.set_xlabel("x")
                    ax.set_ylabel("y")
                    ax.set_title(f"Аттрактор L_{i+1} = {{i ≥ min(j ∈ Π_{i+1})}}")
                    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
                    
                    # Добавляем информацию о размере
                    n_cells = len(data['attractors'][i])
                    coverage = (n_cells / (nx_ * ny_)) * 100
                    ax.text(0.02, 0.98, f'{n_cells} ячеек ({coverage:.1f}%)', 
                           transform=ax.transAxes, fontsize=9,
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                # Скрываем пустые графики
                if rows > 1:
                    for i in range(n_attractors, len(axes)):
                        axes[i].axis('off')
                
                plt.tight_layout()
                st.pyplot(fig_sep)
                
            # ====== 3. АТТРАКТОРЫ С ОБЛАСТЯМИ ПРИТЯЖЕНИЯ ======
            elif display_mode == "Аттракторы с областями притяжения":
                st.write("#### Аттракторы с областями притяжения")
                
                # Создаем сетку графиков 2x2
                n_to_show = min(4, n_attractors)
                cols = 2
                rows = (n_to_show + cols - 1) // cols
                
                fig_combo, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
                
                if rows > 1:
                    axes = axes.flatten()
                elif cols == 1:
                    axes = [axes]
                else:
                    axes = axes
                
                for i in range(n_to_show):
                    if rows > 1:
                        ax = axes[i]
                    else:
                        ax = axes[i] if cols == 1 else axes[i]
                    
                    # Создаем комбинированный grid
                    grid = np.zeros((nx_, ny_))
                    
                    # Область притяжения - значение 1
                    if i < len(data.get('regions', [])):
                        for idx in data['regions'][i]:
                            i_idx = idx // ny_
                            j_idx = idx % ny_
                            if 0 <= i_idx < nx_ and 0 <= j_idx < ny_:
                                grid[i_idx, j_idx] = 1
                    
                    # Аттрактор (весь, включая вложенные) - значение 2
                    if i < len(data['attractors']):
                        for idx in data['attractors'][i]:
                            i_idx = idx // ny_
                            j_idx = idx % ny_
                            if 0 <= i_idx < nx_ and 0 <= j_idx < ny_:
                                grid[i_idx, j_idx] = 2
                    
                    # Цветовая карта
                    colors = ['white', 'lightblue', 'red']
                    cmap = ListedColormap(colors)
                    
                    im = ax.imshow(grid.T, 
                                  origin='lower',
                                  cmap=cmap,
                                  extent=[xmin_, xmax_, ymin_, ymax_],
                                  interpolation='none',
                                  aspect='auto',
                                  vmin=0, vmax=2)
                    
                    ax.set_xlabel("x")
                    ax.set_ylabel("y")
                    ax.set_title(f"Аттрактор L_{i+1} с областью притяжения")
                    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
                    
                    # Легенда
                    from matplotlib.patches import Patch
                    legend_elements = [
                        Patch(facecolor='white', edgecolor='black', label='Вне областей'),
                        Patch(facecolor='lightblue', edgecolor='black', label='Область притяжения'),
                        Patch(facecolor='red', edgecolor='black', label=f'Аттрактор L_{i+1}')
                    ]
                    ax.legend(handles=legend_elements, loc='upper right')
                
                # Скрываем пустые графики
                if rows > 1:
                    for i in range(n_to_show, len(axes)):
                        axes[i].axis('off')
                
                plt.tight_layout()
                st.pyplot(fig_combo)
            
            # ====== 4. ВЛОЖЕННОСТЬ АТТРАКТОРОВ ======
            else:
                st.write("#### Вложенность аттракторов")
                
                # Создаем один большой график для визуализации вложенности
                fig_nest, ax_nest = plt.subplots(figsize=(12, 12))
                
                # Создаем grid, где каждый уровень вложенности имеет свое значение
                grid_nest = np.zeros((nx_, ny_))
                
                # Для визуализации вложенности: L₁=1, L₂=2, L₃=3, ...
                # Так как L₁ содержит L₂, а L₂ содержит L₃, то получим вложенные области
                for i in range(n_attractors):
                    if i < len(data['attractors']):
                        # Находим уникальную часть каждого аттрактора
                        current_set = set(data['attractors'][i])
                        if i + 1 < len(data['attractors']):
                            next_set = set(data['attractors'][i + 1])
                            unique_part = current_set - next_set
                        else:
                            unique_part = current_set
                        
                        # Закрашиваем уникальную часть
                        for idx in unique_part:
                            i_idx = idx // ny_
                            j_idx = idx % ny_
                            if 0 <= i_idx < nx_ and 0 <= j_idx < ny_:
                                grid_nest[i_idx, j_idx] = i + 1
                
                # Используем цветовую карту, где цвета хорошо различимы
                cmap_nest = plt.cm.get_cmap('tab20c', n_attractors + 1)
                
                im_nest = ax_nest.imshow(grid_nest.T, 
                                        origin='lower',
                                        cmap=cmap_nest,
                                        extent=[xmin_, xmax_, ymin_, ymax_],
                                        interpolation='none',
                                        aspect='auto',
                                        vmin=0, vmax=n_attractors)
                
                ax_nest.set_xlabel("x")
                ax_nest.set_ylabel("y")
                ax_nest.set_title("Вложенность аттракторов (каждый цвет - уникальная часть аттрактора)")
                ax_nest.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
                
                # Цветовая шкала
                bounds = np.arange(n_attractors + 2)
                norm = BoundaryNorm(bounds, cmap_nest.N)
                sm = ScalarMappable(norm=norm, cmap=cmap_nest)
                sm.set_array([])
                
                cbar = plt.colorbar(sm, ax=ax_nest, ticks=np.arange(n_attractors) + 0.5)
                cbar.set_ticklabels([f'Уникальная часть L_{i+1}' for i in range(n_attractors)])
                cbar.set_label('Аттракторы')
                
                # Добавляем поясняющий текст
                explanation = "**Структура вложенности:**\n"
                for i in range(n_attractors):
                    if i == 0:
                        explanation += f"- L₁ содержит L₂, L₃, ... (все остальные)\n"
                    elif i == n_attractors - 1:
                        explanation += f"- L_{i+1} не содержит других аттракторов\n"
                    else:
                        explanation += f"- L_{i+1} содержит L_{i+2}, L_{i+3}, ...\n"
                
                plt.tight_layout()
                st.pyplot(fig_nest)
                st.info(explanation)
            
            # ====== ДИАГРАММА ВЛОЖЕННОСТИ АТТРАКТОРОВ ======
            st.write("#### Диаграмма вложенности аттракторов")
            
            # Создаем круговую диаграмму, показывающую вложенность
            fig_pie, ax_pie = plt.subplots(figsize=(10, 10))
            
            # Вычисляем размеры уникальных частей
            sizes = []
            labels = []
            
            for i in range(n_attractors):
                if i < len(data['attractors']):
                    current_set = set(data['attractors'][i])
                    if i + 1 < len(data['attractors']):
                        next_set = set(data['attractors'][i + 1])
                        unique_size = len(current_set - next_set)
                    else:
                        unique_size = len(current_set)
                    
                    sizes.append(unique_size)
                    labels.append(f'L_{i+1}')
            
            # Создаем круговую диаграмму
            wedges, texts, autotexts = ax_pie.pie(sizes, labels=labels, autopct='%1.1f%%',
                                                  startangle=90, counterclock=False)
            
            ax_pie.set_title(f"Распределение ячеек по аттракторам\n(уникальные части)")
            
            # Добавляем легенду с полной информацией
            full_sizes = [len(attr) for attr in data['attractors'][:n_attractors]]
            legend_texts = []
            for i, (unique, full) in enumerate(zip(sizes, full_sizes)):
                if i == 0:
                    legend_texts.append(f'L_{i+1}: {unique} уникальных, {full} всего (содержит все остальные)')
                elif i == n_attractors - 1:
                    legend_texts.append(f'L_{i+1}: {unique} ячеек')
                else:
                    legend_texts.append(f'L_{i+1}: {unique} уникальных, {full} всего (содержит L_{i+2}...)')
            
            ax_pie.legend(wedges, legend_texts, title="Аттракторы", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
            
            plt.tight_layout()
            st.pyplot(fig_pie)
    
    # streamlit_app.py - новая вкладка с нумерацией

with tab3:
    st.header("Нумерация ячеек и структура канонической сортировки")
    
    if 'cell_numbering' in data:
        # Получаем данные
        nx_ = data['grid_info']['nx']
        ny_ = data['grid_info']['ny']
        xmin_ = data['grid_info']['xmin']
        xmax_ = data['grid_info']['xmax']
        ymin_ = data['grid_info']['ymin']
        ymax_ = data['grid_info']['ymax']
        
        # Создаем DataFrame с нумерацией
        cell_data = []
        for cell in data['cell_numbering']:
            # Вычисляем старый индекс по i, j
            i = cell['i']
            j = cell['j']
            old_idx = i * ny_ + j
            
            cell_data.append({
                'Старый индекс': old_idx,
                'Координаты': f"({cell['x']:.2f}, {cell['y']:.2f})",
                'Новый индекс': cell['new_index'],
                'Компонента': cell['component_id'],
                'i': i,
                'j': j,
                'x': cell['x'],
                'y': cell['y']
            })
        
        df_cells = pd.DataFrame(cell_data)
        
        # ====== ГРАФИК 1: Старая нумерация (исходная) ======
        st.write("### 1. Исходная нумерация ячеек (старые индексы)")
        
        fig_old, ax_old = plt.subplots(figsize=(12, 12))
        
        # Создаем grid со старыми индексами
        grid_old = np.zeros((nx_, ny_), dtype=int)
        for i in range(nx_):
            for j in range(ny_):
                grid_old[i, j] = i * ny_ + j
        
        # Отображаем grid
        im_old = ax_old.imshow(grid_old.T, 
                              origin='lower',
                              cmap='viridis',
                              extent=[xmin_, xmax_, ymin_, ymax_],
                              aspect='auto',
                              interpolation='none')
        
        # Подписываем старые индексы
        for i in range(nx_):
            for j in range(ny_):
                old_idx = i * ny_ + j
                ax_old.text(xmin_ + (i + 0.5) * (xmax_ - xmin_) / nx_,
                          ymin_ + (j + 0.5) * (ymax_ - ymin_) / ny_,
                          str(old_idx),
                          ha='center', va='center',
                          fontsize=6, color='white' if grid_old[i, j] > (nx_*ny_/2) else 'black')
        
        ax_old.set_xlabel("x")
        ax_old.set_ylabel("y")
        ax_old.set_title(f"Исходная нумерация (старые индексы)\n0 в левом нижнем углу, {nx_*ny_-1} в правом верхнем")
        ax_old.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        plt.colorbar(im_old, ax=ax_old, label='Старый индекс')
        
        st.pyplot(fig_old)
        
        
        # ====== ГРАФИК 2: Новая нумерация после канонической сортировки ======
        st.write("### 2. Новая нумерация после канонической сортировки")
        
        fig_new, ax_new = plt.subplots(figsize=(12, 12))
        
        # Создаем grid с новыми индексами
        grid_new = np.zeros((nx_, ny_), dtype=int)
        new_to_old = {}  # Словарь: новый индекс → (i, j)
        
        for _, row in df_cells.iterrows():
            i = int(row['i'])
            j = int(row['j'])
            new_idx = int(row['Новый индекс'])
            grid_new[i, j] = new_idx
            new_to_old[new_idx] = (i, j)
        
        # Отображаем grid с новыми индексами
        im_new = ax_new.imshow(grid_new.T, 
                              origin='lower',
                              cmap='rainbow',#plasma
                              extent=[xmin_, xmax_, ymin_, ymax_],
                              aspect='auto',
                              interpolation='none')
        
        # Подписываем новые индексы
        for i in range(nx_):
            for j in range(ny_):
                new_idx = grid_new[i, j]
                if new_idx < 4000:  # Подписываем только первые 50 для читаемости
                    ax_new.text(xmin_ + (i + 0.5) * (xmax_ - xmin_) / nx_,
                              ymin_ + (j + 0.5) * (ymax_ - ymin_) / ny_,
                              str(new_idx),
                              ha='center', va='center',
                              fontsize=6, color='white' if grid_new[i, j] > (nx_*ny_/2) else 'black')
        
        ax_new.set_xlabel("x")
        ax_new.set_ylabel("y")
        ax_new.set_title(f"Новая нумерация после канонической сортировки\nМаленькие индексы в конце, большие в начале")
        ax_new.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        plt.colorbar(im_new, ax=ax_new, label='Новый индекс')
        
        st.pyplot(fig_new)
        
        # ====== ГРАФИК 3: Соответствие старых и новых индексов ======
        st.write("### 3. Соответствие старых и новых индексов")
        
        fig_corr, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # График 1: Точечная диаграмма старых vs новых индексов
        old_indices = df_cells['Старый индекс'].values
        new_indices = df_cells['Новый индекс'].values
        
        ax1.scatter(old_indices, new_indices, alpha=0.5, s=10, color='blue')
        ax1.set_xlabel("Старый индекс")
        ax1.set_ylabel("Новый индекс")
        ax1.set_title("Соответствие старых и новых индексов")
        ax1.grid(True, alpha=0.3)
        
        # Добавляем линию для идеального порядка (если бы не было перестановки)
        max_idx = max(max(old_indices), max(new_indices))
        ax1.plot([0, max_idx], [0, max_idx], 'r--', alpha=0.5, label='y = x (без перестановки)')
        ax1.legend()
        
        # График 2: Распределение новых индексов
        ax2.hist(new_indices, bins=30, alpha=0.7, color='green', edgecolor='black')
        ax2.set_xlabel("Новый индекс")
        ax2.set_ylabel("Количество ячеек")
        ax2.set_title("Распределение новых индексов")
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig_corr)
        
        # ====== ТАБЛИЦА ПРИМЕРОВ ПЕРЕНОМЕРАЦИИ ======
        st.write("### 4. Примеры перенумерации ячеек")
        
        # Сортируем по новому индексу
        df_sorted = df_cells.sort_values('Новый индекс')
        
        # Показываем первые и последние 10 ячеек
        col_ex1, col_ex2 = st.columns(2)
        
        with col_ex1:
            st.write("**Первые 10 ячеек (наименьшие новые индексы):**")
            st.write("Эти ячейки находятся в НАЧАЛЕ новой нумерации")
            df_first = df_sorted.head(10)[['Старый индекс', 'Новый индекс', 'Координаты', 'Компонента']]
            st.dataframe(df_first, use_container_width=True)
            
            # Анализ
            first_cells = df_first['Координаты'].tolist()
            st.write(f"**Анализ:** Первые 10 ячеек расположены в координатах: {first_cells}")
        
        with col_ex2:
            st.write("**Последние 10 ячеек (наибольшие новые индексы):**")
            st.write("Эти ячейки находятся в КОНЦЕ новой нумерации")
            df_last = df_sorted.tail(10)[['Старый индекс', 'Новый индекс', 'Координаты', 'Компонента']]
            st.dataframe(df_last, use_container_width=True)
            
            # Анализ
            last_cells = df_last['Координаты'].tolist()
            st.write(f"**Анализ:** Последние 10 ячеек расположены в координатах: {last_cells}")
        
        # ====== ГРАФИК 4: Структура канонической сортировки ======
        st.write("### 5. Структура канонической сортировки по компонентам")
        
        if 'components_info' in data:
            # Создаем график, показывающий компоненты
            fig_comps, ax_comps = plt.subplots(figsize=(12, 12))
            
            # Создаем grid с номерами компонент
            grid_comps = np.zeros((nx_, ny_), dtype=int)
            for _, row in df_cells.iterrows():
                i = int(row['i'])
                j = int(row['j'])
                comp_id = int(row['Компонента'])
                grid_comps[i, j] = comp_id + 1  # +1 чтобы не было нуля
            
            # Используем дискретную цветовую карту
            n_comps = grid_comps.max()
            cmap_comps = plt.cm.get_cmap('tab20', n_comps + 1)
            
            im_comps = ax_comps.imshow(grid_comps.T, 
                                      origin='lower',
                                      cmap=cmap_comps,
                                      extent=[xmin_, xmax_, ymin_, ymax_],
                                      aspect='auto',
                                      interpolation='none')
            
            # Подписываем компоненты
            for comp in data['components_info']:
                comp_id = comp['id']
                comp_cells = [c for c in data['cell_numbering'] if c['component_id'] == comp_id]
                
                if comp_cells:
                    # Вычисляем центр компоненты
                    xs = [c['x'] for c in comp_cells]
                    ys = [c['y'] for c in comp_cells]
                    center_x = sum(xs) / len(xs)
                    center_y = sum(ys) / len(ys)
                    
                    # Определяем тип компоненты
                    comp_type = "Π" if comp['is_return'] else "C"
                    comp_label = f"{comp_type}{comp_id+1}"
                    
                    ax_comps.text(center_x, center_y, comp_label,
                                ha='center', va='center',
                                fontsize=10, fontweight='bold',
                                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            
            ax_comps.set_xlabel("x")
            ax_comps.set_ylabel("y")
            ax_comps.set_title("Компоненты канонической сортировки\nΠ - возвратные компоненты (блоки на диагонали)")
            ax_comps.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            
            # Цветовая шкала
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import BoundaryNorm
            
            bounds = np.arange(n_comps + 2)
            norm = BoundaryNorm(bounds, cmap_comps.N)
            sm = ScalarMappable(norm=norm, cmap=cmap_comps)
            sm.set_array([])
            
            cbar = plt.colorbar(sm, ax=ax_comps, ticks=np.arange(n_comps) + 0.5)
            cbar.set_ticklabels([f'Компонента {i+1}' for i in range(n_comps)])
            cbar.set_label('Номер компоненты')
            
            st.pyplot(fig_comps)
            
            # ====== ТАБЛИЦА КОМПОНЕНТ ======
            st.write("**Информация о компонентах:**")
            
            comp_data = []
            for comp in data['components_info']:
                comp_cells = [c for c in data['cell_numbering'] if c['component_id'] == comp['id']]
                new_indices = [c['new_index'] for c in comp_cells]
                
                comp_data.append({
                    'Компонента': f"{'Π' if comp['is_return'] else 'C'}{comp['id']+1}",
                    'Тип': 'Возвратная' if comp['is_return'] else 'Невозвратная',
                    'Размер': comp['size'],
                    'Min новый индекс': min(new_indices) if new_indices else -1,
                    'Max новый индекс': max(new_indices) if new_indices else -1,
                    'Диапазон новых индексов': f"{min(new_indices)}-{max(new_indices)}" if new_indices else "N/A",
                    'Центр x': f"{comp['min_x'] + (comp['max_x'] - comp['min_x'])/2:.3f}",
                    'Центр y': f"{comp['min_y'] + (comp['max_y'] - comp['min_y'])/2:.3f}"
                })
            
            df_comps = pd.DataFrame(comp_data)
            st.dataframe(df_comps, use_container_width=True)
            
            # ====== АНАЛИЗ АТТРАКТОРОВ ======
            st.write("### 6. Анализ аттракторов через новую нумерацию")
            
            if n_attractors > 0:
                # Находим возвратные компоненты (Π)
                return_comps = [comp for comp in data['components_info'] if comp['is_return']]
                
                for i, comp in enumerate(return_comps):
                    comp_id = comp['id']
                    min_new_idx = comp['start_idx']  # Это минимальный новый индекс в компоненте
                    
                    st.write(f"**Аттрактор L_{i+1} = {{ячейки с новым индексом ≥ {min_new_idx}}}**")
                    
                    # Находим ячейки этого аттрактора
                    attractor_cells = [c for c in data['cell_numbering'] if c['new_index'] >= min_new_idx]
                    
                    col_attr1, col_attr2 = st.columns(2)
                    
                    with col_attr1:
                        st.write(f"**Компонента Π{comp_id+1}:**")
                        st.write(f"- Начальный новый индекс: {min_new_idx}")
                        st.write(f"- Размер компоненты: {comp['size']} ячеек")
                        st.write(f"- Диапазон координат: x ∈ [{comp['min_x']:.3f}, {comp['max_x']:.3f}], y ∈ [{comp['min_y']:.3f}, {comp['max_y']:.3f}]")
                    
                    with col_attr2:
                        st.write(f"**Аттрактор L_{i+1}:**")
                        st.write(f"- Всего ячеек: {len(attractor_cells)}")
                        st.write(f"- Процент покрытия: {(len(attractor_cells) / (nx_ * ny_)) * 100:.1f}%")
                        st.write(f"- Новые индексы: от {min_new_idx} до {nx_ * ny_ - 1}")
                        
                        # Примеры ячеек в аттракторе
                        first_5 = attractor_cells[:5]
                        st.write(f"**Первые 5 ячеек (по новому индексу):**")
                        for cell in first_5:
                            st.write(f"  - Новый индекс {cell['new_index']}: ({cell['x']:.3f}, {cell['y']:.3f})")
                    
                    st.divider()
        
        # ====== КЛЮЧЕВОЙ ВЫВОД ======
        st.write("### 📌 Ключевой вывод о структуре канонической сортировки:")
        
        st.info("""
        **Как работает каноническая сортировка:**
        
        1. **Исходная нумерация** (старые индексы): ячейки упорядочены построчно снизу вверх, слева направо.
        
        2. **Каноническая сортировка** переупорядочивает ячейки так, чтобы:
           - Матрица переходов стала верхней треугольной
           - Возвратные компоненты (Π) оказались в КОНЦЕ новой нумерации
           - Невозвратные компоненты (C) оказались в НАЧАЛЕ новой нумерации
        
        3. **Аттракторы определяются как:**
           - L_k = {ячейки с новым индексом ≥ min(j ∈ Π_k)}
           - То есть аттрактор включает ВСЕ ячейки, начиная с минимального нового индекса в возвратной компоненте Π_k
        
        4. **В результате:**
           - Ячейки с МАЛЕНЬКИМИ новыми индексами → невозвратные компоненты (области притяжения)
           - Ячейки с БОЛЬШИМИ новыми индексами → возвратные компоненты (аттракторы)
           - Аттрактор L₁ включает ячейки с наибольшими новыми индексами
           - Аттрактор L₂ включает подмножество L₁ (ячейки с еще большими индексами) и т.д.
        
        **Для системы custom2:**
        - Ячейки на оси X (y=0) попадают в возвратные компоненты Π
        - Эти ячейки получают БОЛЬШИЕ новые индексы
        - Аттракторы формируются из этих ячеек
        - Области притяжения (невозвратные компоненты) — это ячейки вне оси X с МАЛЕНЬКИМИ новыми индексами
        """)
    
    else:
        st.warning("Информация о нумерации ячеек недоступна")