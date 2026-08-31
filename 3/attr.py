import streamlit as st
import subprocess
import json
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import plotly.graph_objects as go
import pandas as pd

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
    nx = st.slider("Ячеек по x", min_value=10, max_value=200, value=30, step=5)
    ny = st.slider("Ячеек по y", min_value=10, max_value=200, value=30, step=5)
    samples = st.slider("Точек в ячейке", min_value=1, max_value=10, value=3)
    max_iter = st.slider("Итераций уточнения", min_value=1, max_value=3, value=1)
    min_d = 0.01

# ====== Запуск вычислений ======
if st.button("🔄 Вычислить аттракторы", type="primary"):
    with st.spinner("Вычисление канонической сортировки..."):
        try:
            cmd = [
                "./attr1", system, str(a), str(b),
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

data = st.session_state.data

if data is not None:
    n_attractors = len(data['attractors'])
    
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
        
        # Создаем две колонки для графиков
        col_left, col_right = st.columns(2)
        
        # Выбор аттрактора для отображения
        st.subheader("Выбор аттрактора для детального просмотра")
        
        # Создаем радиокнопки для выбора аттрактора
        selected_attractor = st.radio(
            "Выберите аттрактор для отображения:",
            options=list(range(n_attractors)),
            format_func=lambda x: f"Аттрактор L_{x+1}",
            horizontal=True
        )
        
        # Информация о выбранном аттракторе
        attr_info = data['canonical_info']
        comp_start = attr_info['comp_start_idx'][selected_attractor]
        comp_end = attr_info['comp_end_idx'][selected_attractor]
        is_return = attr_info['is_return'][selected_attractor]
        
        st.info(f"""
        **Информация об аттракторе L_{selected_attractor+1}:**
        - Начальный индекс в компоненте: {comp_start}
        - Конечный индекс в компоненте: {comp_end}
        - Размер компоненты: {comp_end - comp_start + 1} вершин
        - Возвратная компонента: {'Да' if is_return else 'Нет'}
        - Формула: L_{selected_attractor+1} = {{i ≥ min(j ∈ Π_{selected_attractor+1})}}
        """)
        
        # ====== ЛЕВЫЙ ГРАФИК: Полный аттрактор ======
        with col_left:
            st.subheader(f"Полный аттрактор L_{selected_attractor+1}")
            
            fig_left, ax_left = plt.subplots(figsize=(8, 8))
            
            # Создаем grid для выбранного аттрактора
            grid_left = np.zeros((nx_, ny_))
            
            if selected_attractor < len(data['attractors']):
                for idx in data['attractors'][selected_attractor]:
                    i_idx = idx // ny_
                    j_idx = idx % ny_
                    if 0 <= i_idx < nx_ and 0 <= j_idx < ny_:
                        grid_left[i_idx, j_idx] = 1
            
            # Визуализация
            im_left = ax_left.imshow(grid_left.T, 
                                    origin='lower',
                                    cmap='Reds',
                                    extent=[xmin_, xmax_, ymin_, ymax_],
                                    interpolation='none',
                                    aspect='auto')
            
            ax_left.set_xlabel("x")
            ax_left.set_ylabel("y")
            ax_left.set_title(f"Аттрактор L_{selected_attractor+1}")
            ax_left.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            
            # Добавляем информацию о размере
            n_cells = len(data['attractors'][selected_attractor])
            coverage = (n_cells / (nx_ * ny_)) * 100
            ax_left.text(0.02, 0.98, 
                       f'{n_cells} ячеек ({coverage:.1f}%)\nL_{selected_attractor+1} = {{i ≥ {comp_start}}}',
                       transform=ax_left.transAxes, fontsize=10,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            st.pyplot(fig_left)
            
            # Дополнительная информация под левым графиком
            with st.expander("Подробнее об этом аттракторе"):
                st.write(f"""
                **Определение аттрактора L_{selected_attractor+1}:**
                
                Аттрактор включает все вершины (ячейки), начиная с минимального индекса 
                в возвратной компоненте Π_{selected_attractor+1}.
                
                Формально: L_{selected_attractor+1} = {{ i | i ≥ min(j ∈ Π_{selected_attractor+1}) }}
                
                **Свойства:**
                - Всего ячеек: {n_cells}
                - Покрытие области: {coverage:.2f}%
                - Включает аттракторы: L_{selected_attractor+2}, L_{selected_attractor+3}, ... (если существуют)
                """)
        
        # ====== ПРАВЫЙ ГРАФИК: Уникальная часть аттрактора ======
        with col_right:
            st.subheader(f"Уникальная часть аттрактора L_{selected_attractor+1}")
            
            fig_right, ax_right = plt.subplots(figsize=(8, 8))
            
            # Создаем grid для уникальной части аттрактора
            grid_right = np.zeros((nx_, ny_))
            
            # Вычисляем уникальную часть: L_k \ L_{k+1}
            current_set = set(data['attractors'][selected_attractor])
            
            if selected_attractor + 1 < len(data['attractors']):
                next_set = set(data['attractors'][selected_attractor + 1])
                unique_part = current_set - next_set
            else:
                unique_part = current_set
            
            # Визуализация уникальной части
            for idx in unique_part:
                i_idx = idx // ny_
                j_idx = idx % ny_
                if 0 <= i_idx < nx_ and 0 <= j_idx < ny_:
                    grid_right[i_idx, j_idx] = 1
            
            im_right = ax_right.imshow(grid_right.T, 
                                      origin='lower',
                                      cmap='Blues',
                                      extent=[xmin_, xmax_, ymin_, ymax_],
                                      interpolation='none',
                                      aspect='auto')
            
            ax_right.set_xlabel("x")
            ax_right.set_ylabel("y")
            ax_right.set_title(f"Уникальная часть L_{selected_attractor+1}")
            ax_right.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            
            # Добавляем информацию
            unique_cells = len(unique_part)
            if selected_attractor + 1 < len(data['attractors']):
                formula = f"L_{selected_attractor+1} \\ L_{selected_attractor+2}"
            else:
                formula = f"L_{selected_attractor+1} (последний аттрактор)"
            
            ax_right.text(0.02, 0.98, 
                        f'{unique_cells} уникальных ячеек\n{formula}',
                        transform=ax_right.transAxes, fontsize=10,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            st.pyplot(fig_right)
            
            # Дополнительная информация под правым графиком
            with st.expander("Что такое уникальная часть?"):
                if selected_attractor + 1 < len(data['attractors']):
                    st.write(f"""
                    **Уникальная часть аттрактора L_{selected_attractor+1}:**
                    
                    Это те ячейки, которые принадлежат аттрактору L_{selected_attractor+1}, 
                    но не принадлежат следующему аттрактору L_{selected_attractor+2}.
                    
                    Формально: L_{selected_attractor+1} \\ L_{selected_attractor+2}
                    
                    **Смысл:**
                    - Показывает "новые" ячейки, которые появляются в L_{selected_attractor+1}
                    - Визуализирует вложенную структуру аттракторов
                    """)
                else:
                    st.write(f"""
                    **Аттрактор L_{selected_attractor+1} - последний в цепочке**
                    
                    Для последнего аттрактора уникальная часть совпадает 
                    со всем аттрактором, так как нет следующего аттрактора L_{selected_attractor+2}.
                    """)
        
        # ====== СРАВНИТЕЛЬНАЯ ТАБЛИЦА ПОД ГРАФИКАМИ ======
        st.markdown("---")
        st.subheader("Сравнение всех аттракторов")
        
        # Создаем таблицу сравнения
        comparison_data = []
        total_cells = nx_ * ny_
        
        for i in range(n_attractors):
            if i < len(data['attractors']):
                n_cells = len(data['attractors'][i])
                coverage = (n_cells / total_cells) * 100
                
                # Уникальная часть
                current_set = set(data['attractors'][i])
                if i + 1 < len(data['attractors']):
                    next_set = set(data['attractors'][i + 1])
                    unique_cells = len(current_set - next_set)
                else:
                    unique_cells = n_cells
                
                # Процент уникальных ячеек
                unique_percent = (unique_cells / n_cells * 100) if n_cells > 0 else 0
                
                comparison_data.append({
                    'Аттрактор': f'L_{i+1}',
                    'Всего ячеек': n_cells,
                    'Покрытие (%)': f'{coverage:.1f}',
                    'Уникальных ячеек': unique_cells,
                    'Уникальность (%)': f'{unique_percent:.1f}',
                    'Формула': f'{{i ≥ {attr_info["comp_start_idx"][i]}}}'
                })
        
        df_comparison = pd.DataFrame(comparison_data)
        st.dataframe(df_comparison, use_container_width=True)
        
        # ====== ВИЗУАЛИЗАЦИЯ ВЛОЖЕННОСТИ ВСЕХ АТТРАКТОРОВ ======
        st.subheader("Визуализация вложенности всех аттракторов")
        
        # Создаем график со всеми аттракторами
        fig_all, ax_all = plt.subplots(figsize=(10, 10))
        
        # Создаем grid для всех аттракторов
        grid_all = np.zeros((nx_, ny_))
        
        # Закрашиваем уникальные части каждого аттрактора разными цветами
        for i in range(n_attractors):
            if i < len(data['attractors']):
                current_set = set(data['attractors'][i])
                
                if i + 1 < len(data['attractors']):
                    next_set = set(data['attractors'][i + 1])
                    unique_part = current_set - next_set
                else:
                    unique_part = current_set
                
                # Присваиваем уникальной части номер i+1
                for idx in unique_part:
                    i_idx = idx // ny_
                    j_idx = idx % ny_
                    if 0 <= i_idx < nx_ and 0 <= j_idx < ny_:
                        grid_all[i_idx, j_idx] = i + 1
        
        # Создаем цветовую карту
        cmap_all = plt.cm.get_cmap('tab20', n_attractors + 1)
        
        im_all = ax_all.imshow(grid_all.T, 
                              origin='lower',
                              cmap=cmap_all,
                              extent=[xmin_, xmax_, ymin_, ymax_],
                              interpolation='none',
                              aspect='auto',
                              vmin=0, vmax=n_attractors)
        
        ax_all.set_xlabel("x")
        ax_all.set_ylabel("y")
        ax_all.set_title(f"Вложенность аттракторов ({n_attractors} шт.)")
        ax_all.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Добавляем цветовую шкалу
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import BoundaryNorm
        
        bounds = np.arange(n_attractors + 2)
        norm = BoundaryNorm(bounds, cmap_all.N)
        sm = ScalarMappable(norm=norm, cmap=cmap_all)
        sm.set_array([])
        
        cbar = plt.colorbar(sm, ax=ax_all, ticks=np.arange(n_attractors) + 0.5)
        cbar.set_ticklabels([f'Уникальная часть L_{i+1}' for i in range(n_attractors)])
        cbar.set_label('Аттракторы')
        
        # Выделяем выбранный аттрактор на общем графике
        if selected_attractor < n_attractors:
            # Находим границы выбранного аттрактора
            selected_cells = data['attractors'][selected_attractor]
            if selected_cells:
                x_coords = [idx // ny_ for idx in selected_cells]
                y_coords = [idx % ny_ for idx in selected_cells]
                
                if x_coords and y_coords:
                    x_center = np.mean(x_coords)
                    y_center = np.mean(y_coords)
                    
                    # Добавляем маркер
                    ax_all.plot(x_center / nx_ * (xmax_ - xmin_) + xmin_,
                              y_center / ny_ * (ymax_ - ymin_) + ymin_,
                              'ko', markersize=12, markeredgewidth=2,
                              markerfacecolor='none', label=f'Выбран L_{selected_attractor+1}')
                    ax_all.legend(loc='upper right')
        
        st.pyplot(fig_all)
        
        # Объяснение вложенности
        st.info("""
        **Структура вложенности аттракторов:**
        
        Каждый цвет представляет уникальную часть соответствующего аттрактора.
        Аттракторы образуют вложенную структуру: L₁ ⊇ L₂ ⊇ L₃ ⊇ ...
        
        - L₁ содержит все аттракторы
        - L₂ содержит L₃, L₄, ... (но не содержит L₁)
        - Уникальная часть L_k = L_k \\ L_{k+1} показывает "новые" ячейки в каждом аттракторе
        """)
        
        # ====== СТАТИСТИКА ======
        st.markdown("---")
        st.header("Общая статистика")
        
        col_stat1, col_stat2, col_stat3 = st.columns(3)
        
        with col_stat1:
            meta = data.get('meta', {})
            st.metric("Система", meta.get('system', 'неизвестно'))
            st.metric("Параметр a", f"{meta.get('a', 0):.4f}")
            st.metric("Параметр b", f"{meta.get('b', 0):.4f}")
        
        with col_stat2:
            st.metric("Всего ячеек", data['meta']['n_cells'])
            st.metric("Найдено аттракторов", n_attractors)
            st.metric("Итераций уточнения", data['meta'].get('max_iter', 1))
        
        with col_stat3:
            if n_attractors > 0:
                # Общее покрытие (объединение всех аттракторов)
                all_attractor_cells = set()
                for attr in data['attractors'][:n_attractors]:
                    all_attractor_cells.update(attr)
                coverage = (len(all_attractor_cells) / data['meta']['n_cells']) * 100
                st.metric("Общее покрытие", f"{coverage:.1f}%")
                
                # Размер самого большого аттрактора
                max_attr_size = max(len(attr) for attr in data['attractors'][:n_attractors])
                st.metric("Самый большой аттрактор", f"{max_attr_size} ячеек")