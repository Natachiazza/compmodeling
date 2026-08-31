// program.cpp
#include <bits/stdc++.h>
#include "json.hpp"
using namespace std;
using json = nlohmann::json;

struct Point { double x, y; };

// ====== Пользовательские системы ======
Point custom_map1(Point p, double a, double b) {
    return { p.x * (a - p.x * p.x), 0.5 * p.y };
}

Point custom_map2(Point p, double a, double b) {
    return { p.x * (1.25 - 0.25 * p.x * p.x), 0.0 };
}

// ====== Вспомогательные функции ======
inline int cell_index_from_ij(int i, int j, int ny) { return i * ny + j; }

inline int find_cell_idx(const Point &p, double xmin, double ymin, double dx, double dy, int nx, int ny) {
    int i = static_cast<int>(floor((p.x - xmin) / dx));
    int j = static_cast<int>(floor((p.y - ymin) / dy));
    if (i < 0 || i >= nx || j < 0 || j >= ny) return -1;
    return cell_index_from_ij(i, j, ny);
}

// ====== Алгоритм канонической сортировки ======
struct CanonicalSortResult {
    vector<int> new_index;           // Новый индекс для каждой вершины
    vector<int> comp_id;             // ID компоненты для каждой вершины
    vector<vector<int>> components;  // Компоненты в порядке канонической сортировки
    vector<int> comp_sizes;          // Размеры компонент
    vector<bool> is_return;          // Возвратная ли компонента (диагональный блок)
    vector<int> comp_start_idx;      // Начальный индекс каждой компоненты в новой нумерации
    vector<int> comp_end_idx;        // Конечный индекс каждой компоненты
};

CanonicalSortResult canonical_sort(const vector<vector<int>>& adj) {
    int N = adj.size();
    CanonicalSortResult result;
    
    // 1. Обход в глубину с метками времени выхода
    vector<int> order;
    vector<bool> visited(N, false);
    
    function<void(int)> dfs1 = [&](int v) {
        visited[v] = true;
        for (int u : adj[v]) {
            if (!visited[u]) dfs1(u);
        }
        order.push_back(v);
    };
    
    for (int i = 0; i < N; ++i) {
        if (!visited[i]) dfs1(i);
    }
    
    // 2. Построение транспонированного графа
    vector<vector<int>> adjT(N);
    for (int u = 0; u < N; ++u) {
        for (int v : adj[u]) {
            adjT[v].push_back(u);
        }
    }
    
    // 3. Второй DFS на транспонированном графе в обратном порядке
    int comp_count = 0;
    vector<bool> visitedT(N, false);
    vector<int> comp_of_node(N, -1);
    
    function<void(int, int)> dfs2 = [&](int v, int cid) {
        visitedT[v] = true;
        comp_of_node[v] = cid;
        for (int u : adjT[v]) {
            if (!visitedT[u]) dfs2(u, cid);
        }
    };
    
    // Обходим в обратном порядке (убывание времени выхода)
    reverse(order.begin(), order.end());
    for (int v : order) {
        if (!visitedT[v]) {
            dfs2(v, comp_count++);
        }
    }
    
    // 4. Группируем вершины по компонентам
    vector<vector<int>> comps(comp_count);
    for (int v = 0; v < N; ++v) {
        comps[comp_of_node[v]].push_back(v);
    }
    
    // 5. Сортируем вершины внутри каждой компоненты
    for (auto& comp : comps) {
        sort(comp.begin(), comp.end());
    }
    
    // 6. Определяем порядок компонент для канонической нумерации
    // Компоненты сортируем так, чтобы возвратные были в конце
    vector<pair<int, int>> comp_order_info; // (is_return, comp_id)
    for (int i = 0; i < comp_count; ++i) {
        // Проверяем, является ли компонента возвратной (есть ли цикл)
        bool has_cycle = false;
        for (int v : comps[i]) {
            for (int u : adj[v]) {
                if (comp_of_node[u] == i) {
                    has_cycle = true;
                    break;
                }
            }
            if (has_cycle) break;
        }
        
        // Возвратные компоненты должны идти позже (в конце)
        // is_return=0 для невозвратных, 1 для возвратных
        int priority = has_cycle ? 1 : 0;
        comp_order_info.push_back({priority, i});
    }
    
    // Сортируем: сначала невозвратные (priority=0), потом возвратные (priority=1)
    sort(comp_order_info.begin(), comp_order_info.end());
    
    // 7. Новая нумерация (вершины одной компоненты идут подряд)
    vector<int> new_index(N, -1);
    vector<int> new_comp_id(N, -1);
    vector<vector<int>> sorted_comps(comp_count);
    vector<int> comp_start_idx(comp_count);
    vector<int> comp_end_idx(comp_count);
    vector<int> comp_sizes(comp_count);
    vector<bool> is_return(comp_count, false);
    
    int current_idx = 0;
    for (int i = 0; i < comp_count; ++i) {
        int orig_comp_id = comp_order_info[i].second;
        comp_start_idx[i] = current_idx;
        comp_sizes[i] = comps[orig_comp_id].size();
        
        // Определяем, является ли компонента возвратной
        bool has_cycle = false;
        for (int v : comps[orig_comp_id]) {
            for (int u : adj[v]) {
                if (comp_of_node[u] == orig_comp_id) {
                    has_cycle = true;
                    break;
                }
            }
            if (has_cycle) break;
        }
        is_return[i] = has_cycle;
        
        for (int v : comps[orig_comp_id]) {
            new_index[v] = current_idx++;
            new_comp_id[v] = i;
        }
        comp_end_idx[i] = current_idx - 1;
        sorted_comps[i] = comps[orig_comp_id];
    }
    
    // Заполняем результат
    result.new_index = new_index;
    result.comp_id = new_comp_id;
    result.components = sorted_comps;
    result.comp_sizes = comp_sizes;
    result.is_return = is_return;
    result.comp_start_idx = comp_start_idx;
    result.comp_end_idx = comp_end_idx;
    
    return result;
}

// ====== Построение матрицы переходов ======
vector<vector<int>> build_transition_matrix(const vector<vector<int>>& adj, 
                                          const CanonicalSortResult& csr) {
    int N = adj.size();
    vector<vector<int>> matrix(N, vector<int>(N, 0));
    
    for (int u = 0; u < N; ++u) {
        int new_u = csr.new_index[u];
        for (int v : adj[u]) {
            int new_v = csr.new_index[v];
            matrix[new_u][new_v] = 1;
        }
    }
    
    return matrix;
}

// ====== Построение графа ======
void build_graph(const string &system_name, double a, double b,
                 double xmin, double xmax, double ymin, double ymax,
                 int nx, int ny, int samples, vector<vector<int>> &adj) {
    int N = nx * ny;
    adj.assign(N, {});
    double dx = (xmax - xmin) / nx;
    double dy = (ymax - ymin) / ny;

    vector<pair<double,double>> samp_offsets;
    for (int sx = 0; sx < samples; ++sx)
        for (int sy = 0; sy < samples; ++sy)
            samp_offsets.emplace_back((sx + 0.5) / samples, (sy + 0.5) / samples);

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            int idx_from = cell_index_from_ij(i, j, ny);
            unordered_set<int> targets;
            
            for (auto &ofs : samp_offsets) {
                double x = xmin + i * dx + ofs.first * dx;
                double y = ymin + j * dy + ofs.second * dy;
                Point p = {x, y};

                if (system_name == "custom1")
                    p = custom_map1(p, a, b);
                else if (system_name == "custom2")
                    p = custom_map2(p, a, b);
                else if (system_name == "henon")
                    p = Point{1 - a * p.x * p.x + p.y, b * p.x};
                else if (system_name == "duffing") {
                    double tau = 0.4 - 6.0 / (1.0 + x*x + y*y);
                    double cos_t = cos(tau);
                    double sin_t = sin(tau);
                    double x1 = 2.0 + a * (x * cos_t - y * sin_t);
                    double y1 = b * (x * sin_t + y * cos_t);
                    p = Point{x1, y1};
                }
                else
                    p = custom_map1(p, a, b);

                int idx_to = find_cell_idx(p, xmin, ymin, dx, dy, nx, ny);
                if (idx_to >= 0) targets.insert(idx_to);
            }
            
            for (int t : targets) {
                adj[idx_from].push_back(t);
            }
        }
    }
}

// ====== Нахождение аттракторов, областей притяжения и репеллеров ======
void find_attractors_regions_repellers(const CanonicalSortResult& csr,
                                      vector<vector<int>>& attractors,
                                      vector<vector<int>>& regions,
                                      vector<vector<int>>& repellers) {
    int comp_count = csr.components.size();
    if (comp_count == 0) return;
    
    // Находим все возвратные компоненты
    vector<int> return_comps;
    for (int i = 0; i < comp_count; ++i) {
        if (csr.is_return[i]) {
            return_comps.push_back(i);
        }
    }
    
    if (return_comps.empty()) return;
    
    // Для каждой возвратной компоненты (диагонального блока)
    for (size_t idx = 0; idx < return_comps.size(); ++idx) {
        int k = return_comps[idx];
        
        // Находим min(j ∈ H_k) - минимальный индекс в компоненте
        int min_idx = csr.comp_start_idx[k];
        int max_idx = csr.comp_end_idx[k];
        
        // Аттрактор L = {i ≥ min(j ∈ H_k)}
        vector<int> attractor;
        for (int v = 0; v < csr.new_index.size(); ++v) {
            if (csr.new_index[v] >= min_idx) {
                attractor.push_back(v);
            }
        }
        attractors.push_back(attractor);
        
        // Репеллер R = {i ≤ max(j ∈ H_k)}
        vector<int> repeller;
        for (int v = 0; v < csr.new_index.size(); ++v) {
            if (csr.new_index[v] <= max_idx) {
                repeller.push_back(v);
            }
        }
        repellers.push_back(repeller);
        
        // Область притяжения D(L) = {i: max(j ∈ H_{k-1}) < i < min(j ∈ H_k)} для k>0
        vector<int> region;
        if (idx > 0) {
            int prev_k = return_comps[idx - 1];
            int max_prev_idx = csr.comp_end_idx[prev_k];
            
            for (int v = 0; v < csr.new_index.size(); ++v) {
                int new_idx = csr.new_index[v];
                if (new_idx > max_prev_idx && new_idx < min_idx) {
                    region.push_back(v);
                }
            }
        } else {
            // Для первой возвратной компоненты область притяжения = все вершины до min_idx
            for (int v = 0; v < csr.new_index.size(); ++v) {
                if (csr.new_index[v] < min_idx) {
                    region.push_back(v);
                }
            }
        }
        regions.push_back(region);
    }
}

// ====== Основная функция ======
int main(int argc, char* argv[]) {
    if (argc < 12) {
        cerr << "Usage: " << argv[0] << " system a b xmin xmax ymin ymax nx ny samples max_iter min_d\n";
        return 1;
    }

    string system = argv[1];
    double a = stod(argv[2]);
    double b = stod(argv[3]);
    double xmin = stod(argv[4]);
    double xmax = stod(argv[5]);
    double ymin = stod(argv[6]);
    double ymax = stod(argv[7]);
    int nx = stoi(argv[8]);
    int ny = stoi(argv[9]);
    int samples = stoi(argv[10]);
    int max_iter = stoi(argv[11]);
    double min_d = stod(argv[12]);

    auto t_start = chrono::high_resolution_clock::now();
    
    // Упрощенная версия - одна итерация
    double dx = (xmax - xmin) / nx;
    double dy = (ymax - ymin) / ny;
    int N = nx * ny;
    
    vector<vector<int>> adj;
    build_graph(system, a, b, xmin, xmax, ymin, ymax, nx, ny, samples, adj);
    
    // Каноническая сортировка
    auto csr = canonical_sort(adj);
    
    // Матрица переходов
    auto matrix = build_transition_matrix(adj, csr);
    
    // Находим аттракторы, области притяжения и репеллеры
    vector<vector<int>> attractors, regions, repellers;
    find_attractors_regions_repellers(csr, attractors, regions, repellers);
    
    // Формируем JSON
    json result;
    
    // Информация о сетке
    result["grid_info"] = {
        {"nx", nx},
        {"ny", ny},
        {"dx", dx},
        {"dy", dy},
        {"xmin", xmin},
        {"xmax", xmax},
        {"ymin", ymin},
        {"ymax", ymax}
    };
    
    // Аттракторы как индексы ячеек
    result["attractors"] = json::array();
    for (const auto &attractor : attractors) {
        json ja;
        ja["indices"] = json::array();
        for (int idx : attractor) {
            ja["indices"].push_back(idx);
        }
        result["attractors"].push_back(ja);
    }
    
    // Области притяжения
    result["regions"] = json::array();
    for (const auto &region : regions) {
        json jr;
        jr["indices"] = json::array();
        for (int idx : region) {
            jr["indices"].push_back(idx);
        }
        result["regions"].push_back(jr);
    }
    
    // Репеллеры
    result["repellers"] = json::array();
    for (const auto &repeller : repellers) {
        json jr;
        jr["indices"] = json::array();
        for (int idx : repeller) {
            jr["indices"].push_back(idx);
        }
        result["repellers"].push_back(jr);
    }
    
    // Матрица переходов
    result["transition_matrix"] = matrix;
    
    // Информация о канонической сортировке
    result["canonical_info"] = {
        {"n_components", csr.components.size()},
        {"component_sizes", csr.comp_sizes},
        {"is_return", csr.is_return},
        {"comp_start_idx", csr.comp_start_idx},
        {"comp_end_idx", csr.comp_end_idx}
    };
    
    // Нумерация вершин
    result["new_indices"] = csr.new_index;
    result["component_ids"] = csr.comp_id;
    
    auto t_end = chrono::high_resolution_clock::now();
    long long elapsed_ms = chrono::duration_cast<chrono::milliseconds>(t_end - t_start).count();
    
    result["meta"] = {
        {"system", system},
        {"a", a},
        {"b", b},
        {"n_cells", N},
        {"time_ms", elapsed_ms},
        {"n_attractors", attractors.size()},
        {"status", "ok"}
    };
    
    cout << result.dump();
    return 0;
}