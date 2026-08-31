#include <bits/stdc++.h>
using namespace std;

// ---------------------------- МОДЕЛИ ----------------------------
pair<double,double> henon(double x, double y, double a, double b) {
    return {1 - a * x * x + y, b * x};
}

pair<double,double> ikeda(double x, double y, double a, double b) {
    double t = 0.4 - 6.0 / (1 + x * x + y * y);
    double x1 = 1 + a * (x * cos(t) - y * sin(t));
    double y1 = b * (x * sin(t) + y * cos(t));
    return {x1, y1};
}

pair<double,double> julia(double x, double y, double a, double b) {
    complex<double> z(x, y), c(a, b);
    z = z * z + c;
    return {z.real(), z.imag()};
}

pair<double,double> systemm(double x, double y, double a, double b) {
    return {x*(1.25 - 0.25*x*x), 0};
}

// ---------------------------- ГРАФ ----------------------------
struct GraphBuilder {
    int nx, ny, samples;
    double xmin, xmax, ymin, ymax;
    double a, b;
    string system;
    vector<vector<int>> adjacency;

    GraphBuilder(string sys, double a_, double b_,
                 double xmin_, double xmax_,
                 double ymin_, double ymax_,
                 int nx_, int ny_, int samples_)
        : system(sys), a(a_), b(b_),
          xmin(xmin_), xmax(xmax_), ymin(ymin_), ymax(ymax_),
          nx(nx_), ny(ny_), samples(samples_) {
        adjacency.resize(nx * ny, vector<int>(nx * ny, 0));
    }

    int idx(int i, int j) const { return i * ny + j; }

    pair<int,int> coord_to_cell(double x, double y) const {
        if (x < xmin || x > xmax || y < ymin || y > ymax) 
            return {-1, -1};
        
        int i = static_cast<int>((x - xmin) / ((xmax - xmin) / nx));
        int j = static_cast<int>((y - ymin) / ((ymax - ymin) / ny));
        
        i = max(0, min(i, nx - 1));
        j = max(0, min(j, ny - 1));
        return {i, j};
    }

    pair<double,double> map(double x, double y) const {
        if (system == "henon") return henon(x, y, a, b);
        if (system == "ikeda") return ikeda(x, y, a, b);
        if (system == "julia") return julia(x, y, a, b);
        if (system == "system") return systemm(x, y, a, b);
        return {x, y};
    }

    void build() {
        double dx = (xmax - xmin) / nx;
        double dy = (ymax - ymin) / ny;
        
        // Сброс матрицы смежности
        for (auto& row : adjacency)
            fill(row.begin(), row.end(), 0);

        mt19937 gen(42);
        uniform_real_distribution<double> distx(-dx/2, dx/2);
        uniform_real_distribution<double> disty(-dy/2, dy/2);

        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                int from_cell = idx(i, j);
                
                for (int s = 0; s < samples; s++) {
                    double x = xmin + (i + 0.5) * dx + distx(gen);
                    double y = ymin + (j + 0.5) * dy + disty(gen);
                    
                    auto [x1, y1] = map(x, y);
                    auto [to_i, to_j] = coord_to_cell(x1, y1);
                    
                    if (to_i >= 0 && to_j >= 0) {
                        int to_cell = idx(to_i, to_j);
                        adjacency[from_cell][to_cell] = 1;
                    }
                }
            }
        }
    }
};

// --------------------- ТАРЬЯН (исправленный) ---------------------
void tarjan_dfs(int v, 
                vector<int>& index,
                vector<int>& lowlink,
                vector<bool>& onStack,
                vector<int>& stack,
                const vector<vector<int>>& adj,
                vector<vector<int>>& sccs,
                int& current_index) {
    
    index[v] = current_index;
    lowlink[v] = current_index;
    current_index++;
    stack.push_back(v);
    onStack[v] = true;

    for (int w = 0; w < adj.size(); w++) {
        if (adj[v][w] == 1) {  // есть ребро v -> w
            if (index[w] == -1) {
                tarjan_dfs(w, index, lowlink, onStack, stack, adj, sccs, current_index);
                lowlink[v] = min(lowlink[v], lowlink[w]);
            } else if (onStack[w]) {
                lowlink[v] = min(lowlink[v], index[w]);
            }
        }
    }

    if (lowlink[v] == index[v]) {
        vector<int> component;
        int w;
        do {
            w = stack.back();
            stack.pop_back();
            onStack[w] = false;
            component.push_back(w);
        } while (w != v);
        sccs.push_back(component);
    }
}

vector<vector<int>> find_strongly_connected_components(const vector<vector<int>>& adj) {
    int n = adj.size();
    vector<int> index(n, -1);
    vector<int> lowlink(n, -1);
    vector<bool> onStack(n, false);
    vector<int> stack;
    vector<vector<int>> sccs;
    int current_index = 0;

    for (int v = 0; v < n; v++) {
        if (index[v] == -1) {
            tarjan_dfs(v, index, lowlink, onStack, stack, adj, sccs, current_index);
        }
    }

    return sccs;
}

unordered_set<int> find_recurrent_set(const vector<vector<int>>& adj) {
    auto sccs = find_strongly_connected_components(adj);
    unordered_set<int> recurrent;
    
    for (const auto& component : sccs) {
        if (component.size() > 1) {
            // Нетривиальная компонента сильной связности
            for (int v : component) {
                recurrent.insert(v);
            }
        } else {
            // Проверяем петли для одиночных вершин
            int v = component[0];
            if (adj[v][v] == 1) {  // есть петля
                recurrent.insert(v);
            }
        }
    }
    
    return recurrent;
}

// --------------------------- MAIN --------------------------
int main(int argc, char* argv[]) {
    if (argc < 12) {
        cerr << "Usage: " << argv[0] << " system a b xmin xmax ymin ymax nx ny samples iterations\n";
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
    int iterations = stoi(argv[11]);

    vector<vector<int>> final_adjacency;
    unordered_set<int> recurrent_set;
    int final_nx = nx, final_ny = ny;

    for (int iter = 0; iter < iterations; iter++) {
        GraphBuilder gb(system, a, b, xmin, xmax, ymin, ymax, nx, ny, samples);
        gb.build();
        
        recurrent_set = find_recurrent_set(gb.adjacency);
        final_adjacency = gb.adjacency;
        final_nx = nx;
        final_ny = ny;

        if (iter < iterations - 1) {
            nx *= 2;
            ny *= 2;
        }
    }

    // Находим компоненты сильной связности для финального графа
    auto sccs = find_strongly_connected_components(final_adjacency);
    
    // Вывод в JSON формате
    cout << "{";
    cout << "\"nx\":" << final_nx << ",\"ny\":" << final_ny;
    cout << ",\"recurrent_cells\":[";
    
    bool first = true;
    for (int cell : recurrent_set) {
        if (!first) cout << ",";
        cout << cell;
        first = false;
    }
    
    cout << "],\"adjacency_matrix\":[";
    first = true;
    for (int i = 0; i < final_adjacency.size(); i++) {
        if (!first) cout << ",";
        cout << "[";
        bool first_inner = true;
        for (int j = 0; j < final_adjacency[i].size(); j++) {
            if (!first_inner) cout << ",";
            cout << final_adjacency[i][j];
            first_inner = false;
        }
        cout << "]";
        first = false;
    }
    
    cout << "],\"components\":[";
    first = true;
    for (const auto& component : sccs) {
        if (!first) cout << ",";
        cout << "[";
        bool first_comp = true;
        for (int v : component) {
            if (!first_comp) cout << ",";
            cout << v;
            first_comp = false;
        }
        cout << "]";
        first = false;
    }
    cout << "]";
    cout << "}";
    
    return 0;
}