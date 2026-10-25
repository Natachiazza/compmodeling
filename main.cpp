#include <bits/stdc++.h>
using namespace std;

pair<double,double> henon(double x, double y, double a, double b) {
    return {1 - a * x * x + y, b * x};
}

pair<double,double> ikeda(double x, double y, double a, double b) {
    double t = 0.4 - 6.0 / (1 + x * x + y * y);
    double x1 = 2 + a * (x * cos(t) - y * sin(t));
    double y1 = b * (x * sin(t) + y * cos(t));
    return {x1, y1};
}


pair<double,double> julia(double x, double y, double a, double b) {
    return {x*x-y*y-a, 2*x*y+b};
}



pair<double, double> custom(double x, double y, double a, double b) {
    return {parse(system_x), parse(system_y)};
}

struct GraphBuilder {
    int nx, ny, samples;
    double xmin, xmax, ymin, ymax;
    double a, b;
    string system;
    unordered_map<int, unordered_set<int>> G;

    GraphBuilder(string sys, double a_, double b_,
                 double xmin_, double xmax_,
                 double ymin_, double ymax_,
                 int nx_, int ny_, int samples_)
        : system(sys), a(a_), b(b_),
          xmin(xmin_), xmax(xmax_), ymin(ymin_), ymax(ymax_),
          nx(nx_), ny(ny_), samples(samples_) {}

    int idx(int i, int j) const { return i * ny + j; }

    pair<int,int> coord_to_cell(double x, double y) const {
        if (x < xmin || x > xmax || y < ymin || y > ymax) return {-1,-1};
        
        int i = (int)((x - xmin) / ((xmax - xmin) / nx));
        int j = (int)((y - ymin) / ((ymax - ymin) / ny));
        if (x == xmax) i = nx - 1;
        if (y == ymax) j = ny - 1;
        if (i >= nx) i = nx - 1;
        if (j >= ny) j = ny - 1;
        return {i, j};
    }

    pair<double,double> map(double x, double y) const {
        if(system == "henon") return henon(x,y,a,b);
        if(system == "ikeda") return ikeda(x,y,a,b);
        if(system == "julia") return julia(x,y,a,b);
        if (system == "custom") return custom(x, y, a, b);
        return {x,y};
    }

    void build() {
        double dx = (xmax - xmin) / nx;
        double dy = (ymax - ymin) / ny;
        mt19937 gen(42);
        uniform_real_distribution<double> distx(0, dx);
        uniform_real_distribution<double> disty(0, dy);

        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                int v = idx(i,j);
                for (int s = 0; s < samples; s++) {
                    double x = xmin + (i + 0.5) * dx + distx(gen) - dx / 2;
                    double y = ymin + (j + 0.5) * dy + disty(gen) - dy / 2;
                    auto [x1, y1] = map(x, y);
                    auto [ii, jj] = coord_to_cell(x1, y1);
                    if (ii >= 0 && jj >= 0)
                        G[v].insert(idx(ii, jj));
                }
            }
        }
    }
};

void tarjan_dfs(int v, int &index,
                unordered_map<int,int> &indices,
                unordered_map<int,int> &lowlink,
                vector<int> &stack,
                unordered_set<int> &onstack,
                unordered_map<int,unordered_set<int>> &G,
                vector<vector<int>> &sccs)
{
    indices[v] = index;
    lowlink[v] = index;
    index++;
    stack.push_back(v);
    onstack.insert(v);

    for (int w : G[v]) {
        if (!indices.count(w)) {
            tarjan_dfs(w,index,indices,lowlink,stack,onstack,G,sccs);
            lowlink[v] = min(lowlink[v], lowlink[w]);
        } else if (onstack.count(w)) {
            lowlink[v] = min(lowlink[v], indices[w]);
        }
    }

    if (lowlink[v] == indices[v]) {
        vector<int> comp;
        int w;
        do {
            w = stack.back();
            stack.pop_back();
            onstack.erase(w);
            comp.push_back(w);
        } while (w != v);
        sccs.push_back(comp);
    }
}

unordered_set<int> find_returnable(unordered_map<int,unordered_set<int>> &G)
{
    unordered_map<int,int> indices, lowlink;
    vector<int> stack;
    unordered_set<int> onstack;
    vector<vector<int>> sccs;
    int index = 0;

    for (auto &[v,_] : G)
        if (!indices.count(v))
            tarjan_dfs(v,index,indices,lowlink,stack,onstack,G,sccs);

    unordered_set<int> ret;
    for (auto &comp : sccs) {
        if (comp.size() > 1) for (int v : comp) ret.insert(v);
        else if (G[comp[0]].count(comp[0])) ret.insert(comp[0]);
    }
    return ret;
}

vector<vector<double>> build_transition_matrix(const unordered_set<int>& active_cells, 
                                             const unordered_map<int, unordered_set<int>>& G,
                                             const unordered_map<int, int>& cell_to_index) {
    int n = active_cells.size();
    vector<vector<double>> Pi(n, vector<double>(n, 0.0));
    
    for (int v : active_cells) {
        int i = cell_to_index.at(v);
        for (int w : G.at(v)) {
            if (cell_to_index.count(w)) {
                int j = cell_to_index.at(w);
                Pi[i][j] = 1.0;
            }
        }
    }
    return Pi;
}

pair<double, vector<double>> compute_leading_eigenvector(const vector<vector<double>>& Pi, int max_iter = 10000, double tol = 1e-10) {
    int n = Pi.size();
    vector<double> r(n, 1.0 / sqrt(n));
    
    for (int iter = 0; iter < max_iter; iter++) {
        vector<double> r_new(n, 0.0);
        
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                r_new[j] += r[i] * Pi[i][j];
            }
        }
        
        double norm = 0.0;
        for (double val : r_new) norm += val * val;
        norm = sqrt(norm);
        for (int i = 0; i < n; i++) r_new[i] /= norm;
        
        
        double diff = 0.0;
        for (int i = 0; i < n; i++) diff += abs(r_new[i] - r[i]);
        r = r_new;
        
        if (diff < tol) break;
    }
    
    
    vector<double> Pr(n, 0.0);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            Pr[i] += Pi[i][j] * r[j];
        }
    }
    
    double lambda = 0.0;
    for (int i = 0; i < n; i++) lambda += r[i] * Pr[i];
    
    return {lambda, r};
}

vector<double> compute_stationary_distribution(const vector<vector<double>>& P, int max_iter = 10000, double tol = 1e-10) {
    int n = P.size();
    vector<double> m(n, 1.0 / n);
    
    for (int iter = 0; iter < max_iter; iter++) {
        vector<double> m_new(n, 0.0);
        
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                m_new[j] += m[i] * P[i][j];
            }
        }
        
        double sum = 0.0;
        for (double val : m_new) sum += val;
        for (int i = 0; i < n; i++) m_new[i] /= sum;
        
        double diff = 0.0;
        for (int i = 0; i < n; i++) diff += abs(m_new[i] - m[i]);
        m = m_new;
        
        if (diff < tol) break;
    }
    
    return m;
}

vector<vector<double>> compute_max_entropy_flow(const vector<vector<double>>& Pi, 
                                               double lambda, 
                                               const vector<double>& e,
                                               const vector<double>& m) {
    int n = Pi.size();
    vector<vector<double>> flow(n, vector<double>(n, 0.0));
    
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (Pi[i][j] > 0 && e[i] > 0) {
                flow[i][j] = (Pi[j][i] * e[j] * m[i]) / (lambda * e[i]);
            }
        }
    }
    
    return flow;
}



int main(int argc, char* argv[]) {
    if(argc < 13){
        cerr << "Usage: ./main system a b xmin xmax ymin ymax nx ny samples iterations\n";
        return 1;
    }

    string system_x = argv[1]
    string system_y = argv[2]
    double a = stod(argv[3]);
    double b = stod(argv[4]);
    double xmin = stod(argv[5]);
    double xmax = stod(argv[6]);
    double ymin = stod(argv[7]);
    double ymax = stod(argv[8]);
    int nx = stoi(argv[9]);
    int ny = stoi(argv[10]);
    int samples = stoi(argv[11]);
    int iterations = stoi(argv[12]);
    
    auto systemxy = toexpr(system_x, system_y);

    unordered_set<int> active;
    unordered_map<int, unordered_set<int>> final_graph;
    int final_nx = nx, final_ny = ny;

    for (int iter = 0; iter < iterations; iter++) {
        GraphBuilder gb(system, a, b, xmin, xmax, ymin, ymax, nx, ny, samples);
        gb.build();
        active = find_returnable(gb.G);
        final_graph = gb.G;
        final_nx = nx;
        final_ny = ny;
        nx *= 2;
        ny *= 2;
    }

    unordered_map<int, int> cell_to_index;
    vector<int> index_to_cell;
    int idx = 0;
    for (int cell : active) {
        cell_to_index[cell] = idx;
        index_to_cell.push_back(cell);
        idx++;
    }

    int n = active.size();
    
    auto Pi = build_transition_matrix(active, final_graph, cell_to_index);
    
    auto [lambda, e] = compute_leading_eigenvector(Pi);
    
    vector<vector<double>> P(n, vector<double>(n, 0.0));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (e[i] > 0) {
                P[i][j] = (Pi[j][i] * e[j]) / (lambda * e[i]);
            }
        }
    }
    
    auto m = compute_stationary_distribution(P);
    
    auto flow = compute_max_entropy_flow(Pi, lambda, e, m);

    double entropy = log(lambda);

    cout << "{";
    cout << "\"nx\":" << final_nx << ",\"ny\":" << final_ny;
    cout << ",\"entropy\":" << entropy;
    cout << ",\"cells\":[";
    bool first = true;
    for (int cell : index_to_cell) {
        if (!first) cout << ",";
        first = false;
        cout << cell;
    }
    cout << "],\"measure\":[";
    first = true;
    for (double measure : m) {
        if (!first) cout << ",";
        first = false;
        cout << measure;
    }
    cout << "],\"coordinates\":[";
    first = true;
    double dx = (xmax - xmin) / final_nx;
    double dy = (ymax - ymin) / final_ny;
    for (int cell : index_to_cell) {
        if (!first) cout << ",";
        first = false;
        int i = cell / final_ny;
        int j = cell % final_ny;
        double x = xmin + (i + 0.5) * dx;
        double y = ymin + (j + 0.5) * dy;
        cout << "[" << x << "," << y << "]";
    }
    cout << "]}";
    
    return 0;
}