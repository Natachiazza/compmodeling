#include <bits/stdc++.h>
using namespace std;

// ---------------------------- МОДЕЛИ ----------------------------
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
    complex<double> z(x, y), c(a, b);
    z = z * z + c;
    return {z.real(), z.imag()};
}

// ---------------------------- ГРАФ ----------------------------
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

// --------------------- ТАРЬЯН ---------------------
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

// --------------------------- MAIN --------------------------
int main(int argc, char* argv[]) {
    if(argc < 12){
        cerr << "Usage: ./main system a b xmin xmax ymin ymax nx ny samples iterations\n";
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

    unordered_set<int> active;
    int nx0 = nx, ny0 = ny;
    for (int iter = 0; iter < iterations; iter++) {
        GraphBuilder gb(system,a,b,xmin,xmax,ymin,ymax,nx,ny,samples);
        gb.build();
        active = find_returnable(gb.G);
        nx0 = nx;
        ny0 = ny;
        nx *= 2;
        ny *= 2;
    }

    cout << "{";
    cout << "\"nx\":" << nx0 << ",\"ny\":" << ny0 << ",\"cells\":[";
    bool first=true;
    for (int v : active) {
        if(!first) cout << ",";
        first=false;
        cout << v;
    }
    cout << "]}";
    return 0;
}
